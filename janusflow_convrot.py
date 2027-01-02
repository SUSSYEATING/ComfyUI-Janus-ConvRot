"""Standalone inference-only loader and pipeline for DeepSeek JanusFlow-1.3B (BF16 & ConvRot INT8 / INT6 / INT4).

Supports:
  - Rectified-Flow Text-to-Image generation (384x384, CFG=2.0, 30 Euler ODE steps, SDXL-VAE decode)
  - KV-cached Multimodal Understanding / VQA (SigLIP-Large-384 + Aligner + Llama-1.3B)
  - Pure Language Modeling / Text generation (EN & ZH)
  - Native comfy-kitchen ConvRot INT8 (`int8_tensorwise`), INT6 (`w6a8_int8`), and INT4 (`asym_w4a8_int8`)
  - ComfyUI DynamicVRAM stage offloading (`CoreModelPatcher` / `ModelPatcherDynamic`)
  - Safe ByteLevel BPE tokenization (`PreTrainedTokenizerFast`) immune to `transformers >= 5.x` SentencePiece overrides
  - Strict safetensors-only loading and allowlisted Hugging Face base/VAE repos
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from diffusers.models import AutoencoderKL
from huggingface_hub import snapshot_download
from safetensors.torch import load_file as safetensors_load_file
from transformers import PreTrainedTokenizerFast

try:
    import comfy_kitchen as ck
except Exception:
    ck = None

try:
    from comfy_kitchen.backends.eager.w4a8_int8 import _dequant_int4_grouped_to_int8 as _ck_unpack_to_int8
except Exception:
    _ck_unpack_to_int8 = None


ALLOWED_BASE_REPOS = frozenset({"deepseek-ai/JanusFlow-1.3B"})
ALLOWED_VAE_REPOS = frozenset({
    "stabilityai/sdxl-vae",
    "madebyollin/sdxl-vae-fp16-fix",
})

DEFAULT_T2I_STEPS = 30
DEFAULT_T2I_CFG = 2.0


def _import_janusflow_models():
    """Import vendored transformers-5.x-compatible `janus.janusflow.models` cleanly."""
    import os
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        here / "ComfyUI-Janus-ConvRot",
        here.parent / "ComfyUI-Janus-ConvRot",
        here / "ComfyUI-JanusFlow-ConvRot",
        here.parent / "ComfyUI-JanusFlow-ConvRot",
        here / "vendor",
    ]
    env_dir = os.environ.get("JANUS_VENDOR_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir))
    for cand in candidates:
        if (cand / "janus" / "janusflow" / "models" / "modeling_vlm.py").exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break
    from janus.janusflow.models import MultiModalityCausalLM, VLChatProcessor
    from janus.janusflow.models.modeling_vlm import MultiModalityConfig
    return MultiModalityCausalLM, MultiModalityConfig, VLChatProcessor


def _require_ck():
    if ck is None:
        raise ImportError(
            "ConvRot quantized checkpoints require `comfy-kitchen` (`pip install -U comfy-kitchen`)."
        )
    return ck


def _decode_comfy_quant(tensor: torch.Tensor) -> dict:
    return json.loads(bytes(tensor.detach().cpu().numpy().tolist()).decode("utf-8"))


class ConvRotInt8Linear(nn.Module):
    """Native comfy-kitchen ConvRot INT8 linear layer (`int8_tensorwise`)."""

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        convrot: bool = True,
        convrot_groupsize: int = 256,
    ):
        super().__init__()
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("weight_scale", weight_scale.to(torch.float32).reshape(-1).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None
        self.convrot = bool(convrot)
        self.convrot_groupsize = int(convrot_groupsize)
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = _require_ck()
        orig_shape = x.shape
        x_in = x.to(torch.bfloat16) if x.dtype == torch.float32 else x
        x2d = x_in.reshape(-1, orig_shape[-1])
        dev = x2d.device
        w = self.weight if self.weight.device == dev else self.weight.to(dev)
        ws = self.weight_scale if self.weight_scale.device == dev else self.weight_scale.to(dev)
        bias = self.bias
        if bias is not None and (bias.device != dev or bias.dtype != x2d.dtype):
            bias = bias.to(device=dev, dtype=x2d.dtype)
        out = k.int8_linear(
            x2d,
            w,
            ws,
            bias=bias,
            out_dtype=x.dtype,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
        )
        return out.reshape(*orig_shape[:-1], self.out_features)


class ConvRotPackedLinear(nn.Module):
    """Native comfy-kitchen ConvRot W6A8 (`w6a8_int8`) / W4A8 (`asym_w4a8_int8`) linear layer."""

    def __init__(
        self,
        qdata: torch.Tensor,
        s_rel: torch.Tensor,
        s_channel: torch.Tensor,
        codebook: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        group_size: int = 16,
        convrot_groupsize: int = 256,
        preunpack_w8: bool = False,
    ):
        super().__init__()
        self.group_size = int(group_size)
        self.convrot_groupsize = int(convrot_groupsize)
        self.out_features = int(s_channel.reshape(-1).shape[0])
        self.in_features = int(s_rel.shape[1]) * self.group_size
        self.register_buffer("s_channel", s_channel.to(torch.float32).reshape(-1).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None

        cb_f32 = codebook.to(torch.float32).contiguous() if codebook is not None else None
        if (preunpack_w8 or self.convrot_groupsize != 256) and _ck_unpack_to_int8 is not None:
            w8 = _ck_unpack_to_int8(qdata.contiguous(), s_rel.contiguous(), cb_f32, self.group_size).contiguous()
            self.register_buffer("_fast_w8", w8)
            self.qdata = None
            self.s_rel = None
            self.codebook = None
        else:
            self._fast_w8 = None
            self.register_buffer("qdata", qdata.contiguous())
            self.register_buffer("s_rel", s_rel.contiguous())
            if cb_f32 is not None:
                self.register_buffer("codebook", cb_f32)
            else:
                self.codebook = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = _require_ck()
        orig_shape = x.shape
        x_in = x.to(torch.bfloat16) if x.dtype == torch.float32 else x
        x2d = x_in.reshape(-1, orig_shape[-1])
        dev = x2d.device
        sc = self.s_channel if self.s_channel.device == dev else self.s_channel.to(dev)
        bias = self.bias
        if bias is not None and (bias.device != dev or bias.dtype != x2d.dtype):
            bias = bias.to(device=dev, dtype=x2d.dtype)
        if self._fast_w8 is not None:
            w8 = self._fast_w8 if self._fast_w8.device == dev else self._fast_w8.to(dev)
            out = k.int8_linear(
                x2d,
                w8,
                sc,
                bias=bias,
                out_dtype=x.dtype,
                convrot=True,
                convrot_groupsize=self.convrot_groupsize,
            )
        else:
            qd = self.qdata if self.qdata.device == dev else self.qdata.to(dev)
            sr = self.s_rel if self.s_rel.device == dev else self.s_rel.to(dev)
            cb = self.codebook if (self.codebook is None or self.codebook.device == dev) else self.codebook.to(dev)
            out = k.w4a8_int8_linear(
                x2d,
                qd,
                sr,
                sc,
                codebook=cb,
                bias=bias,
                group_size=self.group_size,
                convrot_groupsize=self.convrot_groupsize,
                out_dtype=x.dtype,
            )
        return out.reshape(*orig_shape[:-1], self.out_features)


def _set_submodule(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if (isinstance(parent, (nn.Sequential, nn.ModuleList)) and p.isdigit()) else getattr(parent, p)
    last = parts[-1]
    if isinstance(parent, (nn.Sequential, nn.ModuleList)) and last.isdigit():
        parent[int(last)] = mod
    else:
        setattr(parent, last, mod)


def _restore_quantized_modules(root: nn.Module, dtype: torch.dtype) -> None:
    try:
        cur_dev = next(root.parameters()).device
    except StopIteration:
        cur_dev = torch.device("cpu")
    to_restore: List[Tuple[str, int, int, bool]] = []
    for name, mod in root.named_modules():
        if isinstance(mod, (ConvRotInt8Linear, ConvRotPackedLinear)):
            to_restore.append((name, mod.in_features, mod.out_features, mod.bias is not None))
    for name, in_f, out_f, has_bias in to_restore:
        _set_submodule(root, name, nn.Linear(in_f, out_f, bias=has_bias, dtype=dtype, device=cur_dev))


def init_janusflow_empty(config) -> nn.Module:
    """Instantiate MultiModalityCausalLM on meta device (~0 MB, <0.1s) and restore non-persistent buffers on CPU."""
    MultiModalityCausalLM, _, _ = _import_janusflow_models()
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    with torch.device("meta"):
        model = MultiModalityCausalLM(config)
    # Materialize LlamaRotaryEmbedding (non-persistent inv_freq buffer absent from safetensors)
    model.language_model.model.rotary_emb = LlamaRotaryEmbedding(config=model.language_model.config)
    return model


def _verify_no_meta_tensors(model: nn.Module) -> None:
    meta_params = [n for n, p in model.named_parameters() if p.is_meta]
    meta_bufs = [n for n, b in model.named_buffers() if b.is_meta]
    if meta_params or meta_bufs:
        raise RuntimeError(f"Unmaterialized meta tensors after load: params={meta_params[:8]}, bufs={meta_bufs[:8]}")


def apply_convrot_state_dict(
    root: nn.Module,
    sd: Dict[str, torch.Tensor],
    dtype: torch.dtype = torch.bfloat16,
    preunpack_w8: bool = False,
) -> dict:
    """Load standard BF16/FP32 or pure ConvRot INT8/INT6/INT4 checkpoint into JanusFlow MultiModalityCausalLM."""
    _restore_quantized_modules(root, dtype)
    quant_prefixes = sorted(
        k[: -len(".comfy_quant")] for k in sd.keys() if k.endswith(".comfy_quant")
    )
    if not quant_prefixes:
        cast_sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in sd.items()}
        missing, unexpected = root.load_state_dict(cast_sd, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"JanusFlow state dict mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")
        return {"format": str(dtype), "quantized_layers": 0}

    _require_ck()
    quant_set = set(quant_prefixes)
    base_sd = {}
    for k, v in sd.items():
        if any(k.startswith(p + ".") for p in quant_set):
            continue
        base_sd[k] = v.to(dtype) if v.is_floating_point() else v
    missing, unexpected = root.load_state_dict(base_sd, strict=False, assign=True)
    allowed_missing = {f"{p}.weight" for p in quant_set} | {f"{p}.bias" for p in quant_set}
    bad_missing = [m for m in missing if m not in allowed_missing]
    if bad_missing or unexpected:
        raise RuntimeError(f"JanusFlow ConvRot load mismatch: missing={bad_missing[:10]}, unexpected={unexpected[:10]}")

    formats: Dict[str, int] = {}
    for prefix in quant_prefixes:
        meta = _decode_comfy_quant(sd[f"{prefix}.comfy_quant"])
        fmt = meta["format"]
        formats[fmt] = formats.get(fmt, 0) + 1
        bias = sd.get(f"{prefix}.bias")
        if bias is not None:
            bias = bias.to(dtype)
        cgs = int(meta.get("convrot_groupsize", 256))
        if fmt == "int8_tensorwise":
            mod: nn.Module = ConvRotInt8Linear(
                weight=sd[f"{prefix}.weight"],
                weight_scale=sd[f"{prefix}.weight_scale"],
                bias=bias,
                convrot=bool(meta.get("convrot", True)),
                convrot_groupsize=cgs,
            )
        elif fmt in ("w6a8_int8", "asym_w4a8_int8"):
            s_rel = sd.get(f"{prefix}.weight_s_rel")
            if s_rel is None:
                s_rel = sd[f"{prefix}.weight_scale_rel"]
            if s_rel.dtype == torch.uint8:
                s_rel = s_rel.view(torch.float8_e4m3fn)
            s_ch = sd.get(f"{prefix}.weight_s_channel")
            if s_ch is None:
                s_ch = sd[f"{prefix}.weight_scale"]
            mod = ConvRotPackedLinear(
                qdata=sd[f"{prefix}.weight"],
                s_rel=s_rel,
                s_channel=s_ch,
                codebook=sd.get(f"{prefix}.weight_codebook"),
                bias=bias,
                group_size=int(meta.get("group_size", 16)),
                convrot_groupsize=cgs,
                preunpack_w8=preunpack_w8,
            )
        else:
            raise ValueError(f"Unsupported ConvRot format {fmt!r} at {prefix}")
        _set_submodule(root, prefix, mod)

    return {"format": "+".join(sorted(formats.keys())), "formats": formats, "quantized_layers": len(quant_prefixes)}


def load_janusflow_processor(model_dir: Union[str, Path], local_files_only: bool = True):
    """Load JanusFlow VLChatProcessor with safe PreTrainedTokenizerFast ByteLevel BPE tokenizer."""
    _, _, VLChatProcessor = _import_janusflow_models()
    model_dir = Path(model_dir)
    proc = VLChatProcessor.from_pretrained(str(model_dir), local_files_only=local_files_only)

    tok_json = model_dir / "tokenizer.json"
    if tok_json.exists():
        spec_p = model_dir / "special_tokens_map.json"
        spec = json.loads(spec_p.read_text(encoding="utf-8")) if spec_p.exists() else {}
        bos = spec.get("bos_token", "<｜begin▁of▁sentence｜>")
        eos = spec.get("eos_token", "<｜end▁of▁sentence｜>")
        pad = spec.get("pad_token", "<｜▁pad▁｜>")
        if isinstance(bos, dict):
            bos = bos.get("content", "<｜begin▁of▁sentence｜>")
        if isinstance(eos, dict):
            eos = eos.get("content", "<｜end▁of▁sentence｜>")
        if isinstance(pad, dict):
            pad = pad.get("content", "<｜▁pad▁｜>")
        fast_tok = PreTrainedTokenizerFast(
            tokenizer_file=str(tok_json),
            bos_token=bos,
            eos_token=eos,
            pad_token=pad,
            add_bos_token=True,
            add_eos_token=False,
        )
        missing_specials = [
            tok for tok in (proc.image_tag, proc.image_gen_tag, proc.image_start_tag, proc.image_end_tag)
            if tok and tok not in fast_tok.get_vocab()
        ]
        if missing_specials:
            fast_tok.add_special_tokens({"additional_special_tokens": missing_specials})
        pad_id = fast_tok.vocab.get("<｜▁pad▁｜>")
        if pad_id is not None:
            fast_tok.pad_token_id = pad_id
        proc.tokenizer = fast_tok
    return proc


class JanusFlowConvRotPipeline:
    """Clean inference-only pipeline for DeepSeek JanusFlow-1.3B (BF16 & ConvRot INT8/INT6/INT4)."""

    def __init__(
        self,
        model: nn.Module,
        processor,
        vae: Optional[AutoencoderKL] = None,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        model_patcher=None,
        vae_patcher=None,
    ):
        self.model = model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.vae = vae
        self.device = torch.device(device)
        self.dtype = dtype
        self.model_patcher = model_patcher
        self.vae_patcher = vae_patcher

    def _activate_stage(self, patcher) -> torch.device:
        if patcher is not None:
            import comfy.model_management as mm
            mm.load_models_gpu([patcher])
            self.device = patcher.load_device
        return self.device

    def build_t2i_prompt_tokens(self, prompt: str) -> torch.LongTensor:
        conversation = [
            {"role": "User", "content": prompt},
            {"role": "Assistant", "content": ""},
        ]
        sft = self.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conversation,
            sft_format=self.processor.sft_format,
            system_prompt="",
        )
        full_prompt = sft + self.processor.image_gen_tag
        return torch.LongTensor(self.tokenizer.encode(full_prompt))

    @torch.inference_mode()
    def predict_flow_velocity(
        self,
        z: torch.Tensor,
        step_idx: int,
        num_inference_steps: int,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        cfg_weight: float = DEFAULT_T2I_CFG,
    ) -> torch.Tensor:
        """Single rectified-flow velocity step matching official JanusFlow ODE math exactly."""
        z_input = torch.cat([z, z], dim=0)
        t_val = float(step_idx) / float(num_inference_steps) * 1000.0
        t = torch.full((z_input.shape[0],), t_val, device=z.device, dtype=z.dtype)
        z_emb, t_emb, hs = self.model.vision_gen_enc_model(z_input, t)
        z_emb = z_emb.view(z_emb.shape[0], z_emb.shape[1], -1).permute(0, 2, 1)
        z_emb = self.model.vision_gen_enc_aligner(z_emb)
        llm_emb = torch.cat([inputs_embeds, t_emb.unsqueeze(1), z_emb], dim=1)

        outputs = self.model.language_model.model(
            inputs_embeds=llm_emb,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden_states = outputs.last_hidden_state[:, -576:, :]
        hidden_states = self.model.vision_gen_dec_aligner(
            self.model.vision_gen_dec_aligner_norm(hidden_states)
        )
        hidden_states = hidden_states.reshape(z_emb.shape[0], 24, 24, 768).permute(0, 3, 1, 2)
        v = self.model.vision_gen_dec_model(hidden_states, hs, t_emb)
        v_cond, v_uncond = torch.chunk(v, 2, dim=0)
        return float(cfg_weight) * v_cond - (float(cfg_weight) - 1.0) * v_uncond

    @torch.inference_mode()
    def generate_latents(
        self,
        prompt: str,
        cfg_weight: float = DEFAULT_T2I_CFG,
        num_inference_steps: int = DEFAULT_T2I_STEPS,
        seed: int = 42,
        batch_size: int = 1,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        return_trajectory: bool = False,
        traj_steps: Optional[Tuple[int, ...]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[int, Dict[str, torch.Tensor]]]]:
        """Run 30-step rectified-flow Euler ODE in SDXL-VAE [B, 4, 48, 48] latent space."""
        device = self._activate_stage(self.model_patcher)
        b = int(batch_size)
        steps = int(num_inference_steps)

        input_ids = self.build_t2i_prompt_tokens(prompt)
        tokens = input_ids.unsqueeze(0).repeat(b * 2, 1).to(device)
        tokens[b:, 1:] = int(self.processor.pad_id)
        # Drop trailing <begin_of_generation> token (replaced by t_emb each ODE step)
        inputs_embeds = self.model.language_model.get_input_embeddings()(tokens)[:, :-1, :]

        attention_mask = torch.ones((2 * b, inputs_embeds.shape[1] + 577), device=device, dtype=torch.long)
        attention_mask[b:, 1 : inputs_embeds.shape[1]] = 0

        gen = torch.Generator(device=device).manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
        z = torch.randn((b, 4, 48, 48), generator=gen, device=device, dtype=self.dtype)
        dt = torch.tensor(1.0 / float(steps), device=device, dtype=self.dtype)

        traj: Dict[int, Dict[str, torch.Tensor]] = {}
        want_steps = None if traj_steps is None else set(traj_steps)

        for step in range(steps):
            if return_trajectory and (want_steps is None or step in want_steps):
                z_snap = z.detach().cpu()
            else:
                z_snap = None
            v = self.predict_flow_velocity(
                z=z,
                step_idx=step,
                num_inference_steps=steps,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cfg_weight=cfg_weight,
            )
            if z_snap is not None:
                traj[step] = {"z": z_snap, "v": v.detach().to(torch.float16).cpu()}
            z = z + dt * v
            if progress_callback is not None:
                progress_callback(step + 1, steps)

        if return_trajectory:
            return z, traj
        return z

    @torch.inference_mode()
    def decode_latents(self, z: torch.Tensor) -> List[Image.Image]:
        """Decode [B, 4, 48, 48] rectified-flow latents to 384x384 RGB PIL images via SDXL-VAE."""
        if self.vae is None:
            raise RuntimeError("No SDXL-VAE attached to JanusFlowConvRotPipeline.")
        device = self._activate_stage(self.vae_patcher)
        vae_dtype = next(self.vae.parameters()).dtype
        # SDXL-VAE overflows in fp16 unless using sdxl-vae-fp16-fix; keep BF16/FP32 safe
        lat = (z.to(device=device, dtype=vae_dtype) / float(self.vae.config.scaling_factor))
        dec = self.vae.decode(lat).sample
        arr = dec.float().clamp(-1.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
        arr = ((arr + 1.0) * 0.5 * 255.0).round().astype(np.uint8)
        return [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]

    @torch.inference_mode()
    def generate_image(
        self,
        prompt: str,
        cfg_weight: float = DEFAULT_T2I_CFG,
        num_inference_steps: int = DEFAULT_T2I_STEPS,
        seed: int = 42,
        batch_size: int = 1,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Union[Image.Image, List[Image.Image]]:
        z = self.generate_latents(
            prompt=prompt,
            cfg_weight=cfg_weight,
            num_inference_steps=num_inference_steps,
            seed=seed,
            batch_size=batch_size,
            progress_callback=progress_callback,
        )
        imgs = self.decode_latents(z)
        return imgs[0] if int(batch_size) == 1 else imgs

    @torch.inference_mode()
    def kv_decode(
        self,
        *,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 0.1,
        top_p: float = 0.95,
        seed: int = 42,
        step_callback: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        """Device-safe KV-cached decode loop compatible with both eager CUDA and ComfyUI ModelPatcherDynamic."""
        device = self._activate_stage(self.model_patcher)
        eos_id = self.tokenizer.eos_token_id
        gen = torch.Generator(device=device).manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)

        out = self.model.language_model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=True,
        )
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :]
        out_ids: List[int] = []

        for step in range(int(max_new_tokens)):
            if not do_sample or float(temperature) <= 1e-5:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = logits.float() / max(float(temperature), 1e-4)
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < float(top_p) < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    drop = cdf > float(top_p)
                    drop[..., 1:] = drop[..., :-1].clone()
                    drop[..., 0] = False
                    sorted_p = sorted_p.masked_fill(drop, 0.0)
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    pick = torch.multinomial(sorted_p, 1, generator=gen)
                    next_tok = sorted_idx.gather(-1, pick)
                else:
                    next_tok = torch.multinomial(probs, 1, generator=gen)

            tid = int(next_tok.item())
            if eos_id is not None and tid == int(eos_id):
                break
            out_ids.append(tid)
            if step_callback is not None:
                step_callback(step + 1, int(max_new_tokens))
            if step + 1 >= int(max_new_tokens):
                break

            if attention_mask is not None:
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((attention_mask.shape[0], 1), device=device, dtype=attention_mask.dtype)],
                    dim=1,
                )
            out = self.model.language_model(
                input_ids=next_tok,
                attention_mask=attention_mask,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            logits = out.logits[:, -1, :]

        return self.tokenizer.decode(out_ids, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def understand_image(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 0.1,
        top_p: float = 0.95,
        seed: int = 42,
        step_callback: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        device = self._activate_stage(self.model_patcher)
        conv = [
            {"role": "User", "content": f"<image_placeholder>\n{question}", "images": ["input.png"]},
            {"role": "Assistant", "content": ""},
        ]
        prep = self.processor(conversations=conv, images=[image.convert("RGB")], force_batchify=True).to(
            device, dtype=self.dtype
        )
        inputs_embeds = self.model.prepare_inputs_embeds(**prep)
        return self.kv_decode(
            inputs_embeds=inputs_embeds,
            attention_mask=prep.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            step_callback=step_callback,
        )

    @torch.inference_mode()
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.95,
        seed: int = 42,
        step_callback: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        device = self._activate_stage(self.model_patcher)
        conv = [
            {"role": "User", "content": prompt},
            {"role": "Assistant", "content": ""},
        ]
        sft = self.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conv,
            sft_format=self.processor.sft_format,
            system_prompt=self.processor.system_prompt,
        )
        ids = torch.tensor([self.tokenizer.encode(sft)], device=device, dtype=torch.long)
        attn_mask = torch.ones_like(ids)
        return self.kv_decode(
            input_ids=ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            step_callback=step_callback,
        )


def load_janusflow_pipeline(
    repo_id: str = "deepseek-ai/JanusFlow-1.3B",
    checkpoint_path: Optional[Union[str, Path]] = None,
    vae_repo: Optional[str] = "stabilityai/sdxl-vae",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool = False,
    preunpack_w8: bool = False,
) -> Tuple[JanusFlowConvRotPipeline, dict]:
    """Load JanusFlow-1.3B in BF16 or pure ConvRot INT8/INT6/INT4 from a single safetensors file."""
    if repo_id not in ALLOWED_BASE_REPOS:
        raise ValueError(f"Unsupported repo_id {repo_id!r}; allowed: {sorted(ALLOWED_BASE_REPOS)}")
    if vae_repo is not None and vae_repo not in ALLOWED_VAE_REPOS:
        raise ValueError(f"Unsupported vae_repo {vae_repo!r}; allowed: {sorted(ALLOWED_VAE_REPOS)}")

    MultiModalityCausalLM, MultiModalityConfig, _ = _import_janusflow_models()
    ignore = ["*.safetensors", "*.bin", "*.pt", "*.jpg", "*.png"] if checkpoint_path is not None else ["*.bin", "*.pt"]
    p_dir = Path(snapshot_download(repo_id, local_files_only=local_files_only, ignore_patterns=ignore))

    cfg_dict = json.loads((p_dir / "config.json").read_text(encoding="utf-8"))
    if "language_config" in cfg_dict and isinstance(cfg_dict["language_config"], dict):
        cfg_dict["language_config"]["_attn_implementation"] = "sdpa"
    config = MultiModalityConfig(**cfg_dict)
    processor = load_janusflow_processor(p_dir, local_files_only=local_files_only)

    model = init_janusflow_empty(config)

    if checkpoint_path is not None:
        cp = Path(checkpoint_path)
        if cp.suffix.lower() != ".safetensors":
            raise ValueError("Only .safetensors checkpoints are supported.")
        sd = safetensors_load_file(str(cp), device="cpu")
    else:
        st_files = sorted(p_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No safetensors files found in {p_dir}")
        sd = {}
        for sf in st_files:
            sd.update(safetensors_load_file(str(sf), device="cpu"))

    q_info = apply_convrot_state_dict(model, sd, dtype=dtype, preunpack_w8=preunpack_w8)
    _verify_no_meta_tensors(model)
    del sd
    model.to(device=device).eval().requires_grad_(False)

    vae = None
    if vae_repo is not None:
        vae_dtype = torch.bfloat16 if (dtype == torch.bfloat16 or vae_repo == "stabilityai/sdxl-vae") else dtype
        vae = AutoencoderKL.from_pretrained(vae_repo, use_safetensors=True, local_files_only=local_files_only)
        vae.to(device=device, dtype=vae_dtype).eval().requires_grad_(False)

    return JanusFlowConvRotPipeline(model, processor, vae=vae, device=device, dtype=dtype), q_info
