"""Standalone inference-only loader and pipeline for DeepSeek Janus-1.3B / Janus-Pro-1B (BF16 & ConvRot INT8 / INT6 / INT4).

Supports:
  - Autoregressive Text-to-Image generation (384x384, CFG=5.0, VQ-16 decoder)
  - KV-cached Multimodal Understanding / VQA (SigLIP-Large-384 + Aligner + Llama-1.3B)
  - Pure Language Modeling / Text generation
  - Native comfy-kitchen ConvRot INT8 (`int8_tensorwise`), INT6 (`w6a8_int8`), and INT4 (`asym_w4a8_int8`)
  - Safe ByteLevel BPE tokenization (`PreTrainedTokenizerFast`) immune to `transformers >= 5.x` SentencePiece overrides
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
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


def _import_janus_models():
    """Locate a transformers-5.x-compatible `janus.models` package cleanly."""
    import os
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        here / "ComfyUI-Janus-ConvRot",
        here.parent / "ComfyUI-Janus-ConvRot",
        here / "ComfyUI-Janus",
        here.parent / "ComfyUI-Janus",
        here / "ComfyUI-Janus-Pro",
        here / "vendor",
    ]
    env_dir = os.environ.get("JANUS_VENDOR_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir))
    for cand in candidates:
        if (cand / "janus" / "models" / "modeling_vlm.py").exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break
    from janus.models import MultiModalityCausalLM, VLChatProcessor
    from janus.models.modeling_vlm import MultiModalityConfig
    return MultiModalityCausalLM, MultiModalityConfig, VLChatProcessor


# =============================================================================
# Native comfy-kitchen ConvRot Linear Modules (INT8 / INT6 / INT4)
# =============================================================================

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


def has_convrot_keys(sd: Dict[str, torch.Tensor]) -> bool:
    return any(k.endswith(".comfy_quant") for k in sd.keys())


def apply_convrot_state_dict(
    root: nn.Module,
    sd: Dict[str, torch.Tensor],
    dtype: torch.dtype = torch.bfloat16,
    preunpack_w8: bool = False,
) -> dict:
    """Load standard BF16/FP32 or pure ConvRot INT8/INT6/INT4 checkpoint into MultiModalityCausalLM."""
    quant_prefixes = sorted(
        k[: -len(".comfy_quant")] for k in sd.keys() if k.endswith(".comfy_quant")
    )
    if not quant_prefixes:
        cast_sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in sd.items()}
        missing, unexpected = root.load_state_dict(cast_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")
        return {"format": str(dtype), "quantized_layers": 0}

    _require_ck()
    quant_set = set(quant_prefixes)
    base_sd = {}
    for k, v in sd.items():
        if any(k.startswith(p + ".") for p in quant_set):
            continue
        base_sd[k] = v.to(dtype) if v.is_floating_point() else v
    missing, unexpected = root.load_state_dict(base_sd, strict=False)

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
            s_rel = sd.get(f"{prefix}.weight_s_rel", sd.get(f"{prefix}.weight_scale_rel"))
            if s_rel is None:
                raise KeyError(f"Missing s_rel tensor for {prefix}")
            if s_rel.dtype == torch.uint8:
                s_rel = s_rel.view(torch.float8_e4m3fn)
            s_channel = sd.get(f"{prefix}.weight_s_channel", sd.get(f"{prefix}.weight_scale"))
            if s_channel is None:
                raise KeyError(f"Missing s_channel tensor for {prefix}")
            mod = ConvRotPackedLinear(
                qdata=sd[f"{prefix}.weight"],
                s_rel=s_rel,
                s_channel=s_channel,
                codebook=sd.get(f"{prefix}.weight_codebook"),
                bias=bias,
                group_size=int(meta.get("group_size", 16)),
                convrot_groupsize=cgs,
                preunpack_w8=preunpack_w8,
            )
        else:
            raise ValueError(f"Unsupported ConvRot format {fmt!r} at {prefix}")
        _set_submodule(root, prefix, mod)

    leftover_missing = [
        m for m in missing
        if not any(m.startswith(p + ".") for p in quant_set)
    ]
    if leftover_missing or unexpected:
        raise RuntimeError(f"ConvRot load mismatch: missing={leftover_missing[:10]}, unexpected={unexpected[:10]}")

    return {"formats": formats, "quantized_layers": len(quant_prefixes)}


def load_janus_processor(model_dir: Union[str, Path], local_files_only: bool = True):
    """Load VLChatProcessor with safe PreTrainedTokenizerFast ByteLevel BPE tokenizer."""
    _, _, VLChatProcessor = _import_janus_models()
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
        if proc.image_tag not in fast_tok.get_vocab():
            fast_tok.add_special_tokens({"additional_special_tokens": [proc.image_tag]})
        proc.tokenizer = fast_tok
    return proc


# =============================================================================
# Standalone Inference Pipeline
# =============================================================================

class JanusConvRotPipeline:
    """Clean inference-only pipeline for DeepSeek Janus-1.3B / Janus-Pro-1B (BF16 & ConvRot)."""

    def __init__(self, model: nn.Module, processor, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.model = model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.device = torch.device(device)
        self.dtype = dtype

    def _chat_roles(self) -> Tuple[str, str]:
        try:
            roles = self.processor.new_chat_template().roles
            if roles and len(roles) >= 2:
                return str(roles[0]), str(roles[1])
        except Exception:
            pass
        return "User", "Assistant"

    def build_t2i_prompt_tokens(self, prompt: str) -> torch.LongTensor:
        user_role, asst_role = self._chat_roles()
        conversation = [
            {"role": user_role, "content": prompt},
            {"role": asst_role, "content": ""},
        ]
        sft = self.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conversation,
            sft_format=self.processor.sft_format,
            system_prompt="",
        )
        full_prompt = sft + self.processor.image_start_tag
        return torch.LongTensor(self.tokenizer.encode(full_prompt))

    @torch.no_grad()
    def generate_image(
        self,
        prompt: str,
        cfg_weight: float = 5.0,
        temperature: float = 1.0,
        seed: int = 42,
        gumbel_coupled: bool = False,
        return_tokens: bool = False,
    ) -> Union[Image.Image, Tuple[Image.Image, torch.Tensor]]:
        """Generate a 384x384 image (576 autoregressive VQ-16 tokens).

        When `gumbel_coupled=True`, samples with mathematically identical Gumbel-Max
        reparameterization (`argmax(log_softmax(guided / T) + G)`) so identical seeds
        stay coupled across BF16 / INT8 / INT6 / INT4 comparisons at full official `T=1.0, CFG=5.0`.
        """
        input_ids = self.build_t2i_prompt_tokens(prompt)
        tokens = input_ids.unsqueeze(0).repeat(2, 1).to(self.device)
        tokens[1, 1:-1] = self.processor.pad_id

        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        image_tokens = 576
        if gumbel_coupled:
            u = torch.empty((image_tokens, 16384), device=self.device, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
            gumbel_noise = -torch.log(-torch.log(u))
        else:
            gumbel_noise = None

        embeds = self.model.language_model.get_input_embeddings()(tokens)
        generated = torch.zeros((1, image_tokens), dtype=torch.long, device=self.device)
        outputs = None
        for i in range(image_tokens):
            outputs = self.model.language_model.model(
                inputs_embeds=embeds,
                use_cache=True,
                past_key_values=None if outputs is None else outputs.past_key_values,
            )
            logits = self.model.gen_head(outputs.last_hidden_state[:, -1, :]).float()
            guided = logits[1] + float(cfg_weight) * (logits[0] - logits[1])
            if float(temperature) <= 1e-5:
                nxt = guided.argmax(dim=-1, keepdim=True)
            elif gumbel_noise is not None:
                log_p = torch.log_softmax(guided / float(temperature), dim=-1)
                nxt = (log_p + gumbel_noise[i]).argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(guided / float(temperature), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)
            generated[0, i] = nxt.squeeze(-1)
            pair = nxt.repeat(2).view(-1)
            embeds = self.model.prepare_gen_img_embeds(pair).unsqueeze(1)

        decoded = self.model.gen_vision_model.decode_code(
            generated.to(dtype=torch.int),
            shape=[1, 8, 24, 24],
        )
        arr = decoded.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)[0]
        arr = np.clip((arr + 1.0) / 2.0 * 255.0, 0, 255).round().astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        if return_tokens:
            return img, generated[0].detach().cpu()
        return img

    @torch.no_grad()
    def teacher_forced_t2i_cfg_logits(
        self,
        prompt: str,
        image_token_ids: torch.Tensor,
        cfg_weight: float = 5.0,
    ) -> torch.Tensor:
        """Single parallel forward pass computing CFG-guided `gen_head` logits [576, 16384] for all 576 image tokens."""
        input_ids = self.build_t2i_prompt_tokens(prompt)
        prompt_len = int(input_ids.numel())
        tokens = input_ids.unsqueeze(0).repeat(2, 1).to(self.device)
        tokens[1, 1:-1] = self.processor.pad_id
        prompt_embeds = self.model.language_model.get_input_embeddings()(tokens)

        img_toks = image_token_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        prev_img_embeds = self.model.prepare_gen_img_embeds(img_toks[:-1]).unsqueeze(0).expand(2, -1, -1)
        full_embeds = torch.cat([prompt_embeds, prev_img_embeds], dim=1)

        out = self.model.language_model.model(inputs_embeds=full_embeds, use_cache=False)
        hs = out.last_hidden_state[:, prompt_len - 1 : prompt_len - 1 + img_toks.numel(), :]
        logits = self.model.gen_head(hs).float()  # [2, 576, 16384]
        return logits[1] + float(cfg_weight) * (logits[0] - logits[1])

    @torch.no_grad()
    def understand_image(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int = 128,
        do_sample: bool = False,
    ) -> str:
        user_role, asst_role = self._chat_roles()
        conv = [
            {"role": user_role, "content": f"<image_placeholder>\n{question}", "images": ["input.png"]},
            {"role": asst_role, "content": ""},
        ]
        prep = self.processor(conversations=conv, images=[image.convert("RGB")], force_batchify=True).to(self.device, dtype=self.dtype)
        inputs_embeds = self.model.prepare_inputs_embeds(**prep)
        out = self.model.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=prep.attention_mask,
            pad_token_id=self.tokenizer.eos_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            use_cache=True,
        )
        return self.tokenizer.decode(out[0].cpu().tolist(), skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        do_sample: bool = False,
    ) -> str:
        user_role, asst_role = self._chat_roles()
        conv = [
            {"role": user_role, "content": prompt},
            {"role": asst_role, "content": ""},
        ]
        sft = self.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conv,
            sft_format=self.processor.sft_format,
            system_prompt=self.processor.system_prompt,
        )
        ids = torch.tensor([self.tokenizer.encode(sft)], device=self.device, dtype=torch.long)
        attn_mask = torch.ones_like(ids)
        out = self.model.language_model.generate(
            input_ids=ids,
            attention_mask=attn_mask,
            pad_token_id=self.tokenizer.eos_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            use_cache=True,
        )
        gen_ids = out[0, ids.shape[1] :].cpu().tolist()
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def load_janus_pipeline(
    repo_id_or_dir: Union[str, Path] = "deepseek-ai/Janus-1.3B",
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool = True,
    preunpack_w8: bool = False,
) -> Tuple[JanusConvRotPipeline, dict]:
    """Load Janus-1.3B / Janus-Pro-1B in BF16 or ConvRot INT8/INT6/INT4 from a single safetensors file."""
    MultiModalityCausalLM, MultiModalityConfig, _ = _import_janus_models()
    p_dir = Path(repo_id_or_dir)
    if not p_dir.exists():
        ignore = ["*.safetensors", "*.bin", "*.pt", "*.jpg", "*.png"] if checkpoint_path is not None else None
        p_dir = Path(snapshot_download(str(repo_id_or_dir), local_files_only=local_files_only, ignore_patterns=ignore))

    cfg_dict = json.loads((p_dir / "config.json").read_text(encoding="utf-8"))
    if "language_config" in cfg_dict and isinstance(cfg_dict["language_config"], dict):
        cfg_dict["language_config"]["_attn_implementation"] = "sdpa"
    config = MultiModalityConfig(**cfg_dict)
    processor = load_janus_processor(p_dir, local_files_only=local_files_only)

    model = MultiModalityCausalLM(config).to(dtype=dtype)
    if checkpoint_path is not None:
        sd = safetensors_load_file(str(checkpoint_path), device="cpu")
    else:
        st_files = sorted(p_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No safetensors files found in {p_dir}")
        sd = {}
        for sf in st_files:
            sd.update(safetensors_load_file(str(sf), device="cpu"))

    q_info = apply_convrot_state_dict(model, sd, dtype=dtype, preunpack_w8=preunpack_w8)
    del sd
    model.to(device=device).eval()
    return JanusConvRotPipeline(model, processor, device=device, dtype=dtype), q_info
