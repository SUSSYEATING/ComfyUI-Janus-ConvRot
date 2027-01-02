"""ComfyUI custom nodes for DeepSeek Janus-1.3B & Janus-Pro (BF16 & ConvRot INT8 / INT6 / INT4).

Nodes (`Janus` category):
  - JanusModelLoader       : Loads single-file ConvRot or BF16 checkpoints from ComfyUI/models/janus/
  - JanusTextToImage       : 384x384 autoregressive Text-to-Image (CFG=5.0, batch/parallel support, ComfyUI progress)
  - JanusImageUnderstanding: KV-cached Image Captioning / VQA (SigLIP-Large-384 + Llama)
  - JanusTextGeneration    : Pure EN/ZH text chat using the unified Llama backbone
"""
from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import snapshot_download
from safetensors.torch import load_file as safetensors_load_file

import comfy.model_management as mm
import folder_paths
from comfy.utils import ProgressBar

from .janus_convrot import (
    JanusConvRotPipeline,
    _import_janus_models,
    apply_convrot_state_dict,
    load_janus_processor,
)
from .model_patcher import (
    JanusModelPatcher,
    enable_comfy_weight_streaming,
    hydrate_convrot_to_quantized_tensors,
)

LOG = logging.getLogger("ComfyUI-Janus-ConvRot")

# ---------------------------------------------------------------------------
# Folder registration & checkpoint discovery (zero hardcoded paths)
# ---------------------------------------------------------------------------

_DEFAULT_JANUS_DIR = Path(folder_paths.models_dir) / "janus"
if "janus" not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["janus"] = (
        [str(_DEFAULT_JANUS_DIR)],
        {".safetensors"},
    )

ALLOWED_BASE_REPOS = frozenset({
    "deepseek-ai/Janus-1.3B",
    "deepseek-ai/Janus-Pro-1B",
    "deepseek-ai/Janus-Pro-7B",
})


def _get_janus_roots() -> List[Path]:
    roots: List[Path] = []
    try:
        for p in folder_paths.get_folder_paths("janus"):
            pp = Path(p)
            if pp not in roots:
                roots.append(pp)
    except Exception:
        pass
    for key in ("diffusion_models", "unet", "checkpoints"):
        try:
            for p in folder_paths.get_folder_paths(key):
                cand = Path(p).parent / "janus"
                if cand.exists() and cand not in roots:
                    roots.append(cand)
        except Exception:
            pass
    if _DEFAULT_JANUS_DIR not in roots:
        roots.append(_DEFAULT_JANUS_DIR)
    return roots


def _chat_roles(processor) -> Tuple[str, str]:
    """Return the exact (user_role, assistant_role) expected by the model's SFT template
    ('User'/'Assistant' for Janus-1.3B; '<|User|>'/'<|Assistant|>' for Janus-Pro)."""
    try:
        roles = processor.new_chat_template().roles
        if roles and len(roles) >= 2:
            return str(roles[0]), str(roles[1])
    except Exception:
        pass
    return "User", "Assistant"


def _discover_janus_checkpoints() -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for root in _get_janus_roots():
        if not root.exists():
            continue
        for item in sorted(root.iterdir()):
            if item.is_file() and item.suffix == ".safetensors":
                found.setdefault(item.name, item)
            elif item.is_dir() and (item / "config.json").exists():
                found.setdefault(item.name, item)
    for key in ("diffusion_models", "unet", "checkpoints"):
        try:
            for p in folder_paths.get_folder_paths(key):
                root = Path(p)
                if not root.exists():
                    continue
                for item in sorted(root.iterdir()):
                    if item.is_file() and item.suffix == ".safetensors" and "janus" in item.name.lower():
                        found.setdefault(item.name, item)
        except Exception:
            pass
    return found


def _infer_base_repo(ckpt_name: str, explicit_base: str) -> str:
    if explicit_base and explicit_base != "auto":
        return explicit_base
    low = ckpt_name.lower()
    if "pro-7b" in low or "pro_7b" in low:
        return "deepseek-ai/Janus-Pro-7B"
    if "pro-1b" in low or "pro_1b" in low:
        return "deepseek-ai/Janus-Pro-1B"
    return "deepseek-ai/Janus-1.3B"


def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
    t = image[0] if image.ndim == 4 else image
    arr = np.clip(t.detach().cpu().float().numpy() * 255.0, 0, 255).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _pil_list_to_tensor(imgs: List[Image.Image]) -> torch.Tensor:
    arrs = [np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in imgs]
    return torch.from_numpy(np.stack(arrs, axis=0))


_PIPE_CACHE: Dict[tuple, JanusConvRotPipeline] = {}


def _get_or_load_pipeline(
    checkpoint: str,
    base_repo: str,
    dtype_name: str,
    preunpack_w8: bool,
) -> JanusConvRotPipeline:
    discovered = _discover_janus_checkpoints()
    if checkpoint not in discovered:
        raise FileNotFoundError(
            f"Janus checkpoint {checkpoint!r} not found. Place your .safetensors checkpoint in "
            f"ComfyUI/models/janus/ (or ComfyUI/models/diffusion_models/) and refresh."
        )
    ckpt_path = discovered[checkpoint]
    resolved_base = str(ckpt_path) if ckpt_path.is_dir() else _infer_base_repo(checkpoint, base_repo)
    ckpt_file = None if ckpt_path.is_dir() else ckpt_path
    if ckpt_file is not None and resolved_base not in ALLOWED_BASE_REPOS:
        raise ValueError(f"Unsupported base_config {resolved_base!r}; allowed: {sorted(ALLOWED_BASE_REPOS)}")
    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    load_device = mm.get_torch_device()
    offload_device = mm.unet_offload_device()

    cache_key = (str(ckpt_path.resolve()), resolved_base, dtype_name, bool(preunpack_w8), str(load_device))
    if cache_key in _PIPE_CACHE:
        return _PIPE_CACHE[cache_key]

    # Release any previously cached Janus checkpoint and prune from ComfyUI model registry
    if _PIPE_CACHE:
        for _old_pipe in list(_PIPE_CACHE.values()):
            _patcher = getattr(_old_pipe, "patcher", None)
            if _patcher is not None:
                try:
                    _patcher.detach(unpatch_all=True)
                except Exception:
                    pass
                try:
                    mm.current_loaded_models = [
                        lm for lm in mm.current_loaded_models if getattr(lm, "model", None) is not _patcher
                    ]
                except Exception:
                    pass
        _PIPE_CACHE.clear()
        gc.collect()
        mm.soft_empty_cache()

    LOG.info("Loading Janus checkpoint %s (base=%s, dtype=%s, DynamicVRAM)", ckpt_path.name, resolved_base, dtype_name)
    MultiModalityCausalLM, MultiModalityConfig, _ = _import_janus_models()
    p_dir = Path(resolved_base)
    if not p_dir.exists():
        ignore = ["*.safetensors", "*.bin", "*.pt", "*.jpg", "*.png"] if ckpt_file is not None else None
        p_dir = Path(snapshot_download(str(resolved_base), local_files_only=False, ignore_patterns=ignore, max_workers=1))

    cfg_dict = json.loads((p_dir / "config.json").read_text(encoding="utf-8"))
    if "language_config" in cfg_dict and isinstance(cfg_dict["language_config"], dict):
        cfg_dict["language_config"]["_attn_implementation"] = "sdpa"
    config = MultiModalityConfig(**cfg_dict)
    processor = load_janus_processor(p_dir, local_files_only=False)

    model = MultiModalityCausalLM(config).to(dtype=dtype)
    if ckpt_file is not None:
        sd = safetensors_load_file(str(ckpt_file), device="cpu")
    else:
        st_files = sorted(p_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No safetensors files found in {p_dir}")
        sd = {}
        for sf in st_files:
            sd.update(safetensors_load_file(str(sf), device="cpu"))

    hydrated_fmt = hydrate_convrot_to_quantized_tensors(sd, compute_dtype=dtype, preunpack_w8=preunpack_w8)
    if hydrated_fmt is not None or not any(k.endswith(".comfy_quant") for k in sd):
        try:
            from comfy.quant_ops import QuantizedTensor
        except Exception:
            QuantizedTensor = None

        # Pre-cast only non-QuantizedTensor floating weights in sd so persistent=False FP32 RoPE inv_freq stays FP32
        for k_sd, v_sd in list(sd.items()):
            if (QuantizedTensor is None or not isinstance(v_sd, QuantizedTensor)) and v_sd.is_floating_point() and v_sd.dtype != dtype:
                sd[k_sd] = v_sd.to(dtype=dtype)

        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"Janus state dict mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")

        model._apply(lambda t: t.to(device=offload_device) if t.device != offload_device else t)
        streamed = enable_comfy_weight_streaming(model)
        q_info = {"mode": "comfy_dynamic_vram", "format": hydrated_fmt or str(dtype), "streamed_modules": streamed}
    else:
        q_info = apply_convrot_state_dict(model, sd, dtype=dtype, preunpack_w8=preunpack_w8)
        model.to(device=offload_device)
        streamed = enable_comfy_weight_streaming(model)
        q_info["mode"] = "comfy_kitchen_module_fallback"
        q_info["streamed_modules"] = streamed
    del sd

    model.eval().requires_grad_(False)
    patcher = JanusModelPatcher.create(model, load_device, offload_device)
    pipe = JanusConvRotPipeline(model, processor, device=str(load_device), dtype=dtype)
    pipe.patcher = patcher
    LOG.info("Loaded Janus (%s)", q_info)
    _PIPE_CACHE[cache_key] = pipe
    return pipe


def _ensure_janus_loaded(pipe: JanusConvRotPipeline) -> torch.device:
    patcher = getattr(pipe, "patcher", None)
    if patcher is not None:
        mm.load_models_gpu([patcher])
        pipe.device = patcher.load_device
    return pipe.device


def _kv_decode_llama(
    pipe: JanusConvRotPipeline,
    device: torch.device,
    *,
    input_ids: Optional[torch.Tensor] = None,
    inputs_embeds: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 0.1,
    top_p: float = 0.95,
    seed: int = 42,
) -> str:
    """Device-safe KV-cached decode loop compatible with ComfyUI ModelPatcherDynamic weight streaming."""
    eos_id = pipe.tokenizer.eos_token_id
    gen = torch.Generator(device=device).manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    pbar = ProgressBar(int(max_new_tokens))

    out = pipe.model.language_model(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        use_cache=True,
    )
    past_kv = out.past_key_values
    logits = out.logits[:, -1, :]
    out_ids: List[int] = []

    for step in range(int(max_new_tokens)):
        mm.throw_exception_if_processing_interrupted()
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
        pbar.update_absolute(step + 1, int(max_new_tokens))
        if step + 1 >= int(max_new_tokens):
            break

        if attention_mask is not None:
            attention_mask = torch.cat(
                [attention_mask, torch.ones((attention_mask.shape[0], 1), device=device, dtype=attention_mask.dtype)],
                dim=1,
            )
        out = pipe.model.language_model(
            input_ids=next_tok,
            attention_mask=attention_mask,
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :]

    return pipe.tokenizer.decode(out_ids, skip_special_tokens=True).strip()


class JanusModelLoader:
    """Load a DeepSeek Janus-1.3B / Janus-Pro single-file ConvRot or BF16 checkpoint."""

    @classmethod
    def INPUT_TYPES(cls):
        choices = sorted(_discover_janus_checkpoints().keys()) or ["(place .safetensors in models/janus)"]
        return {
            "required": {
                "checkpoint": (choices, {"default": choices[0]}),
                "base_config": (
                    ["auto", "deepseek-ai/Janus-1.3B", "deepseek-ai/Janus-Pro-1B", "deepseek-ai/Janus-Pro-7B"],
                    {"default": "auto"},
                ),
                "dtype": (["bfloat16", "float16"], {"default": "bfloat16"}),
            },
            "optional": {
                "preunpack_w8": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("JANUS_PIPE",)
    RETURN_NAMES = ("janus_model",)
    FUNCTION = "load_model"
    CATEGORY = "Janus"

    def load_model(self, checkpoint: str, base_config: str = "auto", dtype: str = "bfloat16", preunpack_w8: bool = False):
        pipe = _get_or_load_pipeline(checkpoint, base_config, dtype, preunpack_w8)
        return (pipe,)


class JanusTextToImage:
    """Generate 384x384 images with DeepSeek Janus autoregressive VQ-16 decoding."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "janus_model": ("JANUS_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": "A cute red fox sitting in fresh white snow, sharp focus, wildlife photography."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "cfg_weight": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 15.0, "step": 0.1}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 8}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = "Janus"

    @torch.no_grad()
    def generate(
        self,
        janus_model: JanusConvRotPipeline,
        prompt: str,
        seed: int = 42,
        cfg_weight: float = 5.0,
        temperature: float = 1.0,
        batch_size: int = 1,
    ):
        pipe = janus_model
        device = _ensure_janus_loaded(pipe)
        b = int(batch_size)
        image_tokens = 576
        pbar = ProgressBar(image_tokens)

        input_ids = pipe.build_t2i_prompt_tokens(prompt)
        tokens = input_ids.unsqueeze(0).repeat(b * 2, 1).to(device)
        tokens[1::2, 1:-1] = pipe.processor.pad_id

        gen = torch.Generator(device=device).manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
        embeds = pipe.model.language_model.get_input_embeddings()(tokens)
        generated = torch.zeros((b, image_tokens), dtype=torch.long, device=device)

        outputs = None
        for i in range(image_tokens):
            mm.throw_exception_if_processing_interrupted()
            outputs = pipe.model.language_model.model(
                inputs_embeds=embeds,
                use_cache=True,
                past_key_values=None if outputs is None else outputs.past_key_values,
            )
            logits = pipe.model.gen_head(outputs.last_hidden_state[:, -1, :]).float()
            cond = logits[0::2]
            uncond = logits[1::2]
            guided = uncond + float(cfg_weight) * (cond - uncond)
            if float(temperature) <= 1e-5:
                nxt = guided.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(guided / float(temperature), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)
            generated[:, i] = nxt.squeeze(-1)
            pair = torch.cat([nxt, nxt], dim=1).reshape(-1)
            embeds = pipe.model.prepare_gen_img_embeds(pair).unsqueeze(1)
            pbar.update(1)

        decoded = pipe.model.gen_vision_model.decode_code(
            generated.to(dtype=torch.int),
            shape=[b, 8, 24, 24],
        )
        arr = decoded.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
        arr = np.clip((arr + 1.0) / 2.0, 0.0, 1.0)
        return (torch.from_numpy(arr),)


class JanusImageUnderstanding:
    """KV-cached multimodal image captioning & visual question answering."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "janus_model": ("JANUS_PIPE",),
                "image": ("IMAGE",),
                "question": ("STRING", {"multiline": True, "default": "Describe this image in detail."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "max_new_tokens": ("INT", {"default": 256, "min": 16, "max": 2048}),
                "do_sample": ("BOOLEAN", {"default": False}),
                "temperature": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.05, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "understand"
    CATEGORY = "Janus"

    @torch.no_grad()
    def understand(
        self,
        janus_model: JanusConvRotPipeline,
        image: torch.Tensor,
        question: str,
        seed: int = 42,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 0.1,
        top_p: float = 0.95,
    ):
        device = _ensure_janus_loaded(janus_model)
        pil_img = _tensor_to_pil(image)
        u_role, a_role = _chat_roles(janus_model.processor)
        conv = [
            {"role": u_role, "content": f"<image_placeholder>\n{question}", "images": ["input.png"]},
            {"role": a_role, "content": ""},
        ]
        prep = janus_model.processor(conversations=conv, images=[pil_img], force_batchify=True).to(
            device, dtype=janus_model.dtype
        )
        inputs_embeds = janus_model.model.prepare_inputs_embeds(**prep)
        ans = _kv_decode_llama(
            janus_model,
            device,
            inputs_embeds=inputs_embeds,
            attention_mask=prep.attention_mask,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
        )
        return (ans,)


class JanusTextGeneration:
    """Pure English & Chinese text generation using Janus's unified Llama backbone."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "janus_model": ("JANUS_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": "Explain in two sentences why tides on Earth occur twice a day."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "max_new_tokens": ("INT", {"default": 256, "min": 16, "max": 2048}),
                "do_sample": ("BOOLEAN", {"default": False}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.05, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "generate_text"
    CATEGORY = "Janus"

    @torch.no_grad()
    def generate_text(
        self,
        janus_model: JanusConvRotPipeline,
        prompt: str,
        seed: int = 42,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ):
        device = _ensure_janus_loaded(janus_model)
        u_role, a_role = _chat_roles(janus_model.processor)
        conv = [
            {"role": u_role, "content": prompt},
            {"role": a_role, "content": ""},
        ]
        sft = janus_model.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conv,
            sft_format=janus_model.processor.sft_format,
            system_prompt=janus_model.processor.system_prompt,
        )
        ids = torch.tensor([janus_model.tokenizer.encode(sft)], device=device, dtype=torch.long)
        attn_mask = torch.ones_like(ids)
        ans = _kv_decode_llama(
            janus_model,
            device,
            input_ids=ids,
            attention_mask=attn_mask,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
        )
        return (ans,)


NODE_CLASS_MAPPINGS = {
    "JanusModelLoader": JanusModelLoader,
    "JanusTextToImage": JanusTextToImage,
    "JanusImageUnderstanding": JanusImageUnderstanding,
    "JanusTextGeneration": JanusTextGeneration,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JanusModelLoader": "Janus Model Loader (ConvRot)",
    "JanusTextToImage": "Janus Text to Image",
    "JanusImageUnderstanding": "Janus Image Understanding",
    "JanusTextGeneration": "Janus Text Chat",
}
