"""ComfyUI custom nodes for DeepSeek JanusFlow-1.3B (BF16 & ConvRot INT8 / INT6 / INT4) with full DynamicVRAM offloading.

Nodes (`JanusFlow` category):
  - JanusFlowModelLoader        : Loads single-file ConvRot or BF16 checkpoints from ComfyUI/models/janus/
  - JanusFlowTextToImage        : 384x384 Rectified-Flow T2I (CFG=2.0, 30 steps, SDXL-VAE decode, DynamicVRAM)
  - JanusFlowImageUnderstanding : KV-cached Image Captioning / VQA (SigLIP-Large-384 + Llama-1.3B)
  - JanusFlowTextGeneration     : Pure EN/ZH text chat using the unified Llama backbone
"""
from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers.models import AutoencoderKL
from huggingface_hub import snapshot_download
from safetensors.torch import load_file as safetensors_load_file

import comfy.model_management as mm
import folder_paths
from comfy.utils import ProgressBar

from .janusflow_convrot import (
    ALLOWED_BASE_REPOS,
    ALLOWED_VAE_REPOS,
    DEFAULT_T2I_CFG,
    DEFAULT_T2I_STEPS,
    JanusFlowConvRotPipeline,
    _import_janusflow_models,
    _verify_no_meta_tensors,
    apply_convrot_state_dict,
    init_janusflow_empty,
    load_janusflow_processor,
)
from .model_patcher import (
    JanusFlowModelPatcher,
    enable_comfy_weight_streaming,
    hydrate_convrot_to_quantized_tensors,
)

LOG = logging.getLogger("ComfyUI-JanusFlow-ConvRot")

_DEFAULT_JANUS_DIR = Path(folder_paths.models_dir) / "janus"
_DEFAULT_JANUSFLOW_DIR = Path(folder_paths.models_dir) / "janusflow"
if "janus" not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["janus"] = (
        [str(_DEFAULT_JANUS_DIR)],
        {".safetensors"},
    )
if "janusflow" not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["janusflow"] = (
        [str(_DEFAULT_JANUSFLOW_DIR), str(_DEFAULT_JANUS_DIR)],
        {".safetensors"},
    )


class JanusFlowModelHandle:
    """Opaque handle holding a ComfyUI DynamicVRAM-managed JanusFlow pipeline."""

    def __init__(self, pipeline: JanusFlowConvRotPipeline, checkpoint_name: str, q_format: str):
        self.pipeline = pipeline
        self.checkpoint_name = checkpoint_name
        self.q_format = q_format


def _get_janus_roots() -> List[Path]:
    roots: List[Path] = []
    for folder_key in ("janus", "janusflow"):
        try:
            for p in folder_paths.get_folder_paths(folder_key):
                pp = Path(p)
                if pp not in roots:
                    roots.append(pp)
        except Exception:
            pass
    for key in ("diffusion_models", "unet", "checkpoints"):
        try:
            for p in folder_paths.get_folder_paths(key):
                for sub in ("janus", "janusflow"):
                    cand = Path(p).parent / sub
                    if cand.exists() and cand not in roots:
                        roots.append(cand)
        except Exception:
            pass
    for default_dir in (_DEFAULT_JANUS_DIR, _DEFAULT_JANUSFLOW_DIR):
        if default_dir not in roots:
            roots.append(default_dir)
    return roots


def _discover_janusflow_checkpoints() -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for root in _get_janus_roots():
        if not root.exists():
            continue
        for item in sorted(root.iterdir()):
            if item.is_file() and item.suffix.lower() == ".safetensors":
                found.setdefault(item.name, item)
    for key in ("diffusion_models", "unet", "checkpoints"):
        try:
            for p in folder_paths.get_folder_paths(key):
                root = Path(p)
                if not root.exists():
                    continue
                for item in sorted(root.iterdir()):
                    if item.is_file() and item.suffix.lower() == ".safetensors" and "janusflow" in item.name.lower():
                        found.setdefault(item.name, item)
        except Exception:
            pass
    return found


def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
    t = image[0] if image.ndim == 4 else image
    arr = np.clip(t.detach().cpu().float().numpy() * 255.0, 0, 255).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _pil_list_to_tensor(imgs: List[Image.Image]) -> torch.Tensor:
    arrs = [np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in imgs]
    return torch.from_numpy(np.stack(arrs, axis=0))


_PIPE_CACHE: Dict[tuple, JanusFlowModelHandle] = {}


def _get_or_load_handle(
    checkpoint: str,
    base_repo: str,
    vae_repo: str,
    dtype_name: str,
    preunpack_w8: bool,
) -> JanusFlowModelHandle:
    if base_repo not in ALLOWED_BASE_REPOS:
        raise ValueError(f"Unsupported base_repo {base_repo!r}; allowed: {sorted(ALLOWED_BASE_REPOS)}")
    if vae_repo not in ALLOWED_VAE_REPOS:
        raise ValueError(f"Unsupported vae_repo {vae_repo!r}; allowed: {sorted(ALLOWED_VAE_REPOS)}")

    discovered = _discover_janusflow_checkpoints()
    if checkpoint not in discovered:
        raise FileNotFoundError(
            f"JanusFlow checkpoint {checkpoint!r} not found. Place your .safetensors checkpoint in "
            f"ComfyUI/models/janus/ (or ComfyUI/models/diffusion_models/) and refresh."
        )
    ckpt_path = discovered[checkpoint]
    if ckpt_path.suffix.lower() != ".safetensors":
        raise ValueError("Only .safetensors checkpoints are supported.")

    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    load_device = mm.get_torch_device()
    offload_device = mm.unet_offload_device()

    cache_key = (str(ckpt_path.resolve()), base_repo, vae_repo, dtype_name, bool(preunpack_w8), str(load_device))
    if cache_key in _PIPE_CACHE:
        return _PIPE_CACHE[cache_key]

    if _PIPE_CACHE:
        for _old_handle in _PIPE_CACHE.values():
            for _p_attr in ("model_patcher", "vae_patcher"):
                _patcher = getattr(_old_handle.pipeline, _p_attr, None)
                if _patcher is not None:
                    try:
                        if hasattr(_patcher, "detach"):
                            _patcher.detach(unpatch_all=True)
                        elif hasattr(_patcher, "unpatch_model"):
                            _patcher.unpatch_model(device_to=offload_device)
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

    LOG.info("Loading JanusFlow %s (dtype=%s, DynamicVRAM stage offloading)", ckpt_path.name, dtype_name)
    MultiModalityCausalLM, MultiModalityConfig, _ = _import_janusflow_models()
    p_dir = Path(
        snapshot_download(
            base_repo,
            ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.jpg", "*.png"],
            max_workers=1,
        )
    )
    cfg_dict = json.loads((p_dir / "config.json").read_text(encoding="utf-8"))
    if "language_config" in cfg_dict and isinstance(cfg_dict["language_config"], dict):
        cfg_dict["language_config"]["_attn_implementation"] = "sdpa"
    config = MultiModalityConfig(**cfg_dict)
    processor = load_janusflow_processor(p_dir, local_files_only=False)

    model = init_janusflow_empty(config)

    sd = safetensors_load_file(str(ckpt_path), device="cpu")
    hydrated_fmt = hydrate_convrot_to_quantized_tensors(sd, compute_dtype=dtype, preunpack_w8=preunpack_w8)
    if hydrated_fmt is not None or not any(k.endswith(".comfy_quant") for k in sd):
        try:
            from comfy.quant_ops import QuantizedTensor
        except Exception:
            QuantizedTensor = None

        # Cast ONLY non-QuantizedTensor floating tensors in sd BEFORE load_state_dict so FP32 RoPE inv_freq stays FP32!
        for k_sd, v_sd in list(sd.items()):
            if (QuantizedTensor is None or not isinstance(v_sd, QuantizedTensor)) and v_sd.is_floating_point() and v_sd.dtype != dtype:
                sd[k_sd] = v_sd.to(dtype=dtype)

        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"JanusFlow state dict mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")
        _verify_no_meta_tensors(model)

        # Device-only offload so persistent=False FP32 buffers (LlamaRotaryEmbedding.inv_freq) are never downcast!
        model._apply(lambda t: t.to(device=offload_device) if t.device != offload_device else t)
        enable_comfy_weight_streaming(model)
        q_fmt = hydrated_fmt or dtype_name
    else:
        q_info = apply_convrot_state_dict(model, sd, dtype=dtype, preunpack_w8=preunpack_w8)
        _verify_no_meta_tensors(model)
        model.to(device=offload_device)
        enable_comfy_weight_streaming(model)
        q_fmt = q_info["format"]
    del sd
    model.eval().requires_grad_(False)
    model_patcher = JanusFlowModelPatcher.create(model, load_device, offload_device)

    vae_dtype = torch.bfloat16 if (dtype == torch.bfloat16 or vae_repo == "stabilityai/sdxl-vae") else dtype
    vae = AutoencoderKL.from_pretrained(vae_repo, use_safetensors=True)
    vae.eval().requires_grad_(False).to(device=offload_device, dtype=vae_dtype)
    enable_comfy_weight_streaming(vae)
    vae_patcher = JanusFlowModelPatcher.create(vae, load_device, offload_device)

    pipe = JanusFlowConvRotPipeline(
        model=model,
        processor=processor,
        vae=vae,
        device=load_device,
        dtype=dtype,
        model_patcher=model_patcher,
        vae_patcher=vae_patcher,
    )
    handle = JanusFlowModelHandle(pipe, checkpoint_name=ckpt_path.name, q_format=q_fmt)
    _PIPE_CACHE[cache_key] = handle
    return handle


def _kv_decode_llama(
    pipe: JanusFlowConvRotPipeline,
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


class JanusFlowModelLoader:
    """Load a DeepSeek JanusFlow-1.3B single-file ConvRot or BF16 checkpoint."""

    @classmethod
    def INPUT_TYPES(cls):
        choices = sorted(_discover_janusflow_checkpoints().keys()) or ["(place .safetensors in models/janus)"]
        return {
            "required": {
                "checkpoint": (choices, {"default": choices[0]}),
                "base_repo": (sorted(ALLOWED_BASE_REPOS), {"default": "deepseek-ai/JanusFlow-1.3B"}),
                "vae_repo": (sorted(ALLOWED_VAE_REPOS), {"default": "stabilityai/sdxl-vae"}),
                "dtype": (["bfloat16", "float16"], {"default": "bfloat16"}),
            },
            "optional": {
                "preunpack_w8": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("JANUSFLOW_MODEL",)
    RETURN_NAMES = ("janusflow_model",)
    FUNCTION = "load_model"
    CATEGORY = "Janus/JanusFlow"

    def load_model(
        self,
        checkpoint: str,
        base_repo: str = "deepseek-ai/JanusFlow-1.3B",
        vae_repo: str = "stabilityai/sdxl-vae",
        dtype: str = "bfloat16",
        preunpack_w8: bool = False,
    ):
        handle = _get_or_load_handle(checkpoint, base_repo, vae_repo, dtype, preunpack_w8)
        return (handle,)


class JanusFlowTextToImage:
    """Generate 384x384 images with DeepSeek JanusFlow-1.3B rectified flow + SDXL-VAE."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "janusflow_model": ("JANUSFLOW_MODEL",),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "A cute red fox sitting in fresh white snow, sharp focus, wildlife photography.",
                    },
                ),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "steps": ("INT", {"default": DEFAULT_T2I_STEPS, "min": 1, "max": 100}),
                "cfg_weight": ("FLOAT", {"default": DEFAULT_T2I_CFG, "min": 1.0, "max": 15.0, "step": 0.1}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 8}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = "Janus/JanusFlow"

    @torch.no_grad()
    def generate(
        self,
        janusflow_model: JanusFlowModelHandle,
        prompt: str,
        seed: int = 42,
        steps: int = DEFAULT_T2I_STEPS,
        cfg_weight: float = DEFAULT_T2I_CFG,
        batch_size: int = 1,
    ):
        pipe = janusflow_model.pipeline
        pbar = ProgressBar(int(steps))

        def _cb(cur: int, tot: int):
            mm.throw_exception_if_processing_interrupted()
            pbar.update_absolute(cur, tot)

        imgs = pipe.generate_image(
            prompt=prompt,
            cfg_weight=float(cfg_weight),
            num_inference_steps=int(steps),
            seed=int(seed),
            batch_size=int(batch_size),
            progress_callback=_cb,
        )
        if isinstance(imgs, Image.Image):
            imgs = [imgs]
        return (_pil_list_to_tensor(imgs),)


class JanusFlowImageUnderstanding:
    """KV-cached multimodal image captioning & visual question answering for JanusFlow-1.3B."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "janusflow_model": ("JANUSFLOW_MODEL",),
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
    CATEGORY = "Janus/JanusFlow"

    @torch.no_grad()
    def understand(
        self,
        janusflow_model: JanusFlowModelHandle,
        image: torch.Tensor,
        question: str,
        seed: int = 42,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 0.1,
        top_p: float = 0.95,
    ):
        pipe = janusflow_model.pipeline
        device = pipe._activate_stage(pipe.model_patcher)
        pil_img = _tensor_to_pil(image)
        conv = [
            {"role": "User", "content": f"<image_placeholder>\n{question}", "images": ["input.png"]},
            {"role": "Assistant", "content": ""},
        ]
        prep = pipe.processor(conversations=conv, images=[pil_img], force_batchify=True).to(device, dtype=pipe.dtype)
        inputs_embeds = pipe.model.prepare_inputs_embeds(**prep)
        ans = _kv_decode_llama(
            pipe,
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


class JanusFlowTextGeneration:
    """Pure English & Chinese text generation using JanusFlow's unified Llama backbone."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "janusflow_model": ("JANUSFLOW_MODEL",),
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
    CATEGORY = "Janus/JanusFlow"

    @torch.no_grad()
    def generate_text(
        self,
        janusflow_model: JanusFlowModelHandle,
        prompt: str,
        seed: int = 42,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ):
        pipe = janusflow_model.pipeline
        device = pipe._activate_stage(pipe.model_patcher)
        conv = [
            {"role": "User", "content": prompt},
            {"role": "Assistant", "content": ""},
        ]
        sft = pipe.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conv,
            sft_format=pipe.processor.sft_format,
            system_prompt=pipe.processor.system_prompt,
        )
        ids = torch.tensor([pipe.tokenizer.encode(sft)], device=device, dtype=torch.long)
        attn_mask = torch.ones_like(ids)
        ans = _kv_decode_llama(
            pipe,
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
    "JanusFlowModelLoader": JanusFlowModelLoader,
    "JanusFlowTextToImage": JanusFlowTextToImage,
    "JanusFlowImageUnderstanding": JanusFlowImageUnderstanding,
    "JanusFlowTextGeneration": JanusFlowTextGeneration,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JanusFlowModelLoader": "JanusFlow Model Loader (ConvRot)",
    "JanusFlowTextToImage": "JanusFlow Text to Image",
    "JanusFlowImageUnderstanding": "JanusFlow Image Understanding",
    "JanusFlowTextGeneration": "JanusFlow Text Chat",
}
