"""ComfyUI custom nodes for DeepSeek Janus-1.3B & Janus-Pro (BF16 & ConvRot INT8 / INT6 / INT4).

Nodes (`Janus` category):
  - JanusModelLoader       : Loads single-file ConvRot or BF16 checkpoints from ComfyUI/models/janus/
  - JanusTextToImage       : 384x384 autoregressive Text-to-Image (CFG=5.0, batch/parallel support, ComfyUI progress)
  - JanusImageUnderstanding: KV-cached Image Captioning / VQA (SigLIP-Large-384 + Llama)
  - JanusTextGeneration    : Pure EN/ZH text chat using the unified Llama backbone
"""
from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

import comfy.model_management as mm
import folder_paths
from comfy.utils import ProgressBar

from .janus_convrot import JanusConvRotPipeline, load_janus_pipeline

LOG = logging.getLogger("ComfyUI-Janus-ConvRot")

# ---------------------------------------------------------------------------
# Folder registration & checkpoint discovery (zero hardcoded paths)
# ---------------------------------------------------------------------------

_DEFAULT_JANUS_DIR = Path(folder_paths.models_dir) / "janus"
if "janus" not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["janus"] = (
        [str(_DEFAULT_JANUS_DIR)],
        folder_paths.supported_pt_extensions,
    )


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
    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    device = str(mm.get_torch_device())

    cache_key = (str(ckpt_path.resolve()), resolved_base, dtype_name, bool(preunpack_w8), device)
    if cache_key in _PIPE_CACHE:
        return _PIPE_CACHE[cache_key]

    # Release any previously cached Janus checkpoint before loading a new one
    if _PIPE_CACHE:
        _PIPE_CACHE.clear()
        gc.collect()
        mm.soft_empty_cache()

    LOG.info("Loading Janus checkpoint %s (base=%s, dtype=%s)", ckpt_path.name, resolved_base, dtype_name)
    pipe, q_info = load_janus_pipeline(
        repo_id_or_dir=resolved_base,
        checkpoint_path=ckpt_file,
        device=device,
        dtype=dtype,
        local_files_only=False,
        preunpack_w8=preunpack_w8,
    )
    LOG.info("Loaded Janus (%s)", q_info)
    _PIPE_CACHE[cache_key] = pipe
    return pipe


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
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "cfg_weight": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 15.0, "step": 0.1}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 8}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = "Janus"

    @torch.inference_mode()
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
        b = int(batch_size)
        image_tokens = 576
        pbar = ProgressBar(image_tokens)

        input_ids = pipe.build_t2i_prompt_tokens(prompt)
        tokens = input_ids.unsqueeze(0).repeat(b * 2, 1).to(pipe.device)
        tokens[1::2, 1:-1] = pipe.processor.pad_id

        gen = torch.Generator(device=pipe.device).manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
        embeds = pipe.model.language_model.get_input_embeddings()(tokens)
        generated = torch.zeros((b, image_tokens), dtype=torch.long, device=pipe.device)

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
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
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

    @torch.inference_mode()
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
        torch.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
        pil_img = _tensor_to_pil(image)
        conv = [
            {"role": "User", "content": f"<image_placeholder>\n{question}", "images": ["input.png"]},
            {"role": "Assistant", "content": ""},
        ]
        prep = janus_model.processor(conversations=conv, images=[pil_img], force_batchify=True).to(
            janus_model.device, dtype=janus_model.dtype
        )
        inputs_embeds = janus_model.model.prepare_inputs_embeds(**prep)
        gen_kwargs = dict(
            inputs_embeds=inputs_embeds,
            attention_mask=prep.attention_mask,
            pad_token_id=janus_model.tokenizer.eos_token_id,
            bos_token_id=janus_model.tokenizer.bos_token_id,
            eos_token_id=janus_model.tokenizer.eos_token_id,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            use_cache=True,
        )
        if do_sample:
            gen_kwargs["temperature"] = max(float(temperature), 1e-4)
            gen_kwargs["top_p"] = float(top_p)
        out = janus_model.model.language_model.generate(**gen_kwargs)
        ans = janus_model.tokenizer.decode(out[0].cpu().tolist(), skip_special_tokens=True).strip()
        return (ans,)


class JanusTextGeneration:
    """Pure English & Chinese text generation using Janus's unified Llama backbone."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "janus_model": ("JANUS_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": "Explain in two sentences why tides on Earth occur twice a day."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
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

    @torch.inference_mode()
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
        torch.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
        conv = [
            {"role": "User", "content": prompt},
            {"role": "Assistant", "content": ""},
        ]
        sft = janus_model.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conv,
            sft_format=janus_model.processor.sft_format,
            system_prompt=janus_model.processor.system_prompt,
        )
        ids = torch.tensor([janus_model.tokenizer.encode(sft)], device=janus_model.device, dtype=torch.long)
        attn_mask = torch.ones_like(ids)
        gen_kwargs = dict(
            input_ids=ids,
            attention_mask=attn_mask,
            pad_token_id=janus_model.tokenizer.eos_token_id,
            bos_token_id=janus_model.tokenizer.bos_token_id,
            eos_token_id=janus_model.tokenizer.eos_token_id,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            use_cache=True,
        )
        if do_sample:
            gen_kwargs["temperature"] = max(float(temperature), 1e-4)
            gen_kwargs["top_p"] = float(top_p)
        out = janus_model.model.language_model.generate(**gen_kwargs)
        gen_ids = out[0, ids.shape[1] :].cpu().tolist()
        ans = janus_model.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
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
