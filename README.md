# ComfyUI-Janus-ConvRot

ComfyUI custom nodes for **DeepSeek Janus-1.3B**, **Janus-Pro**, and **JanusFlow-1.3B** supporting single-file **ConvRot (INT8 / INT6 / INT4)** and **BF16** `.safetensors` checkpoints with full ComfyUI **DynamicVRAM** (`ModelPatcherDynamic` / `comfy.model_management`) stage offloading.

## Nodes

### Janus / Janus-Pro (`Janus`)
- **Janus Model Loader (ConvRot)** — Loads single-file `.safetensors` checkpoints for `Janus-1.3B`, `Janus-Pro-1B`, and `Janus-Pro-7B` from `ComfyUI/models/janus/` with DynamicVRAM offloading.
- **Janus Text to Image** — `384x384` autoregressive VQ-16 text-to-image generation (`CFG=5.0`).
- **Janus Image Understanding** — KV-cached multimodal image captioning and VQA (SigLIP-Large-384 + Llama).
- **Janus Text Chat** — Pure EN/ZH text generation using the unified Llama backbone.

### JanusFlow (`Janus/JanusFlow`)
- **JanusFlow Model Loader (ConvRot)** — Loads single-file `.safetensors` checkpoints for `JanusFlow-1.3B` from `ComfyUI/models/janus/` (also scans `models/janusflow/` and `models/diffusion_models/`) with DynamicVRAM stage offloading across JanusFlow + SDXL-VAE.
- **JanusFlow Text to Image** — `384x384` rectified-flow text-to-image generation (`30` steps, `CFG=2.0`, `stabilityai/sdxl-vae`).
- **JanusFlow Image Understanding** — KV-cached multimodal image captioning and VQA.
- **JanusFlow Text Chat** — Pure EN/ZH text generation using the unified Llama backbone.

## Installation

Install via ComfyUI Manager / ComfyUI Registry (`comfyui-janus-convrot`) or clone into `ComfyUI/custom_nodes/ComfyUI-Janus-ConvRot`:

```bash
pip install -r requirements.txt
```

Place `.safetensors` checkpoints in `ComfyUI/models/janus/`. Example drag-and-drop subgraph workflows for both Janus and JanusFlow are in `example_workflows/`.
