# ComfyUI-Janus-ConvRot

ComfyUI custom nodes for **[DeepSeek Janus-1.3B](https://huggingface.co/deepseek-ai/Janus-1.3B)**, **Janus-Pro**, and **[JanusFlow-1.3B](https://huggingface.co/deepseek-ai/JanusFlow-1.3B)** — supporting both **BF16** and single-file **ConvRot (`INT8`, `INT6`, `INT4`)** checkpoints via `comfy-kitchen` with native ComfyUI DynamicVRAM streaming (`CoreModelPatcher` / `ModelPatcherDynamic`) and **`transformers >= 5.x` / Python 3.10–3.14 compatibility** (no broken `git+https://github.com/deepseek-ai/Janus.git` install required).

---

## Supported Hugging Face Models

| Model | Precision | Hugging Face Repo |
| :--- | :--- | :--- |
| **Janus-1.3B ConvRot** | `INT8` (2.65 GB) / `INT6` (2.36 GB) / `INT4` (1.97 GB) | [SUSSYEATING/Janus-1.3B-ConvRot](https://huggingface.co/SUSSYEATING/Janus-1.3B-ConvRot) |
| **JanusFlow-1.3B ConvRot** | `INT8` (2.56 GB) / `INT6` (2.27 GB) / `INT4` (1.89 GB) | [SUSSYEATING/JanusFlow-1.3B-ConvRot](https://huggingface.co/SUSSYEATING/JanusFlow-1.3B-ConvRot) |
| **Upstream Janus / JanusFlow (Base)** | `BF16` (4.18 GB / 4.09 GB) | [deepseek-ai/Janus-1.3B](https://huggingface.co/deepseek-ai/Janus-1.3B) · [deepseek-ai/JanusFlow-1.3B](https://huggingface.co/deepseek-ai/JanusFlow-1.3B) |

Browse all ConvRot models on [huggingface.co/SUSSYEATING](https://huggingface.co/SUSSYEATING).

---

## Nodes

### Janus / Janus-Pro (`Janus` Category)

| Node | Display Name | Capabilities |
| :--- | :--- | :--- |
| `JanusModelLoader` | **Janus Model Loader (ConvRot)** | Loads single-file ConvRot `INT8`/`INT6`/`INT4` or BF16 checkpoints for `Janus-1.3B`, `Janus-Pro-1B`, and `Janus-Pro-7B` from `ComfyUI/models/janus/` with DynamicVRAM offloading (downloads only ~5 MB of config/tokenizer files on first run) |
| `JanusTextToImage` | **Janus Text to Image** | 384×384 autoregressive VQ-16 text-to-image (`cfg_weight=5.0`, `temperature=1.0`, batch support, live ComfyUI progress & interrupt) |
| `JanusImageUnderstanding` | **Janus Image Understanding** | KV-cached image captioning & visual question answering (SigLIP-Large-384 + Llama) |
| `JanusTextGeneration` | **Janus Text Chat** | English and Chinese text generation using Janus's unified Llama backbone |

### JanusFlow (`Janus/JanusFlow` Category)

| Node | Display Name | Capabilities |
| :--- | :--- | :--- |
| `JanusFlowModelLoader` | **JanusFlow Model Loader (ConvRot)** | Loads single-file ConvRot `INT8`/`INT6`/`INT4` or BF16 checkpoints for `JanusFlow-1.3B` from `ComfyUI/models/janus/` (also scans `models/janusflow/` and `models/diffusion_models/`) with DynamicVRAM stage offloading across JanusFlow + SDXL-VAE |
| `JanusFlowTextToImage` | **JanusFlow Text to Image** | 384×384 rectified-flow text-to-image (`30` steps, `cfg_weight=2.0`, `stabilityai/sdxl-vae`, batch support, live progress & interrupt) |
| `JanusFlowImageUnderstanding` | **JanusFlow Image Understanding** | KV-cached image captioning & visual question answering (SigLIP-Large-384 + Llama) |
| `JanusFlowTextGeneration` | **JanusFlow Text Chat** | English and Chinese text generation using JanusFlow's unified Llama backbone |

---

## Installation

### Option 1: ComfyUI Manager / ComfyUI Registry
Search for **ComfyUI Janus ConvRot** in ComfyUI Manager, or run:
```bash
comfy node install comfyui-janus-convrot
```

### Option 2: Manual Git Clone
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/SUSSYEATING/ComfyUI-Janus-ConvRot.git
pip install -r ComfyUI-Janus-ConvRot/requirements.txt
```

### Model Placement
1. Place any Janus, Janus-Pro, or JanusFlow `.safetensors` checkpoint (e.g. `janus-1.3b-int8-convrot.safetensors`, `janusflow-1.3b-int8-convrot.safetensors`, `int6`, or `int4`) into `ComfyUI/models/janus/` (JanusFlow also scans `ComfyUI/models/janusflow/` and `ComfyUI/models/diffusion_models/`).
2. On first load, lightweight config/tokenizer files (~5 MB) — and `stabilityai/sdxl-vae` for JanusFlow T2I — download automatically from Hugging Face Hub and reuse offline afterward.
3. Restart ComfyUI and search under the **Janus** or **Janus/JanusFlow** node categories.

---

## Example Workflows

Drag any image below into ComfyUI to load the workflow, or download the JSON directly. Also available in ComfyUI's **Templates** browser after installing the node pack.

<table>
<tr>
<td align="center"><img src="example_workflows/janus_1_3b_t2i.png" width="180" alt="Janus Text to Image"><br><b>Janus Text to Image</b><br><a href="example_workflows/janus_1_3b_t2i.json">JSON</a> · <a href="example_workflows/janus_1_3b_t2i.png">PNG</a></td>
<td align="center"><img src="example_workflows/janus_1_3b_understanding.png" width="180" alt="Janus Understanding"><br><b>Janus Understanding</b><br><a href="example_workflows/janus_1_3b_understanding.json">JSON</a> · <a href="example_workflows/janus_1_3b_understanding.png">PNG</a></td>
<td align="center"><img src="example_workflows/janus_1_3b_text_chat.png" width="180" alt="Janus Text Chat"><br><b>Janus Text Chat</b><br><a href="example_workflows/janus_1_3b_text_chat.json">JSON</a> · <a href="example_workflows/janus_1_3b_text_chat.png">PNG</a></td>
</tr>
<tr>
<td align="center"><img src="example_workflows/janusflow_1_3b_t2i.png" width="180" alt="JanusFlow Text to Image"><br><b>JanusFlow Text to Image</b><br><a href="example_workflows/janusflow_1_3b_t2i.json">JSON</a> · <a href="example_workflows/janusflow_1_3b_t2i.png">PNG</a></td>
<td align="center"><img src="example_workflows/janusflow_1_3b_understanding.png" width="180" alt="JanusFlow Understanding"><br><b>JanusFlow Understanding</b><br><a href="example_workflows/janusflow_1_3b_understanding.json">JSON</a> · <a href="example_workflows/janusflow_1_3b_understanding.png">PNG</a></td>
<td align="center"><img src="example_workflows/janusflow_1_3b_text_chat.png" width="180" alt="JanusFlow Text Chat"><br><b>JanusFlow Text Chat</b><br><a href="example_workflows/janusflow_1_3b_text_chat.json">JSON</a> · <a href="example_workflows/janusflow_1_3b_text_chat.png">PNG</a></td>
</tr>
</table>

---

## License

Node code and vendored `janus/` modeling code are MIT-licensed (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE)). DeepSeek model weights remain governed separately by their respective upstream licenses (DeepSeek Model License v1.0 for Janus-1.3B; MIT License for Janus-Pro and JanusFlow-1.3B).
