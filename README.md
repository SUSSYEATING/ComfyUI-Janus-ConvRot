# ComfyUI-Janus-ConvRot

ComfyUI custom nodes for **[DeepSeek Janus-1.3B](https://huggingface.co/deepseek-ai/Janus-1.3B)** and **Janus-Pro** — supporting both **BF16** and single-file **ConvRot (`INT8`, `INT6`, `INT4`)** checkpoints via `comfy-kitchen` with native ComfyUI DynamicVRAM streaming (`CoreModelPatcher` / `ModelPatcherDynamic`) and **`transformers >= 5.x` / Python 3.10–3.14 compatibility** (no broken `git+https://github.com/deepseek-ai/Janus.git` install required).

---

## Supported Hugging Face Models

| Model | Precision | Hugging Face Repo |
| :--- | :--- | :--- |
| **Janus-1.3B ConvRot** | `INT8` (2.65 GB) / `INT6` (2.36 GB) / `INT4` (1.97 GB) | [SUSSYEATING/Janus-1.3B-ConvRot](https://huggingface.co/SUSSYEATING/Janus-1.3B-ConvRot) |
| **Janus-1.3B (Base)** | `BF16` (4.18 GB) | [deepseek-ai/Janus-1.3B](https://huggingface.co/deepseek-ai/Janus-1.3B) |

Browse all ConvRot models on [huggingface.co/SUSSYEATING](https://huggingface.co/SUSSYEATING).

---

## Nodes (`Janus` Category)

| Node | Display Name | Capabilities |
| :--- | :--- | :--- |
| `JanusModelLoader` | **Janus Model Loader (ConvRot)** | Loads single-file ConvRot `INT8`/`INT6`/`INT4` or BF16 checkpoints from `ComfyUI/models/janus/` (downloads only ~5 MB of config/tokenizer files on first run) |
| `JanusTextToImage` | **Janus Text to Image** | 384×384 autoregressive VQ-16 text-to-image (`cfg_weight=5.0`, `temperature=1.0`, batch support, live ComfyUI progress & interrupt) |
| `JanusImageUnderstanding` | **Janus Image Understanding** | KV-cached image captioning & visual question answering (SigLIP-Large-384 + Llama) |
| `JanusTextGeneration` | **Janus Text Chat** | English and Chinese text generation using Janus's unified Llama backbone |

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
1. Place any Janus `.safetensors` checkpoint (e.g. `janus-1.3b-int8-convrot.safetensors`, `int6`, or `int4`) into `ComfyUI/models/janus/` (or `ComfyUI/models/diffusion_models/`).
2. On first load, only the lightweight config & tokenizer files (~5 MB) download automatically from Hugging Face Hub and reuse offline afterward.
3. Restart ComfyUI and search under the **Janus** node category.

---

## Example Workflows

Drag any image below into ComfyUI to load the workflow, or download the JSON directly. Also available in ComfyUI's **Templates** browser after installing the node pack.

<table>
<tr>
<td align="center"><img src="example_workflows/janus_1_3b_t2i.png" width="180" alt="Text to Image"><br><b>Text to Image</b><br><a href="example_workflows/janus_1_3b_t2i.json">JSON</a> · <a href="example_workflows/janus_1_3b_t2i.png">PNG</a></td>
<td align="center"><img src="example_workflows/janus_1_3b_understanding.png" width="180" alt="Understanding"><br><b>Understanding</b><br><a href="example_workflows/janus_1_3b_understanding.json">JSON</a> · <a href="example_workflows/janus_1_3b_understanding.png">PNG</a></td>
<td align="center"><img src="example_workflows/janus_1_3b_text_chat.png" width="180" alt="Text Chat"><br><b>Text Chat</b><br><a href="example_workflows/janus_1_3b_text_chat.json">JSON</a> · <a href="example_workflows/janus_1_3b_text_chat.png">PNG</a></td>
</tr>
</table>

---

## License

Node code and vendored `janus/` modeling code are MIT-licensed (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE)). DeepSeek Janus model weights remain governed separately by the DeepSeek Model License v1.0.
