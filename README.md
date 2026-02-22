# PhotoMaker2 SDXL Switcher

Customizing realistic human photos via Stacked ID Embedding ([PhotoMaker V2](https://github.com/TencentARC/PhotoMaker)) with **SDXL model switching** support.

Load any local SDXL `.safetensors` checkpoint directly from the Gradio UI -- no need to edit code.

## What it does

- Generate realistic human photos based on reference face images using PhotoMaker V2
- **Switch between any SDXL model** at runtime from the web UI
- Point to any folder containing `.safetensors` checkpoints (scans subfolders too)
- Remembers your last used checkpoint folder path between sessions
- Downloads as `.png` files
- Supports doodle-based control via T2I-Adapter

## How to use

1. **Install** via Pinokio (click Install)
2. **Start** the app (click Start)
3. In the web UI:
   - Paste your SDXL checkpoints folder path and click **Scan Folder**
   - Select a model from the dropdown and click **Load Model**
   - Upload one or more face photos
   - Write a prompt with the trigger word `img` (e.g. `a photo of a woman img`)
   - Choose a style and click **Submit**

## Supported models

Any SDXL-based `.safetensors` checkpoint works, including models from CivitAI, HuggingFace, etc. The default model is `RealVisXL V4.0` from HuggingFace.

Recommended realistic models for best face fidelity:
- JuggernautXL
- EpicRealismXL
- CyberRealisticXL
- RealVisXL

## API

### Generate image (Python)

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860/")
result = client.predict(
    files=["photo1.jpg", "photo2.jpg"],
    prompt="a photo of a woman img in a garden",
    negative_prompt="low quality",
    aspect_ratio_name="1:1 (1024x1024)",
    style_name="Photographic (Default)",
    num_steps=50,
    style_strength_ratio=20,
    num_outputs=2,
    guidance_scale=5,
    seed=0,
    api_name="/generate_image"
)
```

### Generate image (curl)

```bash
curl -X POST http://127.0.0.1:7860/api/generate_image \
  -H "Content-Type: application/json" \
  -d '{"data": [["photo1.jpg"], "a photo of a woman img", "low quality", "1:1 (1024x1024)", "Photographic (Default)", 50, 20, 2, 5, 0, false, null, 0.7, 0.8]}'
```

## Credits

- [PhotoMaker V2](https://github.com/TencentARC/PhotoMaker) by TencentARC
- [Diffusers](https://github.com/huggingface/diffusers) by HuggingFace
