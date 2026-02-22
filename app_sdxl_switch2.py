import torch
import torchvision.transforms.functional as TF
import numpy as np
import random
import os
import sys
import gc
import json

from diffusers.utils import load_image
from diffusers import EulerDiscreteScheduler, T2IAdapter

from huggingface_hub import hf_hub_download
#import spaces
import gradio as gr

from pipeline_t2i_adapter import PhotoMakerStableDiffusionXLAdapterPipeline
from face_utils import FaceAnalysis2, analyze_faces

from style_template import styles
from aspect_ratio_template import aspect_ratios

# ============================================================
# Config file to remember last used checkpoint path
# ============================================================
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sdxl_switch_config.json")
DEFAULT_CKPT_DIR = ""

def load_config():
    """Load saved config (last checkpoint path)."""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def save_config(data):
    """Save config to disk."""
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"[Config] Failed to save: {e}", flush=True)

config = load_config()
INITIAL_CKPT_DIR = config.get("checkpoint_path", DEFAULT_CKPT_DIR)

# Default HuggingFace model (used on first launch)
DEFAULT_HF_MODEL = "SG161222/RealVisXL_V4.0"
DEFAULT_HF_LABEL = "RealVisXL_V4.0 (HuggingFace default)"

# ============================================================
# Scan a folder for .safetensors files (recursive into 1 level of subfolders)
# ============================================================
def scan_sdxl_models(models_dir):
    """Scan directory for .safetensors files. Returns dict of {display_name: full_path}."""
    models = {}
    if not models_dir or not os.path.isdir(models_dir):
        return models
    # Scan root level
    for f in sorted(os.listdir(models_dir)):
        full_path = os.path.join(models_dir, f)
        if os.path.isfile(full_path) and f.lower().endswith(".safetensors"):
            name = os.path.splitext(f)[0]
            models[name] = full_path
        # Also scan 1 level of subfolders
        elif os.path.isdir(full_path):
            for sf in sorted(os.listdir(full_path)):
                sf_path = os.path.join(full_path, sf)
                if os.path.isfile(sf_path) and sf.lower().endswith(".safetensors"):
                    subfolder = os.path.basename(full_path)
                    name = f"{subfolder}/{os.path.splitext(sf)[0]}"
                    models[name] = sf_path
    return models

available_models = scan_sdxl_models(INITIAL_CKPT_DIR)

# global variable
face_detector = FaceAnalysis2(providers=['CPUExecutionProvider', 'CUDAExecutionProvider'], allowed_modules=['detection', 'recognition'])
face_detector.prepare(ctx_id=0, det_size=(640, 640))

try:
    if torch.cuda.is_available():
        device = "cuda"
    elif sys.platform == "darwin" and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
except:
    device = "cpu"

MAX_SEED = np.iinfo(np.int32).max
STYLE_NAMES = list(styles.keys())
DEFAULT_STYLE_NAME = "Photographic (Default)"
ASPECT_RATIO_LABELS = list(aspect_ratios)
DEFAULT_ASPECT_RATIO = ASPECT_RATIO_LABELS[0]

enable_doodle_arg = False
photomaker_ckpt = hf_hub_download(repo_id="TencentARC/PhotoMaker-V2", filename="photomaker-v2.bin", repo_type="model")

if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
    torch_dtype = torch.bfloat16
else:
    torch_dtype = torch.float16

if device == "mps":
    torch_dtype = torch.float16

# load adapter (shared across all models)
adapter = T2IAdapter.from_pretrained(
    "TencentARC/t2i-adapter-sketch-sdxl-1.0", torch_dtype=torch_dtype, variant="fp16"
).to(device)

# ============================================================
# Pipeline loading helpers
# ============================================================
current_model_name = None
pipe = None

def load_pipeline_from_hf(model_id):
    """Load pipeline from a HuggingFace model ID (diffusers format)."""
    p = PhotoMakerStableDiffusionXLAdapterPipeline.from_pretrained(
        model_id,
        adapter=adapter,
        torch_dtype=torch_dtype,
        use_safetensors=True,
        variant="fp16",
    ).to(device)
    return p

def load_pipeline_from_single_file(safetensors_path):
    """Load pipeline from a local .safetensors checkpoint file."""
    p = PhotoMakerStableDiffusionXLAdapterPipeline.from_single_file(
        safetensors_path,
        adapter=adapter,
        torch_dtype=torch_dtype,
    ).to(device)
    return p

def apply_photomaker(p):
    """Apply PhotoMaker adapter, scheduler, fuse LoRA, and CUDA optimizations."""
    print("[apply_photomaker] Loading PhotoMaker adapter...", flush=True)
    p.load_photomaker_adapter(
        os.path.dirname(photomaker_ckpt),
        subfolder="",
        weight_name=os.path.basename(photomaker_ckpt),
        trigger_word="img",
        pm_version="v2",
    )
    print("[apply_photomaker] Moving id_encoder to device...", flush=True)
    p.id_encoder.to(device)
    print("[apply_photomaker] Setting scheduler...", flush=True)
    p.scheduler = EulerDiscreteScheduler.from_config(p.scheduler.config)
    print("[apply_photomaker] Fusing LoRA...", flush=True)
    p.fuse_lora()
    print("[apply_photomaker] Moving pipeline to device...", flush=True)
    p.to(device)
    print("[apply_photomaker] Pipeline ready on device.", flush=True)

    # --- CUDA optimizations ---
    if device == "cuda":
        p.vae.enable_slicing()
        print("[Optimization] Enabled VAE slicing", flush=True)
        p.vae.enable_tiling()
        print("[Optimization] Enabled VAE tiling", flush=True)

    return p

def load_model(model_name):
    """Load a model by display name. Returns status message."""
    global pipe, current_model_name

    if model_name == current_model_name:
        return f"Model already loaded: {model_name}"

    # Free old pipeline
    if pipe is not None:
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    print(f"[Model Switch] Loading: {model_name}", flush=True)

    try:
        if model_name == DEFAULT_HF_LABEL:
            pipe = load_pipeline_from_hf(DEFAULT_HF_MODEL)
        else:
            safetensors_path = available_models[model_name]
            pipe = load_pipeline_from_single_file(safetensors_path)

        pipe = apply_photomaker(pipe)
        current_model_name = model_name
        return f"Loaded: {model_name}"

    except Exception as e:
        current_model_name = None
        pipe = None
        return f"Failed to load {model_name}: {e}"

# ============================================================
# Checkpoint folder scanning (called from UI)
# ============================================================
def scan_checkpoint_folder(folder_path):
    """Scan a folder path, update available models, save config, return dropdown + status."""
    global available_models

    folder_path = folder_path.strip()
    if not folder_path:
        return (
            gr.update(choices=[DEFAULT_HF_LABEL], value=DEFAULT_HF_LABEL),
            "No folder path provided",
        )

    if not os.path.isdir(folder_path):
        return (
            gr.update(choices=[DEFAULT_HF_LABEL], value=DEFAULT_HF_LABEL),
            f"Folder not found: {folder_path}",
        )

    available_models = scan_sdxl_models(folder_path)
    choices = [DEFAULT_HF_LABEL] + list(available_models.keys())
    count = len(available_models)

    # Save path for next time
    save_config({"checkpoint_path": folder_path})

    status = f"Found {count} .safetensors file(s) in: {folder_path}"
    print(f"[Scan] {status}", flush=True)

    return (
        gr.update(choices=choices, value=DEFAULT_HF_LABEL),
        status,
    )

# ============================================================
# Load default model at startup
# ============================================================
startup_status = load_model(DEFAULT_HF_LABEL)
print(f"[Startup] {startup_status}", flush=True)

# ============================================================
# Image generation
# ============================================================
def generate_image(
    upload_images,
    prompt,
    negative_prompt,
    aspect_ratio_name,
    style_name,
    num_steps,
    style_strength_ratio,
    num_outputs,
    guidance_scale,
    seed,
    use_doodle,
    sketch_image,
    adapter_conditioning_scale,
    adapter_conditioning_factor,
    progress=gr.Progress(track_tqdm=True)
):
    if pipe is None:
        raise gr.Error("No model loaded! Please select and load a model first.")

    if use_doodle:
        sketch_image = sketch_image["composite"]
        r, g, b, a = sketch_image.split()
        sketch_image = a.convert("RGB")
        sketch_image = TF.to_tensor(sketch_image) > 0.5 # Inversion
        sketch_image = TF.to_pil_image(sketch_image.to(torch.float32))
        adapter_conditioning_scale = adapter_conditioning_scale
        adapter_conditioning_factor = adapter_conditioning_factor
    else:
        adapter_conditioning_scale = 0.
        adapter_conditioning_factor = 0.
        sketch_image = None

    # check the trigger word
    image_token_id = pipe.tokenizer.convert_tokens_to_ids(pipe.trigger_word)
    input_ids = pipe.tokenizer.encode(prompt)
    if image_token_id not in input_ids:
        raise gr.Error(f"Cannot find the trigger word '{pipe.trigger_word}' in text prompt! Please refer to step 2")

    if input_ids.count(image_token_id) > 1:
        raise gr.Error(f"Cannot use multiple trigger words '{pipe.trigger_word}' in text prompt!")

    # determine output dimensions by the aspect ratio
    output_w, output_h = aspect_ratios[aspect_ratio_name]
    print(f"[Debug] Generate image using aspect ratio [{aspect_ratio_name}] => {output_w} x {output_h}")

    # apply the style template
    prompt, negative_prompt = apply_style(style_name, prompt, negative_prompt)

    if upload_images is None:
        raise gr.Error(f"Cannot find any input face image! Please refer to step 1")

    input_id_images = []
    for img in upload_images:
        input_id_images.append(load_image(img))

    id_embed_list = []

    for img in input_id_images:
        img = np.array(img)
        img = img[:, :, ::-1]
        faces = analyze_faces(face_detector, img)
        if len(faces) > 0:
            id_embed_list.append(torch.from_numpy((faces[0]['embedding'])))

    if len(id_embed_list) == 0:
        raise gr.Error(f"No face detected, please update the input face image(s)")

    id_embeds = torch.stack(id_embed_list)

    generator = torch.Generator(device=device).manual_seed(seed)

    print("Start inference...")
    print(f"[Debug] Seed: {seed}")
    print(f"[Debug] Model: {current_model_name}")
    print(f"[Debug] Prompt: {prompt}, \n[Debug] Neg Prompt: {negative_prompt}")
    start_merge_step = int(float(style_strength_ratio) / 100 * num_steps)
    if start_merge_step > 30:
        start_merge_step = 30
    print(start_merge_step)
    images = pipe(
        prompt=prompt,
        width=output_w,
        height=output_h,
        input_id_images=input_id_images,
        negative_prompt=negative_prompt,
        num_images_per_prompt=num_outputs,
        num_inference_steps=num_steps,
        start_merge_step=start_merge_step,
        generator=generator,
        guidance_scale=guidance_scale,
        id_embeds=id_embeds,
        image=sketch_image,
        adapter_conditioning_scale=adapter_conditioning_scale,
        adapter_conditioning_factor=adapter_conditioning_factor,
    ).images
    return images, gr.update(visible=True)

def swap_to_gallery(images):
    return gr.update(value=images, visible=True), gr.update(visible=True), gr.update(visible=False)

def upload_example_to_gallery(images, prompt, style, negative_prompt):
    return gr.update(value=images, visible=True), gr.update(visible=True), gr.update(visible=False)

def remove_back_to_files():
    return gr.update(visible=False), gr.update(visible=False), gr.update(visible=True)

def change_doodle_space(use_doodle):
    if use_doodle:
        return gr.update(visible=True)
    else:
        return gr.update(visible=False)

def remove_tips():
    return gr.update(visible=False)

def randomize_seed_fn(seed: int, randomize_seed: bool) -> int:
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    return seed

def apply_style(style_name: str, positive: str, negative: str = "") -> tuple[str, str]:
    p, n = styles.get(style_name, styles[DEFAULT_STYLE_NAME])
    return p.replace("{prompt}", positive), n + ' ' + negative

def get_image_path_list(folder_name):
    image_basename_list = os.listdir(folder_name)
    image_path_list = sorted([os.path.join(folder_name, basename) for basename in image_basename_list])
    return image_path_list

def get_example():
    case = [
        [
            get_image_path_list('./examples/scarletthead_woman'),
            "instagram photo, portrait photo of a woman img, colorful, perfect face, natural skin, hard shadows, film grain",
            "(No style)",
            "(asymmetry, worst quality, low quality, illustration, 3d, 2d, painting, cartoons, sketch), open mouth",
        ],
        [
            get_image_path_list('./examples/newton_man'),
            "sci-fi, closeup portrait photo of a man img wearing the sunglasses in Iron man suit, face, slim body, high quality, film grain",
            "(No style)",
            "(asymmetry, worst quality, low quality, illustration, 3d, 2d, painting, cartoons, sketch), open mouth",
        ],
    ]
    return case

### Description and style
logo = r"""
<center><img src='https://photo-maker.github.io/assets/logo.png' alt='PhotoMaker logo' style="width:80px; margin-bottom:10px"></center>
"""
title = r"""
<h1 align="center">PhotoMaker V2 - SDXL Model Switcher v2</h1>
"""

description = r"""
<b>Official Gradio demo</b> for <a href='https://github.com/TencentARC/PhotoMaker' target='_blank'><b>PhotoMaker: Customizing Realistic Human Photos via Stacked ID Embedding</b></a>.<br>
<br>
<b>Important</b> Personalization steps:<br>
1. Upload images of someone you want to customize. One image is ok, but more is better.<br>
2. Enter a text prompt, making sure to <b>follow the class word</b> with the <b>trigger word</b>: <code>img</code>, such as: <code>man img</code> or <code>woman img</code>.<br>
3. Choose your preferred style template.<br>
4. <b>(Optional)</b> Select 'Enable Drawing Doodle...' and draw on the canvas.<br>
5. Click <b>Submit</b> to start customizing.
"""

article = r"""
If PhotoMaker V2 is helpful, please help to star the <a href='https://github.com/TencentARC/PhotoMaker' target='_blank'>Github Repo</a>. Thanks!
"""

tips = r"""
### Usage tips of PhotoMaker
1. Upload **more photos** of the person to be customized to **improve ID fidelity**.
2. If you find that the image quality is poor when using doodle for control, you can reduce the conditioning scale and factor of the adapter.
"""

css = '''
.gradio-container {width: 85% !important}
'''

# Build initial model choices
initial_choices = [DEFAULT_HF_LABEL] + list(available_models.keys())
initial_scan_status = f"Found {len(available_models)} .safetensors file(s) in: {INITIAL_CKPT_DIR}" if available_models else "No models scanned yet"

with gr.Blocks(css=css) as demo:
    gr.Markdown(logo)
    gr.Markdown(title)
    gr.Markdown(description)

    # ============================================================
    # Checkpoint Folder + Model Selector
    # ============================================================
    with gr.Group():
        gr.Markdown("### Checkpoint Folder")
        with gr.Row():
            ckpt_path_input = gr.Textbox(
                label="Checkpoints folder path",
                value=INITIAL_CKPT_DIR,
                placeholder=r"Paste your folder path here, e.g. D:\models\SDXL",
                scale=5,
            )
            scan_btn = gr.Button("Scan Folder", variant="primary", scale=1)

        scan_status = gr.Textbox(
            label="Scan Status",
            value=initial_scan_status,
            interactive=False,
        )

    with gr.Group():
        gr.Markdown("### Load Model")
        with gr.Row():
            model_dropdown = gr.Dropdown(
                label="Select SDXL Model",
                choices=initial_choices,
                value=DEFAULT_HF_LABEL,
                scale=5,
            )
            load_btn = gr.Button("Load Model", variant="primary", scale=1)

        model_status = gr.Textbox(
            label="Model Status",
            value=f"Loaded: {current_model_name}",
            interactive=False,
        )

    scan_btn.click(
        fn=scan_checkpoint_folder,
        inputs=ckpt_path_input,
        outputs=[model_dropdown, scan_status],
    )
    load_btn.click(fn=load_model, inputs=model_dropdown, outputs=model_status)

    gr.Markdown("---")

    with gr.Row():
        with gr.Column():
            files = gr.Files(
                        label="Drag (Select) 1 or more photos of your face",
                        file_types=["image"]
                    )
            uploaded_files = gr.Gallery(label="Your images", visible=False, columns=5, rows=1, height=200)
            with gr.Column(visible=False) as clear_button:
                remove_and_reupload = gr.ClearButton(value="Remove and upload new ones", components=files, size="sm")
            prompt = gr.Textbox(label="Prompt",
                       info="Try something like 'a photo of a man/woman img', 'img' is the trigger word.",
                       placeholder="A photo of a [man/woman img]...")
            style = gr.Dropdown(label="Style template", choices=STYLE_NAMES, value=DEFAULT_STYLE_NAME)
            aspect_ratio = gr.Dropdown(label="Output aspect ratio", choices=ASPECT_RATIO_LABELS, value=DEFAULT_ASPECT_RATIO)
            submit = gr.Button("Submit")

            enable_doodle = gr.Checkbox(
                label="Enable Drawing Doodle for Control", value=enable_doodle_arg,
                info="After enabling this option, PhotoMaker will generate content based on your doodle on the canvas, driven by the T2I-Adapter (Quality may be decreased)",
            )
            with gr.Accordion("T2I-Adapter-Doodle (Optional)", visible=False) as doodle_space:
                with gr.Row():
                    sketch_image = gr.Sketchpad(
                        label="Canvas",
                        type="pil",
                        crop_size=[1024,1024],
                        layers=False,
                        canvas_size=(350, 350),
                        brush=gr.Brush(default_size=5, colors=["#000000"], color_mode="fixed")
                    )
                    with gr.Group():
                        adapter_conditioning_scale = gr.Slider(
                            label="Adapter conditioning scale",
                            minimum=0.5,
                            maximum=1,
                            step=0.1,
                            value=0.7,
                        )
                        adapter_conditioning_factor = gr.Slider(
                            label="Adapter conditioning factor",
                            info="Fraction of timesteps for which adapter should be applied",
                            minimum=0.5,
                            maximum=1,
                            step=0.1,
                            value=0.8,
                        )
            with gr.Accordion(open=False, label="Advanced Options"):
                negative_prompt = gr.Textbox(
                    label="Negative Prompt",
                    placeholder="low quality",
                    value="nsfw, lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry",
                )
                num_steps = gr.Slider(
                    label="Number of sample steps",
                    minimum=20,
                    maximum=100,
                    step=1,
                    value=50,
                )
                style_strength_ratio = gr.Slider(
                    label="Style strength (%)",
                    minimum=15,
                    maximum=50,
                    step=1,
                    value=20,
                )
                num_outputs = gr.Slider(
                    label="Number of output images",
                    minimum=1,
                    step=1,
                    value=2,
                )
                guidance_scale = gr.Slider(
                    label="Guidance scale",
                    minimum=0.1,
                    maximum=10.0,
                    step=0.1,
                    value=5,
                )
                seed = gr.Slider(
                    label="Seed",
                    minimum=0,
                    maximum=MAX_SEED,
                    step=1,
                    value=0,
                )
                randomize_seed = gr.Checkbox(label="Randomize seed", value=True)
        with gr.Column():
            gallery = gr.Gallery(label="Generated Images", format="png")
            usage_tips = gr.Markdown(label="Usage tips of PhotoMaker", value=tips, visible=False)

        files.upload(fn=swap_to_gallery, inputs=files, outputs=[uploaded_files, clear_button, files])
        remove_and_reupload.click(fn=remove_back_to_files, outputs=[uploaded_files, clear_button, files])
        enable_doodle.select(fn=change_doodle_space, inputs=enable_doodle, outputs=doodle_space)

        input_list = [
            files,
            prompt,
            negative_prompt,
            aspect_ratio,
            style,
            num_steps,
            style_strength_ratio,
            num_outputs,
            guidance_scale,
            seed,
            enable_doodle,
            sketch_image,
            adapter_conditioning_scale,
            adapter_conditioning_factor
        ]

        submit.click(
            fn=remove_tips,
            outputs=usage_tips,
        ).then(
            fn=randomize_seed_fn,
            inputs=[seed, randomize_seed],
            outputs=seed,
            queue=False,
            api_name=False,
        ).then(
            fn=generate_image,
            inputs=input_list,
            outputs=[gallery, usage_tips]
        )

    gr.Examples(
        examples=get_example(),
        inputs=[files, prompt, style, negative_prompt],
        run_on_click=True,
        fn=upload_example_to_gallery,
        outputs=[uploaded_files, clear_button, files],
    )

    gr.Markdown(article)

demo.launch()
