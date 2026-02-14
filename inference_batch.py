# qwen_multiple_angles_infer.py
import os
import gc
import argparse
import random
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

# Qwen Image Edit
from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel
from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3

from pathlib import Path
from tqdm import tqdm

# -----------------------------
# Config
# -----------------------------
DTYPE = torch.bfloat16

# Keep your local paths (edit if needed)
QWEN_IMAGE_MODEL_PATH = "/mnt/cache/yangquan/cache/huggingface/hub/Qwen-Image-Edit-2511"
QWEN_IMAGE_RAPID_MODEL_PATH = "/mnt/cache/yangquan/cache/huggingface/hub/Qwen-Image-Edit-Rapid-AIO"

# Only keep Multiple-Angles LoRA
MULTIPLE_ANGLES_LORA = {
    "repo": "dx8152/Qwen-Edit-2509-Multiple-angles",
    "weights": "镜头转换.safetensors",
    "adapter_name": "multiple-angles",
}

NEGATIVE_PROMPT = (
    "worst quality, low quality, bad anatomy, bad hands, text, error, missing fingers, "
    "extra digit, fewer digits, cropped, jpeg artifacts, signature, watermark, username, blurry"
)

MAX_SEED = np.iinfo(np.int32).max


def update_dimensions_on_upload(image: Image.Image) -> tuple[int, int]:
    """Match your original logic: longest side -> 1024, keep aspect, align to 8."""
    if image is None:
        return 1024, 1024

    original_width, original_height = image.size

    if original_width > original_height:
        new_width = 1024
        aspect_ratio = original_height / original_width
        new_height = int(new_width * aspect_ratio)
    else:
        new_height = 1024
        aspect_ratio = original_width / original_height
        new_width = int(new_height * aspect_ratio)

    new_width = (new_width // 8) * 8
    new_height = (new_height // 8) * 8
    return new_width, new_height


def load_images(paths: List[str]) -> List[Image.Image]:
    imgs: List[Image.Image] = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        imgs.append(img)
    if not imgs:
        raise ValueError("No valid images loaded.")
    return imgs


def build_pipeline(device: torch.device) -> QwenImageEditPlusPipeline:
    print("CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch.__version__ =", torch.__version__)
    print("Using device:", device)

    pipe = QwenImageEditPlusPipeline.from_pretrained(
        QWEN_IMAGE_MODEL_PATH,
        transformer=QwenImageTransformer2DModel.from_pretrained(
            QWEN_IMAGE_RAPID_MODEL_PATH,
            subfolder="transformer",
            torch_dtype=DTYPE,
            device_map="cuda" if device.type == "cuda" else None,
        ),
        torch_dtype=DTYPE,
    ).to(device)

    # Try Flash Attention 3 (optional)
    try:
        pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())
        print("Flash Attention 3 Processor set successfully.")
    except Exception as e:
        print(f"Warning: Could not set FA3 processor: {e}")

    return pipe


def load_multiple_angles_lora(pipe: QwenImageEditPlusPipeline):
    spec = MULTIPLE_ANGLES_LORA
    print("--- Loading LoRA: Multiple-Angles ---")
    pipe.load_lora_weights(
        spec["repo"],
        weight_name=spec["weights"],
        adapter_name=spec["adapter_name"],
    )
    pipe.set_adapters([spec["adapter_name"]], adapter_weights=[1.0])


@torch.inference_mode()
def run_infer(
    pipe: QwenImageEditPlusPipeline,
    device: torch.device,
    image_paths: List[str],
    prompt: str,
    out_path: str,
    seed: Optional[int],
    randomize_seed: bool,
    guidance_scale: float,
    steps: int,
):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pil_images = load_images(image_paths)

    # dimensions from first image (same as your app)
    width, height = update_dimensions_on_upload(pil_images[0])

    # seed
    if randomize_seed or seed is None:
        seed = random.randint(0, MAX_SEED)

    generator = torch.Generator(device=device).manual_seed(int(seed))

    print(f"Prompt: {prompt}")
    print(f"Seed: {seed}")
    print(f"Steps: {steps}")
    print(f"True CFG Scale: {guidance_scale}")
    print(f"Size: {width}x{height}")
    print(f"Input images: {len(pil_images)}")
    print("Running inference...")

    result = pipe(
        image=pil_images,  # list of PIL images (same as your Gradio version)
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        height=height,
        width=width,
        num_inference_steps=int(steps),
        generator=generator,
        true_cfg_scale=float(guidance_scale),
    ).images[0]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    result.save(out_path)
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run Qwen-Image-Edit Multiple-Angles inference (no Gradio)."
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        help="Input images directory."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Rotate the camera 45 degrees to the right.",
        help="Edit prompt.",
    )
    parser.add_argument(
        "--prompt_txt",
        type=str,
        default="prompt text file",
        help="Edit prompt.",
    )
    parser.add_argument("--out", type=str, default="output.png", help="Output image path.")
    parser.add_argument("--out_dir", type=str, help="Output dir path.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (int).")
    parser.add_argument(
        "--randomize-seed",
        action="store_true",
        help="If set, ignores --seed and uses a random seed.",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
        help="true_cfg_scale in your pipeline.",
    )
    parser.add_argument("--steps", type=int, default=4, help="Inference steps.")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pipe = build_pipeline(device)
    load_multiple_angles_lora(pipe)

    prompt_txt_path = args.prompt_txt
    prompts = [
        line.strip()
        for line in Path(prompt_txt_path).read_text(encoding="utf-8").splitlines()
        if line.strip()  # 跳过空行
    ]
    print(f"Loaded {len(prompts)} prompts")

    output_path = args.out_dir
    os.makedirs(output_path, exist_ok=True)

    images_dir = Path(args.images_dir)
    images = sorted(images_dir.rglob("*.png"))
    print("Found:", len(images), "images.")

    for image_path in tqdm(images):
        # 用文件名(不含.png)作为该图的输出子目录名
        img_id = image_path.stem  # e.g. 007518_seed7560_2x3_img1_Add
        img_out_dir = os.path.join(output_path, img_id)
        os.makedirs(img_out_dir, exist_ok=True)

        for index, prompt in enumerate(prompts):
            out_file = os.path.join(img_out_dir, f"{index:03d}.png")

            run_infer(
                pipe=pipe,
                device=device,
                image_paths=[str(image_path)],  # 或者直接 image_path，看 run_infer 需要什么类型
                prompt=prompt,
                out_path=out_file,
                seed=args.seed,
                randomize_seed=args.randomize_seed,
                guidance_scale=args.guidance_scale,
                steps=args.steps,
            )

if __name__ == "__main__":
    main()
