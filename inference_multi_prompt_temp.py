# qwen_multiple_angles_infer.py
import os
import gc
import argparse
import random
from typing import List, Optional
import json

import numpy as np
import torch
from PIL import Image

# Qwen Image Edit
from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel
from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3

from pathlib import Path
from tqdm import tqdm
import random
from pathlib import Path

import boto3
import tempfile
from botocore.client import Config
import io

# ============================================================
# 配置区域 - 根据你的网络环境修改
# ============================================================

# S3 访问密钥（Access Key ID）
AWS_ACCESS_KEY = '6EB0792D927D458584E29958B958D22E'
# S3 秘密密钥（Secret Access Key）
AWS_SECRET_KEY = '9D407B59553C44C6AD0080967F344C3E'
# 桶名称
BUCKET_NAME = 'edit-data'
# S3 端点地址
# 商汤内网机器使用内网端点（速度快，免流量）
S3_ENDPOINT_INTERNAL = 'https://aoss-internal.cn-fz-01.fjscmsapi-oss.com'
# 外部机器使用外网端点
S3_ENDPOINT_EXTERNAL = 'https://aoss.cn-fz-01.fjscmsapi-oss.com'
# 【重要】根据你的网络环境选择端点
# 如果你在商汤内部机器上，使用内网端点
# 如果你在其他机器上，请改为外网端点
S3_ENDPOINT = S3_ENDPOINT_INTERNAL  # 默认使用内网端点


def upload_pil_image_to_s3(s3_client, bucket_name, image, s3_key, format="PNG"):
    buf = io.BytesIO()
    image.save(buf, format=format)
    data = buf.getvalue()

    content_type = "image/png" if format.upper() == "PNG" else "image/jpeg"

    s3_client.put_object(
        Bucket=bucket_name,
        Key=s3_key,
        Body=data,
        ContentType=content_type,
    )
    return f"s3://{bucket_name}/{s3_key}"


# ============================================================
# 从桶中下载文件到临时文件
# ============================================================
def download_to_temp(s3_client, bucket_name, s3_key):
    """
    从 S3 桶中下载文件到本地临时文件

    参数:
        s3_client: S3 客户端对象
        bucket_name: 桶名称
        s3_key: 文件在桶中的 key（路径）

    返回:
        临时文件的路径
    """
    # 获取文件扩展名（如 .png, .jpg）
    # 这样临时文件也会有正确的扩展名
    _, ext = os.path.splitext(s3_key)

    # 创建一个临时文件
    # delete=False 表示关闭文件后不自动删除，我们稍后手动删除
    # suffix=ext 表示临时文件使用原文件的扩展名
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    temp_path = temp_file.name  # 获取临时文件路径
    temp_file.close()  # 关闭文件句柄，以便 boto3 可以写入

    # 从 S3 下载文件到临时路径
    # bucket_name: 桶名称
    # s3_key: 文件在桶中的 key
    # temp_path: 本地保存路径
    s3_client.download_file(bucket_name, s3_key, temp_path)
    return temp_path

def load_image_from_s3(s3_client, bucket_name, s3_key):
    """
    从 S3 桶中读取图像，返回 PIL Image 对象
    使用临时文件方式，读取完成后自动删除临时文件

    参数:
        s3_client: S3 客户端对象
        bucket_name: 桶名称
        s3_key: 图像在桶中的 key（路径）

    返回:
        PIL.Image 对象
    """
    temp_path = None  # 初始化临时文件路径变量

    try:
        # 步骤1: 下载图像到临时文件
        temp_path = download_to_temp(s3_client, bucket_name, s3_key)

        # 步骤2: 使用 PIL 打开图像
        image = Image.open(temp_path).convert("RGB")

        # 步骤3: 将图像数据加载到内存中
        # 这一步很重要！load() 会将图像数据完全读入内存
        # 这样即使删除临时文件，图像数据仍然可用
        image.load()

        # 返回图像对象
        return [image]

    finally:
        # 步骤4: 清理临时文件
        # finally 块确保无论是否出错都会执行清理
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)  # 删除临时文件
def create_s3_client():
    """
    创建并返回一个 S3 客户端对象

    boto3 是 AWS 官方的 Python SDK，也兼容其他 S3 协议的对象存储服务
    """
    # 创建 S3 客户端
    s3_client = boto3.client(
        's3',                                    # 服务类型为 S3
        endpoint_url=S3_ENDPOINT,                # S3 服务端点地址
        aws_access_key_id=AWS_ACCESS_KEY,        # 访问密钥 ID
        aws_secret_access_key=AWS_SECRET_KEY,    # 秘密访问密钥
        config=Config(signature_version='s3')    # 使用 S3 签名版本
    )
    return s3_client
def init_s3_client():
    # ========== 步骤1: 创建 S3 客户端 ==========
    print("正在创建 S3 客户端...")
    print(f"使用端点: {S3_ENDPOINT}")
    s3_client = create_s3_client()
    print("S3 客户端创建成功！\n")
    return s3_client

# -----------------------------
# Config
# -----------------------------
DTYPE = torch.bfloat16

# Keep your local paths (edit if needed)
QWEN_IMAGE_MODEL_PATH = "/mnt/cache/yangquan/cache/huggingface/hub/Qwen-Image-Edit-2511"
QWEN_IMAGE_RAPID_MODEL_PATH = "/mnt/cache/yangquan/cache/huggingface/hub/Qwen-Image-Edit-Rapid-AIO"

# Only keep Multiple-Angles LoRA
# MULTIPLE_ANGLES_LORA = {
#     "repo": "dx8152/Qwen-Edit-2509-Multiple-angles",
#     "weights": "镜头转换.safetensors",
#     "adapter_name": "multiple-angles",
# }
RELIGHT_LORA = {
    "repo": "dx8152/Qwen-Image-Edit-2509-Relight",
    "weights": "Qwen-Edit-Relight.safetensors",
    "adapter_name": "relight",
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
    # spec = MULTIPLE_ANGLES_LORA
    spec = RELIGHT_LORA
    print("--- Loading LoRA: Relighting ---")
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
    s3_client: boto3.client,
):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # MARK:
    # pil_images = load_images(image_paths)
    pil_images = load_image_from_s3(s3_client, BUCKET_NAME, image_paths)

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

    # os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # result.save(out_path)
    # print(f"Saved: {out_path}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run Qwen-Image-Edit Multiple-Angles inference (no Gradio)."
    )
    parser.add_argument(
        "--input_json",
        type=str,
        default="Input json path.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="Input json path.",
    )
    parser.add_argument(
        "--prompt_txt",
        type=str,
        default="prompt text file",
        help="Edit prompt.",
    )
    parser.add_argument(
        "--prompt_txt2",
        type=str,
        default="prompt text 2 file",
        help="Edit prompt.",
    )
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

    # S3 client
    s3_client = init_s3_client()

    # Prepare data
    input_json = args.input_json
    print("正在处理:", input_json)
    with open(input_json, "r", encoding='utf-8') as f:
        data = json.load(f)

    # Load pipeline
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = build_pipeline(device)
    load_multiple_angles_lora(pipe)

    result_list = []

    for item in tqdm(data[:10]):

        # MARK: 过滤不同视角为 [] 的项
        diff_view_paths = item["diff-view-filter"]
        if len(diff_view_paths) == 0:
            continue

        for index,diff_view_path in enumerate(diff_view_paths):
            # Prepare prompts: 10% text2, 90% text1
            if random.random() < 0.9:
                prompt_txt_path = args.prompt_txt
            else:
                prompt_txt_path = args.prompt_txt2
            prompts_prepare = [
                line.strip()
                for line in Path(prompt_txt_path).read_text(encoding="utf-8").splitlines()
                if line.strip()  # 跳过空行
            ]
            prompt = random.sample(prompts_prepare, 1)[0]     # 选择1个提示词

            p = Path(item['edited_item_image_url'])
            # output_key = f"relighting-image2/{p.parent.name}/{p.stem}"
            output_key = f"relighting-image2-change/{p.parent.name}/{p.stem}"
            save_path = os.path.join(output_key, f"{index:03d}.png")
            result = run_infer(
                        pipe=pipe,
                        device=device,
                        image_paths=diff_view_path,
                        prompt=prompt,
                        out_path=save_path,
                        seed=args.seed,
                        randomize_seed=args.randomize_seed,
                        guidance_scale=args.guidance_scale,
                        steps=args.steps,
                        s3_client=s3_client,
                    )
            upload_pil_image_to_s3(s3_client, BUCKET_NAME, result, save_path, format="PNG")
        item["relighting_dir"] = output_key
        result_list.append(item)

    ouput_json = args.output_json
    with open(ouput_json, "w",encoding='utf-8') as f:
        json.dump(result_list, f, indent=2)
    print(f"保存数据: {len(result_list)} 到 {ouput_json}")

if __name__ == "__main__":
    main()
