import os
import argparse
import gradio as gr
import torch
import random
import tempfile
from PIL import Image
from diffusers import QwenImageEditPlusPipeline, DiffusionPipeline
import zipfile
from io import BytesIO

# Global cache for loaded pipelines keyed by model path
PIPELINES = {}
CURRENT_MODEL_PATH = None

# Detect device and dtype similar to edit-2509.py
if torch.cuda.is_available():
    TORCH_DTYPE = torch.bfloat16
    DEVICE = "cuda"
    GPU_COUNT = torch.cuda.device_count()
else:
    TORCH_DTYPE = torch.float32
    DEVICE = "cpu"
    GPU_COUNT = 0

# Aspect ratios from main.py
ASPECT_RATIOS = {
    "1:1": (1328, 1328),
    "16:9": (1664, 928),
    "9:16": (928, 1664),
    "4:3": (1472, 1140),
    "3:4": (1140, 1472),
    "3:2": (1584, 1056),
    "2:3": (1056, 1584),
}

# Positive magic words from main.py
POSITIVE_MAGIC = {
    "en": "Ultra HD, 4K, cinematic composition.",
    "zh": "超清，4K，电影级构图"
}


def generate_random_seed():
    """生成随机种子"""
    return random.randint(0, 2**32 - 1)


def load_pipeline(model_path: str, pipeline_type: str = "edit"):
    global PIPELINES, CURRENT_MODEL_PATH

    # Create a unique key for the pipeline type and path
    pipeline_key = f"{pipeline_type}:{model_path}"
    
    # Return cached pipeline if already loaded for this model path and type
    if pipeline_key in PIPELINES:
        return PIPELINES[pipeline_key]

    # Load the appropriate pipeline type
    if pipeline_type == "edit":
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            model_path,
            torch_dtype=TORCH_DTYPE,
            low_cpu_mem_usage=True,
            device_map="balanced" if GPU_COUNT >= 2 else None,
        )
    else:  # text2img
        pipe = DiffusionPipeline.from_pretrained(
            model_path,
            torch_dtype=TORCH_DTYPE,
            low_cpu_mem_usage=True,
            device_map="balanced" if GPU_COUNT >= 2 else None,
        )

    if GPU_COUNT >= 2:
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
    else:
        pipe = pipe.to(DEVICE)
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()

    pipe.set_progress_bar_config(disable=None)

    PIPELINES[pipeline_key] = pipe
    CURRENT_MODEL_PATH = model_path
    return pipe


def infer_edit(
    image1: Image.Image,
    image2: Image.Image,
    image3: Image.Image,
    num_edit_images: int,
    prompt: str,
    model_path: str,
    true_cfg_scale: float,
    negative_prompt: str,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
    num_images_per_prompt: int,
    progress=gr.Progress(track_tqdm=True),
):
    # 根据选择的图片数量构建图片列表
    images = []
    if image1 is not None:
        images.append(image1)
    if num_edit_images >= 2 and image2 is not None:
        images.append(image2)
    if num_edit_images >= 3 and image3 is not None:
        images.append(image3)
    
    # 验证图片数量
    if len(images) < num_edit_images:
        raise gr.Error(f"请上传 {num_edit_images} 张图片。当前只上传了 {len(images)} 张。")
    
    if len(images) == 0:
        raise gr.Error("请至少上传一张图片。")

    if not model_path or not os.path.exists(model_path):
        raise gr.Error(
            f"模型路径不存在：{model_path}。请确认模型已下载并提供正确路径。"
        )

    pipe = load_pipeline(model_path, "edit")

    gen = torch.manual_seed(int(seed)) if seed is not None else None

    inputs = {
        "image": images,
        "prompt": prompt,
        "generator": gen,
        "true_cfg_scale": float(true_cfg_scale),
        "negative_prompt": negative_prompt if negative_prompt is not None else " ",
        "num_inference_steps": int(num_inference_steps),
        "guidance_scale": float(guidance_scale),
        "num_images_per_prompt": int(num_images_per_prompt),
    }

    with torch.inference_mode():
        output = pipe(**inputs)
        output_image = output.images[0]
        return output_image


def infer_text2img(
    prompt: str,
    model_path: str,
    aspect_ratio: str,
    negative_prompt: str,
    num_inference_steps: int,
    true_cfg_scale: float,
    seed: int,
    num_images: int,
    use_magic_words: bool,
    magic_language: str,
    progress=gr.Progress(track_tqdm=True),
):
    if not model_path or not os.path.exists(model_path):
        raise gr.Error(
            f"模型路径不存在：{model_path}。请确认模型已下载并提供正确路径。"
        )

    pipe = load_pipeline(model_path, "text2img")
    
    # Add magic words if enabled
    final_prompt = prompt
    if use_magic_words and magic_language in POSITIVE_MAGIC:
        final_prompt = prompt + " " + POSITIVE_MAGIC[magic_language]
    
    # Get dimensions from aspect ratio
    width, height = ASPECT_RATIOS[aspect_ratio]
    
    # Generate multiple images with different seeds
    generated_images = []
    base_seed = int(seed) if seed is not None else 42
    
    for i in range(num_images):
        current_seed = base_seed + i
        
        # Set up generator for the appropriate device
        if GPU_COUNT >= 2:
            generator = torch.Generator(device="cuda:0").manual_seed(current_seed)
        else:
            generator = torch.Generator(device=DEVICE).manual_seed(current_seed)
        
        progress(i / num_images, f"生成第 {i+1}/{num_images} 张图片...")
        
        with torch.inference_mode():
            image = pipe(
                prompt=final_prompt,
                negative_prompt=negative_prompt if negative_prompt else " ",
                width=width,
                height=height,
                num_inference_steps=int(num_inference_steps),
                true_cfg_scale=float(true_cfg_scale),
                generator=generator
            ).images[0]
            
            generated_images.append(image)
    
    # If multiple images, create a zip file
    if num_images > 1:
        # Create a temporary file for the ZIP
        temp_zip = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
        temp_zip_path = temp_zip.name
        temp_zip.close()
        
        with zipfile.ZipFile(temp_zip_path, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for i, img in enumerate(generated_images):
                img_buffer = BytesIO()
                img.save(img_buffer, format='PNG')
                zip_file.writestr(f"generated_image_{i+1}_seed_{base_seed + i}.png", img_buffer.getvalue())
        
        return generated_images[0], temp_zip_path
    else:
        return generated_images[0], None


def build_ui(default_edit_model="", default_text2img_model=""):
    with gr.Blocks(title="Qwen Image 多功能前端") as demo:
        gr.Markdown("""
        ### Qwen Image 多功能前端
        支持图像编辑和文本生成图像两种模式。
        """)

        with gr.Tabs():
            # 图像编辑标签页
            with gr.TabItem("图像编辑"):
                gr.Markdown("上传1-3张图片并自定义提示词（prompt），生成融合编辑结果。")
                
                # 图片数量选择器
                num_edit_images = gr.Slider(
                    1, 3, value=2, step=1, label="图片数量"
                )
                
                # 动态图片上传组件
                with gr.Row():
                    image1 = gr.Image(label="Image 1", type="pil")
                    image2 = gr.Image(label="Image 2", type="pil", visible=True)
                    image3 = gr.Image(label="Image 3", type="pil", visible=False)

                edit_prompt = gr.Textbox(
                    label="Prompt",
                    value="",
                    placeholder="请输入图像编辑的提示词...",
                    lines=2,
                )

                edit_model_path = gr.Textbox(
                    label="编辑模型路径",
                    value=default_edit_model,
                    placeholder="请输入编辑模型路径，如：/path/to/Qwen-Image-Edit-2509",
                    lines=1,
                )

                with gr.Accordion("编辑高级参数", open=False):
                    edit_true_cfg_scale = gr.Slider(
                        0.0, 10.0, value=4.0, step=0.1, label="true_cfg_scale"
                    )
                    edit_negative_prompt = gr.Textbox(
                        label="negative_prompt", value=" ", lines=1
                    )
                    edit_num_inference_steps = gr.Slider(
                        10, 100, value=40, step=1, label="num_inference_steps"
                    )
                    edit_guidance_scale = gr.Slider(
                        0.0, 5.0, value=1.0, step=0.1, label="guidance_scale"
                    )
                    with gr.Row():
                        edit_seed = gr.Number(value=-1, label="seed", precision=0, scale=4)
                        edit_random_seed_btn = gr.Button("🎲 随机种子", scale=1, size="sm")
                    edit_num_images_per_prompt = gr.Slider(
                        1, 4, value=1, step=1, label="num_images_per_prompt"
                    )

                edit_run_btn = gr.Button("生成编辑图片")
                edit_output_image = gr.Image(label="编辑输出图片")

                # 动态显示图片上传组件的函数
                def update_image_visibility(num_imgs):
                    return [
                        gr.update(visible=True),  # image1 始终可见
                        gr.update(visible=num_imgs >= 2),  # image2
                        gr.update(visible=num_imgs >= 3),  # image3
                    ]

                num_edit_images.change(
                    fn=update_image_visibility,
                    inputs=[num_edit_images],
                    outputs=[image1, image2, image3]
                )

                edit_run_btn.click(
                    fn=infer_edit,
                    inputs=[
                        image1, image2, image3, num_edit_images, edit_prompt, edit_model_path,
                        edit_true_cfg_scale, edit_negative_prompt,
                        edit_num_inference_steps, edit_guidance_scale,
                        edit_seed, edit_num_images_per_prompt,
                    ],
                    outputs=edit_output_image,
                    api_name="generate_edit",
                )
                
                # 图像编辑随机种子按钮事件
                edit_random_seed_btn.click(
                    fn=generate_random_seed,
                    outputs=edit_seed
                )

            # 文本生成图像标签页
            with gr.TabItem("文本生成图像"):
                gr.Markdown("输入文本描述生成图像，支持批量生成和多种宽高比。")
                
                text2img_prompt = gr.Textbox(
                    label="Prompt",
                    value="",
                    placeholder="请输入文本描述来生成图像...",
                    lines=3,
                )

                text2img_model_path = gr.Textbox(
                    label="文本生成图像模型路径",
                    value=default_text2img_model,
                    placeholder="请输入文本生成图像模型路径，如：/path/to/Qwen-Image",
                    lines=1,
                )

                with gr.Row():
                    aspect_ratio = gr.Dropdown(
                        choices=list(ASPECT_RATIOS.keys()),
                        value="16:9",
                        label="宽高比",
                    )
                    num_images = gr.Slider(
                        1, 10, value=1, step=1, label="生成图片数量"
                    )

                with gr.Row():
                    use_magic_words = gr.Checkbox(
                        label="使用正面魔法词", value=True
                    )
                    magic_language = gr.Radio(
                        choices=["en", "zh"], value="en", label="魔法词语言"
                    )

                with gr.Accordion("文本生成高级参数", open=False):
                    text2img_negative_prompt = gr.Textbox(
                        label="negative_prompt", value=" ", lines=1
                    )
                    text2img_num_inference_steps = gr.Slider(
                        10, 100, value=50, step=1, label="num_inference_steps"
                    )
                    text2img_true_cfg_scale = gr.Slider(
                        0.0, 10.0, value=4.0, step=0.1, label="true_cfg_scale"
                    )
                    with gr.Row():
                        text2img_seed = gr.Number(value=-1, label="base_seed", precision=0, scale=4)
                        text2img_random_seed_btn = gr.Button("🎲 随机种子", scale=1, size="sm")

                text2img_run_btn = gr.Button("生成图片")
                
                with gr.Row():
                    text2img_output_image = gr.Image(label="生成的图片（预览第一张）")
                    text2img_download = gr.File(label="下载所有图片（ZIP）", visible=False)

                def update_download_visibility(num_imgs):
                    return gr.update(visible=num_imgs > 1)

                num_images.change(
                    fn=update_download_visibility,
                    inputs=[num_images],
                    outputs=[text2img_download]
                )

                text2img_run_btn.click(
                    fn=infer_text2img,
                    inputs=[
                        text2img_prompt, text2img_model_path, aspect_ratio,
                        text2img_negative_prompt, text2img_num_inference_steps,
                        text2img_true_cfg_scale, text2img_seed, num_images,
                        use_magic_words, magic_language,
                    ],
                    outputs=[text2img_output_image, text2img_download],
                    api_name="generate_text2img",
                )
                
                # 文本生成图像随机种子按钮事件
                text2img_random_seed_btn.click(
                    fn=generate_random_seed,
                    outputs=text2img_seed
                )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen Image 多功能前端 - 支持图像编辑和文本生成图像",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基本启动
  python app.py
  
  # 启用外网访问分享功能
  python app.py --share
  
  # 指定模型路径
  python app.py --edit-model /path/to/edit/model --text2img-model /path/to/text2img/model
  
  # 组合使用
  python app.py --share --edit-model /path/to/edit/model --port 8080

注意事项:
  - 使用 --share 参数会生成公开的外网访问链接，请注意安全
  - 模型路径需要指向有效的模型目录
  - 默认端口为 7860，可通过 --port 参数修改
        """
    )
    
    parser.add_argument(
        "--share",
        action="store_true",
        help="启用 Gradio 外网访问分享功能（生成公开链接）"
    )
    
    parser.add_argument(
        "--edit-model",
        type=str,
        default="",
        help="图像编辑模型路径（如：/path/to/Qwen-Image-Edit-2509）"
    )
    
    parser.add_argument(
        "--text2img-model", 
        type=str,
        default="",
        help="文本生成图像模型路径（如：/path/to/Qwen-Image）"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="服务器端口号（默认：7860）"
    )
    
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="服务器主机地址（默认：127.0.0.1）"
    )
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    print("=" * 60)
    print("🚀 启动 Qwen Image 多功能前端")
    print("=" * 60)
    print(f"📍 服务器地址: {args.host}:{args.port}")
    print(f"🌐 外网分享: {'启用' if args.share else '禁用'}")
    if args.edit_model:
        print(f"🎨 图像编辑模型: {args.edit_model}")
    if args.text2img_model:
        print(f"🖼️  文本生成图像模型: {args.text2img_model}")
    print("=" * 60)
    
    app = build_ui(
        default_edit_model=args.edit_model,
        default_text2img_model=args.text2img_model
    )
    
    app.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share
    )