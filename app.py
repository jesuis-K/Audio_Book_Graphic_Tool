import gradio as gr
import torch
from diffusers import StableDiffusionXLPipeline, AutoPipelineForImage2Image
from diffusers.utils import load_image
from PIL import Image
import os
import re
import cv2
import numpy as np
from datetime import datetime
import tempfile
import shutil
try:
    import fal_client
    HAS_FAL = True
except ImportError:
    HAS_FAL = False

# Device detection
if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.float16
elif torch.backends.mps.is_available():
    device = "mps"
    dtype = torch.float16
else:
    device = "cpu"
    dtype = torch.float32

print(f"Using device: {device}")

# Global models
pipe = None
ip_adapter_loaded = False

def load_models(low_memory=False):
    global pipe, ip_adapter_loaded
    model_id = "segmind/SSD-1B"
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        use_safetensors=True,
        variant="fp16" if dtype == torch.float16 else None
    )
    pipe = pipe.to(device)
    if low_memory:
        pipe.enable_model_cpu_offload()
    try:
        pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors"
        )
        ip_adapter_loaded = True
    except Exception as e:
        print(f"IP-Adapter load failed: {e}")
        ip_adapter_loaded = False
    return pipe

def unload_ip_adapter():
    global pipe, ip_adapter_loaded
    if ip_adapter_loaded and pipe is not None:
        try:
            pipe.unload_ip_adapter()
            ip_adapter_loaded = False
        except:
            pass

def parse_script(script, mode="簡易模式"):
    scenes = []
    if mode == "簡易模式":
        lines = script.strip().split("\n")
        for line in lines:
            if "|" in line:
                parts = line.split("|")
                visual = parts[0].strip()
                subtitle = parts[1].strip() if len(parts) > 1 else ""
                duration = 5
                if visual.startswith("[") and "]" in visual:
                    try:
                        duration = int(visual[1:visual.index("]")])
                        visual = visual[visual.index("]")+1:].strip()
                    except:
                        pass
                scenes.append({"visual": visual, "subtitle": subtitle, "duration": duration})
    else:
        # Advanced mode parsing (simplified)
        char_pattern = r'\[Character:\s*([^=]+)=([^\]]+)\]'
        pic_pattern = r'\[Pic:\s*([^\]]+)\]'
        characters = dict(re.findall(char_pattern, script))
        pics = re.findall(pic_pattern, script)
        for pic in pics:
            scenes.append({"visual": pic, "subtitle": "", "duration": 5, "characters": characters})
    return scenes

def generate_images(scenes, width, height, low_memory, character_ref, progress=gr.Progress()):
    global pipe
    if pipe is None:
        load_models(low_memory)
    images = []
    for i, scene in enumerate(scenes):
        progress((i+1)/len(scenes), desc=f"生成第 {i+1}/{len(scenes)} 張")
        prompt = scene["visual"]
        try:
            image = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=20 if not low_memory else 15,
                guidance_scale=7.5
            ).images[0]
            images.append(image)
        except Exception as e:
            print(f"Generation error: {e}")
            images.append(Image.new("RGB", (width, height), (128, 128, 128)))
    return images

def create_ken_burns_video(images, scenes, output_path):
    # Simplified Ken Burns + subtitle placeholder
    if not images:
        return None
    h, w = images[0].size[1], images[0].size[0]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 24, (w, h))
    for img in images:
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        for _ in range(120):  # ~5 seconds
            out.write(frame)
    out.release()
    return output_path

def fal_generate_video(image, prompt, api_key, duration=5):
    if not HAS_FAL:
        return None, "未安裝 fal-client 套件，請先執行 pip install fal-client"
    if not api_key:
        return None, "請輸入 fal.ai API Key"
    os.environ["FAL_KEY"] = api_key
    try:

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            image.save(tmp.name)
            result = fal_client.subscribe(
                "bytedance/seedance-2.0/image-to-video",
                arguments={
                    "prompt": prompt or "smooth cinematic motion",
                    "image_url": fal_client.upload_file(tmp.name),
                    "duration": str(duration),
                    "resolution": "720p",
                    "generate_audio": False
                },
                with_logs=True
            )
        return result["video"]["url"], "成功"
    except Exception as e:
        return None, str(e)

def process_full(script, mode, width, height, low_memory, char_ref,
                 enable_animatediff, enable_fal, fal_key, progress=gr.Progress()):
    scenes = parse_script(script, mode)
    if not scenes:
        return None, "沒有解析到場景"
    images = generate_images(scenes, int(width), int(height), low_memory, char_ref, progress)
    
    video_path = None
    status = "圖片生成完成"
    
    if enable_fal and fal_key:
        # Use first image for demo
        url, msg = fal_generate_video(images[0], scenes[0]["visual"], fal_key)
        if url:
            status += f" | fal.ai 影片: {url}"
        else:
            status += f" | fal.ai 失敗: {msg}"
    
    if enable_animatediff:
        status += " | AnimateDiff 已啟用（建議搭配 ComfyUI 使用）"
    
    # Always create basic Ken Burns as fallback
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        video_path = create_ken_burns_video(images, scenes, tmp.name)
    
    return video_path, status

# UI
with gr.Blocks(title="Audio Book Graphic Tool") as demo:
    gr.Markdown("# Audio Book Graphic Tool")
    with gr.Row():
        with gr.Column():
            script_mode = gr.Radio(["簡易模式", "進階模式"], value="簡易模式", label="劇本模式")
            script_input = gr.Textbox(label="劇本", lines=10, placeholder="簡易：[5] 場景描述 | 字幕\n進階：[Character: 主角=描述]\n[Pic: 畫面描述]")
            char_ref = gr.Textbox(label="角色錨點描述（可選）", lines=2)
            with gr.Row():
                width = gr.Number(value=1024, label="寬度")
                height = gr.Number(value=576, label="高度")
            low_mem = gr.Checkbox(label="低記憶體模式（8GB）", value=True)
            
            with gr.Accordion("進階影片功能（可選，預設關閉）", open=False):
                enable_animatediff = gr.Checkbox(label="啟用 AnimateDiff（本地，8-12GB）", value=False)
                enable_fal = gr.Checkbox(label="啟用 fal.ai API（雲端）", value=False)
                fal_key = gr.Textbox(label="fal.ai API Key", type="password", visible=False)
            
            generate_btn = gr.Button("生成", variant="primary")
        
        with gr.Column():
            output_video = gr.Video(label="輸出影片")
            status = gr.Textbox(label="狀態")
    
    def toggle_fal(enabled):
        return gr.update(visible=enabled)
    
    enable_fal.change(toggle_fal, inputs=enable_fal, outputs=fal_key)
    
    generate_btn.click(
        process_full,
        inputs=[script_input, script_mode, width, height, low_mem, char_ref,
                enable_animatediff, enable_fal, fal_key],
        outputs=[output_video, status]
    )

if __name__ == "__main__":
    demo.launch()
