import os
import re
import json
import random
import requests
import torch
import gradio as gr
from datetime import datetime
from pathlib import Path
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from moviepy import ImageClip, AudioFileClip, concatenate_videoclips, vfx

# ================= 基礎設定區 =================
MODEL_ID = "segmind/SSD-1B"
MODEL_LICENSE = "Apache-2.0 (Commercial Use Allowed)"

OLLAMA_HOST = "localhost"
OLLAMA_PORT = 11434
OLLAMA_API_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/generate"
OLLAMA_MODEL = "qwen2.5"

DEFAULT_STYLE = "masterpiece, storybook illustration, cinematic lighting, rich details, "
DEFAULT_NEG = "lowres, bad anatomy, bad hands, text, error, missing fingers, blurry, watermark, signature, ugly"

# 針對 SSD-1B (SDXL 架構) 最佳化的常用影音平台解析度預設表 (皆為 64 的倍數，總像素約 1MP)
ASPECT_RATIOS = {
    "16:9 橫式寬螢幕 - YouTube / B站 (1344x768)": (1344, 768),
    "16:9 標準輕量版 - 速度快一半 (1024x576)": (1024, 576),
    "9:16 直式短影音 - Shorts / Reels / TikTok (768x1344)": (768, 1344),
    "1:1 正方形 - IG 貼文 / Podcast 封面 (1024x1024)": (1024, 1024),
    "4:3 傳統簡報 / 平板比例 (1152x896)": (1152, 896),
    "21:9 電影超寬銀幕 (1536x640)": (1536, 640),
}

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output_images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TIMELINE_FILE = OUTPUT_DIR / "latest_timeline.json"
FINAL_VIDEO_PATH = BASE_DIR / "final_audiobook.mp4"

CACHED_PIPE = None

DEFAULT_SCRIPT = """[Character: 亞瑟=35歲男性偵探，凌亂的深棕色短髮，銳利藍眼睛，下巴有淡淡胡渣，穿著深褐色長風衣與白色襯衫]
[Character: 神秘女子=年輕女性，黑色波浪長髮，戴著蕾絲黑色半透明面紗，穿著維多利亞時代黑色長裙]

深夜的倫敦街頭下著細雨，路燈在濕漉漉的鵝卵石路面上投下昏黃的光暈。亞瑟停下腳步，點燃了一根菸，眉頭緊鎖地看著前方的鐘樓。[Pic: 6]

「你遲到了十分鐘，亞瑟。」陰影中走出一位神秘女子，她手裡緊握著一個古老的黃銅懷錶，眼神充滿警惕。[Pic: 8.5 | 雙人特寫鏡頭，神秘女子手裡的發光黃銅懷錶放在畫面正中央，電影景深效果]

亞瑟沒有回答，只是從口袋裡掏出一封泛黃的信件遞了過去。這段對話結束後，兩人轉身走進了各自的夜色中。"""
# ==============================================

def get_pipeline():
    """單例模式載入模型，支援 Windows (CUDA)、macOS (MPS) 與純 CPU"""
    global CACHED_PIPE
    if CACHED_PIPE is not None:
        return CACHED_PIPE

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float32
    else:
        device, dtype = "cpu", torch.float32

    print(f"📦 正在初始化可商用模型 {MODEL_ID} (設備: {device})...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        use_safetensors=True,
        variant="fp16"
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True
    )

    if device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()
    CACHED_PIPE = pipe
    return pipe

def update_dimensions_from_ratio(ratio_choice: str):
    """根據下拉選單選擇的平台比例，自動填入對應的最佳寬度與高度"""
    w, h = ASPECT_RATIOS.get(ratio_choice, (1344, 768))
    return w, h

def parse_script_and_characters(content: str, default_duration: float = 5.0):
    characters = {}
    char_pattern = r"\[character\s*[:：]\s*(.*?)\s*=\s*(.*?)\]"
    for match in re.finditer(char_pattern, content, flags=re.IGNORECASE):
        name, desc = match.group(1).strip(), match.group(2).strip()
        if name and desc:
            characters[name] = desc

    clean_content = re.sub(char_pattern, "", content, flags=re.IGNORECASE).strip()
    pic_pattern = r"\[pic(?:\s*[:：]\s*(.*?))?\]"
    tokens = re.split(pic_pattern, clean_content, flags=re.IGNORECASE | re.DOTALL)

    scenes = []
    for i in range(0, len(tokens) - 1, 2):
        script_part = tokens[i].strip()
        tag_inner = (tokens[i + 1] or "").strip()
        duration = default_duration
        custom_note = ""

        if tag_inner:
            if "|" in tag_inner:
                left, right = [x.strip() for x in tag_inner.split("|", 1)]
                try:
                    duration = float(left)
                    custom_note = right
                except ValueError:
                    custom_note = tag_inner
            else:
                try:
                    duration = float(tag_inner)
                except ValueError:
                    custom_note = tag_inner

        matched_chars = {}
        combined_check = f"{script_part} {custom_note}"
        for char_name, char_desc in characters.items():
            if char_name in combined_check:
                matched_chars[char_name] = char_desc

        if script_part or custom_note:
            scenes.append({
                "script": script_part,
                "duration": duration,
                "custom_note": custom_note,
                "characters": matched_chars
            })

    return characters, scenes

def convert_to_sd_prompt(scene_data: dict, style_prefix: str, use_ollama: bool) -> str:
    script_text = scene_data["script"]
    custom_note = scene_data["custom_note"]
    matched_chars = scene_data["characters"]

    char_info_str = ""
    if matched_chars:
        char_lines = [f"- {name}: {desc}" for name, desc in matched_chars.items()]
        char_info_str = "Fixed Character Appearances (MUST include their visual traits):\n" + "\n".join(char_lines) + "\n"

    if not use_ollama:
        raw_parts = [custom_note, " ".join(matched_chars.values()), script_text]
        return style_prefix + ", ".join([p for p in raw_parts if p])

    director_str = f"Director's Visual Override (HIGHEST PRIORITY): {custom_note}\n" if custom_note else ""
    user_content = f"{char_info_str}{director_str}Story Context: {script_text}"

    system_instruction = (
        "You are an expert AI image prompt engineer. "
        "Create an English Stable Diffusion prompt for the scene. "
        "If Fixed Character Appearances are provided, strictly maintain their exact hair, clothing, and age traits. "
        "Prioritize Director's Visual Override if present. "
        "Focus ONLY on visual elements: appearance, action, expression, environment, lighting. "
        "Output ONLY comma-separated English keywords/phrases (STRICTLY under 45 words). "
        "Do NOT include explanations, dialogue, quotes, or markdown."
    )

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": f"{system_instruction}\n\n{user_content}",
        "stream": False
    }

    try:
        resp = requests.post(OLLAMA_API_URL, json=payload, timeout=30)
        resp.raise_for_status()
        english_prompt = resp.json().get("response", "").strip().replace("\n", ", ").replace('"', '')
        return style_prefix + english_prompt
    except Exception:
        fallback = f"{custom_note}, {script_text}" if custom_note else script_text
        return style_prefix + fallback

def batch_generate_images(script_text, style_prefix, neg_prompt, width, height, steps, cfg_scale, use_ollama, progress=gr.Progress()):
    """分頁 1：批次解析劇本並生成所有插圖"""
    characters, scenes = parse_script_and_characters(script_text)
    if not scenes:
        return [], "⚠️ 劇本中未偵測到任何 [Pic] 標記，請檢查語法！", gr.update(choices=[])

    progress(0.05, desc="正在載入 AI 模型（首次執行需下載約 5GB）...")
    pipe = get_pipeline()

    records = []
    gallery_items = []
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    w, h = int(width), int(height)

    for idx, scene_data in enumerate(scenes, start=1):
        progress(idx / len(scenes), desc=f"正在繪製第 {idx}/{len(scenes)} 幕 ({w}x{h})...")
        final_prompt = convert_to_sd_prompt(scene_data, style_prefix, use_ollama)
        seed = random.randint(1, 2147483647)
        generator = torch.Generator(device="cpu").manual_seed(seed)

        image = pipe(
            prompt=final_prompt,
            negative_prompt=neg_prompt,
            width=w,
            height=h,
            num_inference_steps=int(steps),
            guidance_scale=float(cfg_scale),
            generator=generator
        ).images[0]

        file_name = f"scene_{idx:03d}.png"
        output_path = OUTPUT_DIR / file_name
        image.save(output_path)

        record_entry = {
            "scene_index": idx,
            "file_name": file_name,
            "duration_seconds": scene_data["duration"],
            "timestamp": datetime.now().isoformat(),
            "model_id": MODEL_ID,
            "license": MODEL_LICENSE,
            "seed": seed,
            "steps": int(steps),
            "cfg_scale": float(cfg_scale),
            "resolution": f"{w}x{h}",
            "characters_present": list(scene_data["characters"].keys()),
            "director_note": scene_data["custom_note"],
            "prompt": final_prompt,
            "negative_prompt": neg_prompt,
            "original_script": scene_data["script"]
        }
        records.append(record_entry)
        gallery_items.append((str(output_path), f"第 {idx} 幕 ({scene_data['duration']}秒)"))

    metadata_file = OUTPUT_DIR / f"records_{run_timestamp}.json"
    for target_path in (metadata_file, TIMELINE_FILE):
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=4)

    choices = [f"第 {r['scene_index']} 幕 ({r['file_name']})" for r in records]
    status_msg = f"🎉 完成！共生成 {len(scenes)} 張圖片（解析度 {w}x{h}）。\n📜 商用授權紀錄已存檔至：{metadata_file.name}"
    return gallery_items, status_msg, gr.update(choices=choices, value=choices[0] if choices else None)

def load_scene_for_edit(choice_str):
    if not choice_str or not TIMELINE_FILE.exists():
        return "", 5.0, None
    idx = int(re.search(r"第 (\d+) 幕", choice_str).group(1))
    with open(TIMELINE_FILE, "r", encoding="utf-8") as f:
        records = json.load(f)
    for r in records:
        if r["scene_index"] == idx:
            img_path = OUTPUT_DIR / r["file_name"]
            return r["prompt"], r["duration_seconds"], str(img_path) if img_path.exists() else None
    return "", 5.0, None

def regenerate_single_scene(choice_str, edited_prompt, new_duration, neg_prompt, width, height, steps, cfg_scale):
    """分頁 2：針對不滿意的單張插圖進行微調重繪"""
    if not choice_str or not TIMELINE_FILE.exists():
        return None, "⚠️ 請先執行批次生圖！"

    idx = int(re.search(r"第 (\d+) 幕", choice_str).group(1))
    with open(TIMELINE_FILE, "r", encoding="utf-8") as f:
        records = json.load(f)

    pipe = get_pipeline()
    seed = random.randint(1, 2147483647)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    w, h = int(width), int(height)

    image = pipe(
        prompt=edited_prompt,
        negative_prompt=neg_prompt,
        width=w,
        height=h,
        num_inference_steps=int(steps),
        guidance_scale=float(cfg_scale),
        generator=generator
    ).images[0]

    file_name = f"scene_{idx:03d}.png"
    output_path = OUTPUT_DIR / file_name
    image.save(output_path)

    for r in records:
        if r["scene_index"] == idx:
            r["prompt"] = edited_prompt
            r["duration_seconds"] = float(new_duration)
            r["resolution"] = f"{w}x{h}"
            r["seed"] = seed
            r["timestamp"] = datetime.now().isoformat()

    with open(TIMELINE_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=4)

    return str(output_path), f"✅ 第 {idx} 幕重繪完成！(新 Seed: {seed}，停留秒數更新為 {new_duration} 秒)"

def build_audiobook_video(audio_file, transition_sec, fps):
    """分頁 3：將圖片與配音合成為 MP4 影片（自動繼承圖片解析度比例）"""
    if not TIMELINE_FILE.exists():
        return None, "❌ 找不到時間軸紀錄，請先在第一分頁生成圖片！"

    with open(TIMELINE_FILE, "r", encoding="utf-8") as f:
        timeline = json.load(f)

    if not timeline:
        return None, "❌ 時間軸資料為空。"

    audio_clip = None
    if audio_file is not None:
        audio_clip = AudioFileClip(audio_file)
        total_audio_duration = audio_clip.duration
        planned_duration = sum(item.get("duration_seconds", 5.0) for item in timeline)
        if total_audio_duration > planned_duration:
            timeline[-1]["duration_seconds"] += (total_audio_duration - planned_duration)

    clips = []
    trans = float(transition_sec)
    for idx, item in enumerate(timeline):
        img_path = OUTPUT_DIR / item["file_name"]
        dur = float(item.get("duration_seconds", 5.0))
        if not img_path.exists():
            return None, f"❌ 缺少圖片檔案：{item['file_name']}"

        clip = ImageClip(str(img_path)).with_duration(dur)
        if idx > 0 and trans > 0 and dur > trans * 2:
            clip = clip.with_effects([vfx.CrossFadeIn(trans)])
        clips.append(clip)

    padding = -trans if (len(clips) > 1 and trans > 0) else 0
    final_video = concatenate_videoclips(clips, method="compose", padding=padding)

    if audio_clip:
        final_video = final_video.with_duration(max(final_video.duration, audio_clip.duration))
        final_video = final_video.with_audio(audio_clip)

    final_video.write_videofile(
        str(FINAL_VIDEO_PATH),
        fps=int(fps),
        codec="libx264",
        audio_codec="aac",
        threads=4
    )

    if audio_clip:
        audio_clip.close()
    final_video.close()
    res_info = timeline[0].get("resolution", "自適應")
    return str(FINAL_VIDEO_PATH), f"🎉 影片合成大功告成！輸出比例解析度：{res_info} | 總長度：{final_video.duration:.1f} 秒"

# ================= 建立 Gradio 網頁介面 =================
with gr.Blocks(title="有聲書劇本 AI 自動生圖與製片工作室", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎬 有聲書劇本 AI 自動生圖與製片工作室（100% 可商用版）")
    gr.Markdown("底層模型：`segmind/SSD-1B` (Apache 2.0 授權) | 支援 `[Character: 名字=外貌]` 與 `[Pic: 秒數 | 導演補充描述]`")

    with gr.Tabs():
        # --- 分頁 1：劇本批次生圖 ---
        with gr.Tab("1️⃣ 劇本批次生成插圖"):
            with gr.Row():
                with gr.Column(scale=5):
                    script_input = gr.Textbox(label="有聲書劇本編輯區", value=DEFAULT_SCRIPT, lines=12)
                    
                    # 將常用平台比例直接放在主畫面，方便隨時切換
                    ratio_dropdown = gr.Dropdown(
                        label="📐 選擇目標平台與畫面比例（圖片與最終影片將同步採用此比例）",
                        choices=list(ASPECT_RATIOS.keys()),
                        value="16:9 橫式寬螢幕 - YouTube / B站 (1344x768)"
                    )

                    with gr.Accordion("⚙️ 進階畫風與微調設定", open=False):
                        style_input = gr.Textbox(label="全書統一畫風前綴", value=DEFAULT_STYLE)
                        neg_input = gr.Textbox(label="負面提示詞", value=DEFAULT_NEG)
                        with gr.Row():
                            width_input = gr.Number(label="自訂寬度 (建議為 64 倍數)", value=1344)
                            height_input = gr.Number(label="自訂高度 (建議為 64 倍數)", value=768)
                        with gr.Row():
                            steps_input = gr.Slider(label="採樣步數 (Steps)", minimum=10, maximum=40, value=25, step=1)
                            cfg_input = gr.Slider(label="提示詞引導強度 (CFG)", minimum=1.0, maximum=12.0, value=7.5, step=0.5)
                        ollama_checkbox = gr.Checkbox(label="啟用本機 Ollama (qwen2.5) 自動提煉英文繪圖詞", value=True)

                    gen_btn = gr.Button("🎨 開始批次生成插圖", variant="primary", size="lg")

                with gr.Column(scale=5):
                    gallery_output = gr.Gallery(label="生成結果預覽", columns=2, height=480)
                    gen_status = gr.Textbox(label="執行狀態與商用紀錄檔資訊", interactive=False)

        # --- 分頁 2：單張微調重繪 ---
        with gr.Tab("2️⃣ 單張插圖微調與重繪"):
            gr.Markdown("若某張圖片構圖不滿意，或想單獨調整該張圖在影片中的停留秒數，可在此單獨修改，無需重跑整本劇本。")
            with gr.Row():
                with gr.Column(scale=5):
                    scene_selector = gr.Dropdown(label="選擇要修改的幕數", choices=[])
                    edit_prompt_input = gr.Textbox(label="英文繪圖提示詞 (可直接微調細節)", lines=4)
                    edit_duration_input = gr.Number(label="影片停留秒數 (秒)", value=5.0)
                    regen_btn = gr.Button("🔄 重新生成此張插圖並更新秒數", variant="primary")
                    regen_status = gr.Textbox(label="重繪狀態", interactive=False)
                with gr.Column(scale=5):
                    single_img_output = gr.Image(label="單張預覽", height=400)

        # --- 分頁 3：一鍵合成 MP4 影片 ---
        with gr.Tab("3️⃣ 一鍵合成 MP4 有聲書影片"):
            gr.Markdown("💡 **提示**：輸出影片的長寬比例會自動與分頁 1 所生成的圖片比例完全一致（例如 16:9 橫式或 9:16 直式短影音）。")
            with gr.Row():
                with gr.Column(scale=4):
                    audio_input = gr.Audio(label="上傳配音檔 (支援 MP3 / WAV / M4A，不傳則輸出無聲影片)", type="filepath")
                    trans_input = gr.Slider(label="圖片切換淡入淡出轉場秒數", minimum=0.0, maximum=2.0, value=0.5, step=0.1)
                    fps_input = gr.Dropdown(label="影片幀率 (FPS)", choices=[24, 30, 60], value=24)
                    video_btn = gr.Button("🎬 一鍵合成高畫質 MP4 影片", variant="primary", size="lg")
                    video_status = gr.Textbox(label="合成狀態", interactive=False)
                with gr.Column(scale=6):
                    video_output = gr.Video(label="成品影片預覽與下載")

    # 綁定比例下拉選單連動寬高數值
    ratio_dropdown.change(
        fn=update_dimensions_from_ratio,
        inputs=[ratio_dropdown],
        outputs=[width_input, height_input]
    )

    gen_btn.click(
        fn=batch_generate_images,
        inputs=[script_input, style_input, neg_input, width_input, height_input, steps_input, cfg_input, ollama_checkbox],
        outputs=[gallery_output, gen_status, scene_selector]
    )

    scene_selector.change(
        fn=load_scene_for_edit,
        inputs=[scene_selector],
        outputs=[edit_prompt_input, edit_duration_input, single_img_output]
    )

    regen_btn.click(
        fn=regenerate_single_scene,
        inputs=[scene_selector, edit_prompt_input, edit_duration_input, neg_input, width_input, height_input, steps_input, cfg_input],
        outputs=[single_img_output, regen_status]
    )

    video_btn.click(
        fn=build_audiobook_video,
        inputs=[audio_input, trans_input, fps_input],
        outputs=[video_output, video_status]
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)
