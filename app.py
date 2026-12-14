import os
import re
import json
import time
import shutil
import subprocess
from datetime import datetime
from PIL import Image
import torch
import gradio as gr
from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

# ==========================================
# 1. 基礎路徑與 5 格滾動存檔槽設定
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SLOTS_ROOT = os.path.join(BASE_DIR, "output_slots")
STATE_FILE = os.path.join(SLOTS_ROOT, "slots_state.json")
os.makedirs(SLOTS_ROOT, exist_ok=True)

NUM_SLOTS = 5
for i in range(1, NUM_SLOTS + 1):
    os.makedirs(os.path.join(SLOTS_ROOT, f"Slot_{i}"), exist_ok=True)


def load_slots_state():
    default_state = {
        "next_write_slot": 1,
        "active_slot": 1,
        "slots": {
            str(i): {
                "updated_at": "尚無紀錄",
                "summary": "空白存檔槽",
                "locked": False
            } for i in range(1, NUM_SLOTS + 1)
        }
    }
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            for i in range(1, NUM_SLOTS + 1):
                if str(i) not in data.get("slots", {}):
                    data.setdefault("slots", {})[str(i)] = default_state["slots"][str(i)]
            return data
        except Exception:
            pass
    save_slots_state(default_state)
    return default_state


def save_slots_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def get_slot_dir(slot_id):
    d = os.path.join(SLOTS_ROOT, f"Slot_{slot_id}")
    os.makedirs(d, exist_ok=True)
    return d


def get_slot_choices():
    state = load_slots_state()
    choices = []
    for i in range(1, NUM_SLOTS + 1):
        info = state["slots"][str(i)]
        lock_tag = "🔒[已鎖定] " if info.get("locked") else ""
        label = f"存檔 {i} | {lock_tag}{info.get('updated_at', '尚無紀錄')} - {info.get('summary', '空白存檔槽')}"
        choices.append((label, i))
    return choices


def load_slot_scenes(slot_id):
    slot_dir = get_slot_dir(slot_id)
    meta_path = os.path.join(slot_dir, "scenes.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_slot_scenes(slot_id, scenes):
    slot_dir = get_slot_dir(slot_id)
    # 統一重新編號與重命名圖片檔案，確保 001, 002... 連續無斷層
    temp_records = []
    for idx, sc in enumerate(scenes):
        old_path = os.path.join(slot_dir, sc["image"])
        tmp_name = f"tmp_reorder_{idx:03d}.png"
        tmp_path = os.path.join(slot_dir, tmp_name)
        if os.path.exists(old_path):
            shutil.move(old_path, tmp_path)
        temp_records.append((tmp_name, sc))

    cleaned_scenes = []
    for idx, (tmp_name, sc) in enumerate(temp_records, start=1):
        new_name = f"scene_{idx:03d}.png"
        tmp_path = os.path.join(slot_dir, tmp_name)
        new_path = os.path.join(slot_dir, new_name)
        if os.path.exists(tmp_path):
            shutil.move(tmp_path, new_path)
        cleaned_scenes.append({
            "index": idx,
            "image": new_name,
            "prompt": sc.get("prompt", ""),
            "subtitle": sc.get("subtitle", ""),
            "duration": float(sc.get("duration", 5.0))
        })

    meta_path = os.path.join(slot_dir, "scenes.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_scenes, f, ensure_ascii=False, indent=2)
    return cleaned_scenes


def allocate_rolling_slot(first_line_summary):
    state = load_slots_state()
    start_slot = state.get("next_write_slot", 1)
    chosen_slot = None
    for offset in range(NUM_SLOTS):
        candidate = ((start_slot - 1 + offset) % NUM_SLOTS) + 1
        if not state["slots"][str(candidate)].get("locked", False):
            chosen_slot = candidate
            break
    if chosen_slot is None:
        # 若 5 格全部被鎖定，強制使用 next_write_slot 並解除鎖定提示
        chosen_slot = start_slot
        state["slots"][str(chosen_slot)]["locked"] = False

    slot_dir = get_slot_dir(chosen_slot)
    for fn in os.listdir(slot_dir):
        fp = os.path.join(slot_dir, fn)
        if os.path.isfile(fp):
            os.remove(fp)

    short_summary = (first_line_summary.strip()[:18] + "...") if len(first_line_summary.strip()) > 18 else first_line_summary.strip()
    if not short_summary:
        short_summary = "未命名劇本"

    state["slots"][str(chosen_slot)]["updated_at"] = datetime.now().strftime("%m/%d %H:%M")
    state["slots"][str(chosen_slot)]["summary"] = short_summary
    state["active_slot"] = chosen_slot
    state["next_write_slot"] = (chosen_slot % NUM_SLOTS) + 1
    save_slots_state(state)
    return chosen_slot


# ==========================================
# 2. 硬體裝置與模型管理器 (含 IP-Adapter 按需載入與記憶體保護)
# ==========================================
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = get_device()
DTYPE = torch.float16 if DEVICE in ["cuda", "mps"] else torch.float32

_pipe = None
_ip_adapter_loaded = False
_upsampler = None


def get_pipeline(use_ip_adapter=False):
    global _pipe, _ip_adapter_loaded
    if _pipe is None:
        model_id = "segmind/SSD-1B"
        _pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id,
            torch_dtype=DTYPE,
            use_safetensors=True,
            variant="fp16" if DTYPE == torch.float16 else None
        )
        _pipe.scheduler = EulerDiscreteScheduler.from_config(_pipe.scheduler.config)
        # 相容新版 diffusers 的 VAE slicing 寫法
        if hasattr(_pipe, "vae") and hasattr(_pipe.vae, "enable_slicing"):
            _pipe.vae.enable_slicing()
        elif hasattr(_pipe, "enable_vae_slicing"):
            _pipe.enable_vae_slicing()
        _pipe.to(DEVICE)

    if use_ip_adapter and not _ip_adapter_loaded:
        _pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.bin"
        )
        _ip_adapter_loaded = True
    elif not use_ip_adapter and _ip_adapter_loaded:
        _pipe.unload_ip_adapter()
        _ip_adapter_loaded = False
        if DEVICE == "mps":
            torch.mps.empty_cache()
        elif DEVICE == "cuda":
            torch.cuda.empty_cache()

    return _pipe


def release_ip_adapter_memory():
    global _pipe, _ip_adapter_loaded
    if _pipe is not None and _ip_adapter_loaded:
        _pipe.unload_ip_adapter()
        _ip_adapter_loaded = False
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()


def get_upsampler():
    global _upsampler
    if _upsampler is None:
        weights_dir = os.path.join(BASE_DIR, "weights")
        os.makedirs(weights_dir, exist_ok=True)
        model_path = os.path.join(weights_dir, "RealESRGAN_x2plus.pth")
        if not os.path.exists(model_path):
            url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
            torch.hub.download_url_to_file(url, model_path)
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
        _upsampler = RealESRGANer(
            scale=2,
            model_path=model_path,
            model=model,
            tile=256,
            tile_pad=10,
            pre_pad=0,
            half=(DEVICE == "cuda")
        )
    return _upsampler


def upscale_image(pil_img):
    import numpy as np
    import cv2
    upsampler = get_upsampler()
    img_np = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    output, _ = upsampler.enhance(img_np, outscale=2)
    return Image.fromarray(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))


# ==========================================
# 3. Ollama 繁體中文提示詞翻譯最佳化
# ==========================================
def translate_with_ollama(text, model_name="qwen2.5"):
    try:
        import urllib.request
        prompt_instruction = (
            "你是一位專業的 AI 繪圖提示詞專家。請將以下繁體中文（包含台灣、香港慣用語、古風武俠或現代場景）"
            "精準轉譯為高品質的英文 Stable Diffusion XL 繪圖標籤（Comma-separated English tags）。"
            "只輸出英文提示詞本身，不要輸出任何解釋、引號或中文：

"
            f"{text}"
        )
        payload = json.dumps({
            "model": model_name,
            "prompt": prompt_instruction,
            "stream": False
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            res_data = json.loads(resp.read().decode("utf-8"))
            translated = res_data.get("response", "").strip()
            return translated if translated else text
    except Exception:
        return text


# ==========================================
# 4. 劇本解析與生圖邏輯
# ==========================================
def parse_script_lines(script_text):
    """
    支援格式：
    1. [6秒] 倫敦雨夜，亞瑟站在路燈下抽菸 | 字幕台詞(選填)
    2. 6s | 倫敦雨夜的街頭
    3. 純文字一行一幕（預設 5 秒，該行文字同時作為字幕）
    """
    scenes = []
    for raw_line in script_text.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        duration = 5.0
        subtitle = ""
        desc = line

        # 擷取開頭時間標記，例如 [6秒] 或 [6s] 或 (5.5秒)
        m = re.match(r"^[\[\(（](\d+(?:\.\d+)?)\s*(?:秒|s|sec)?[\]\)）]\s*(.*)$", line, re.IGNORECASE)
        if m:
            duration = float(m.group(1))
            desc = m.group(2).strip()

        # 若用 | 分隔「畫面描述 | 字幕台詞」
        if "|" in desc:
            parts = desc.split("|", 1)
            desc = parts[0].strip()
            subtitle = parts[1].strip()
        else:
            subtitle = desc

        scenes.append({
            "raw_desc": desc,
            "subtitle": subtitle,
            "duration": duration
        })
    return scenes


def get_resolution_from_aspect(aspect_ratio):
    if aspect_ratio == "9:16 直屏 (Shorts / Reels)":
        return 768, 1344
    elif aspect_ratio == "1:1 正方形 (IG / 封面)":
        return 1024, 1024
    return 1344, 768  # 預設 16:9 橫屏


def generate_single_pil(
    prompt,
    negative_prompt,
    width,
    height,
    steps,
    seed,
    use_upscale,
    style_ref_img=None,
    ip_scale=0.6
):
    use_ip = style_ref_img is not None
    pipe = get_pipeline(use_ip_adapter=use_ip)

    generator = None
    if seed is not None and int(seed) >= 0:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

    kwargs = dict(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_inference_steps=int(steps),
        guidance_scale=7.5,
        generator=generator
    )

    if use_ip:
        pipe.set_ip_adapter_scale(float(ip_scale))
        ref_pil = style_ref_img.convert("RGB") if isinstance(style_ref_img, Image.Image) else Image.open(style_ref_img).convert("RGB")
        kwargs["ip_adapter_image"] = ref_pil

    result = pipe(**kwargs).images[0]

    if use_upscale:
        # 放大前卸載 IP-Adapter 保護 Mac 記憶體
        if use_ip:
            release_ip_adapter_memory()
        result = upscale_image(result)

    return result


def batch_generate_images(
    script_text,
    style_prefix,
    character_lock,
    negative_prompt,
    aspect_ratio,
    steps,
    seed,
    use_ollama,
    ollama_model,
    use_upscale,
    style_ref_img,
    ip_scale,
    progress=gr.Progress()
):
    parsed = parse_script_lines(script_text)
    if not parsed:
        return "⚠️ 請先輸入劇本內容！", gr.update(), [], gr.update()

    first_summary = parsed[0]["subtitle"] or parsed[0]["raw_desc"]
    slot_id = allocate_rolling_slot(first_summary)
    slot_dir = get_slot_dir(slot_id)
    width, height = get_resolution_from_aspect(aspect_ratio)

    scenes_data = []
    total = len(parsed)

    for idx, item in enumerate(parsed, start=1):
        progress((idx - 1) / total, desc=f"正在生成第 {idx}/{total} 幕...")
        scene_desc = item["raw_desc"]
        if use_ollama:
            scene_desc = translate_with_ollama(scene_desc, ollama_model)

        prompt_parts = [p.strip() for p in [style_prefix, character_lock, scene_desc] if p and p.strip()]
        full_prompt = ", ".join(prompt_parts)

        cur_seed = (int(seed) + idx - 1) if (seed is not None and int(seed) >= 0) else -1
        img = generate_single_pil(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            seed=cur_seed,
            use_upscale=use_upscale,
            style_ref_img=style_ref_img,
            ip_scale=ip_scale
        )

        img_name = f"scene_{idx:03d}.png"
        img.save(os.path.join(slot_dir, img_name))
        scenes_data.append({
            "index": idx,
            "image": img_name,
            "prompt": full_prompt,
            "subtitle": item["subtitle"],
            "duration": item["duration"]
        })

    release_ip_adapter_memory()
    save_slot_scenes(slot_id, scenes_data)

    gallery_items = build_gallery_items(slot_id)
    scene_choices = build_scene_dropdown_choices(slot_id)
    status_msg = f"✅ 批次生成完成！已自動存入【存檔 {slot_id}】，共 {total} 幕。"
    return status_msg, gr.update(choices=get_slot_choices(), value=slot_id), gallery_items, gr.update(choices=scene_choices, value=1 if scene_choices else None)


# ==========================================
# 5. 分鏡剪輯台輔助函式 (預覽牆、重繪、覆蓋、插入、刪除、調換順序)
# ==========================================
def build_gallery_items(slot_id):
    slot_dir = get_slot_dir(slot_id)
    scenes = load_slot_scenes(slot_id)
    items = []
    for sc in scenes:
        img_path = os.path.join(slot_dir, sc["image"])
        if os.path.exists(img_path):
            caption = f"第 {sc['index']} 幕 ({sc['duration']}秒) | {sc.get('subtitle', '')[:15]}"
            items.append((img_path, caption))
    return items


def build_scene_dropdown_choices(slot_id):
    scenes = load_slot_scenes(slot_id)
    return [(f"第 {sc['index']} 幕 ({sc['image']}) - {sc['duration']}秒", sc["index"]) for sc in scenes]


def on_slot_change(slot_id):
    state = load_slots_state()
    state["active_slot"] = int(slot_id)
    save_slots_state(state)
    is_locked = state["slots"][str(slot_id)].get("locked", False)
    gallery = build_gallery_items(slot_id)
    choices = build_scene_dropdown_choices(slot_id)
    first_val = 1 if choices else None
    p, s, d, img = load_single_scene_detail(slot_id, first_val)
    return is_locked, gallery, gr.update(choices=choices, value=first_val), p, s, d, img


def on_toggle_lock(slot_id, locked):
    state = load_slots_state()
    state["slots"][str(slot_id)]["locked"] = bool(locked)
    save_slots_state(state)
    return gr.update(choices=get_slot_choices(), value=slot_id)


def load_single_scene_detail(slot_id, scene_idx):
    if not scene_idx:
        return "", "", 5.0, None
    slot_dir = get_slot_dir(slot_id)
    scenes = load_slot_scenes(slot_id)
    for sc in scenes:
        if sc["index"] == int(scene_idx):
            img_path = os.path.join(slot_dir, sc["image"])
            return sc.get("prompt", ""), sc.get("subtitle", ""), sc.get("duration", 5.0), img_path if os.path.exists(img_path) else None
    return "", "", 5.0, None


def regenerate_single_scene(
    slot_id,
    scene_idx,
    prompt,
    subtitle,
    duration,
    negative_prompt,
    aspect_ratio,
    steps,
    seed,
    use_upscale,
    style_ref_img,
    ip_scale
):
    if not scene_idx:
        return "⚠️ 請先選擇幕數", [], gr.update(), None
    slot_dir = get_slot_dir(slot_id)
    scenes = load_slot_scenes(slot_id)
    idx = int(scene_idx) - 1
    if idx < 0 or idx >= len(scenes):
        return "⚠️ 幕數無效", [], gr.update(), None

    width, height = get_resolution_from_aspect(aspect_ratio)
    img = generate_single_pil(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        seed=seed,
        use_upscale=use_upscale,
        style_ref_img=style_ref_img,
        ip_scale=ip_scale
    )
    release_ip_adapter_memory()

    img_path = os.path.join(slot_dir, scenes[idx]["image"])
    img.save(img_path)
    scenes[idx]["prompt"] = prompt
    scenes[idx]["subtitle"] = subtitle
    scenes[idx]["duration"] = float(duration)
    save_slot_scenes(slot_id, scenes)

    return (
        f"✅ 第 {scene_idx} 幕已重新生成並儲存！",
        build_gallery_items(slot_id),
        gr.update(choices=build_scene_dropdown_choices(slot_id), value=int(scene_idx)),
        img_path
    )


def update_scene_meta_only(slot_id, scene_idx, prompt, subtitle, duration):
    if not scene_idx:
        return "⚠️ 請先選擇幕數", [], gr.update()
    scenes = load_slot_scenes(slot_id)
    idx = int(scene_idx) - 1
    if 0 <= idx < len(scenes):
        scenes[idx]["prompt"] = prompt
        scenes[idx]["subtitle"] = subtitle
        scenes[idx]["duration"] = float(duration)
        save_slot_scenes(slot_id, scenes)
    return (
        f"✅ 已儲存第 {scene_idx} 幕的文字與秒數設定！",
        build_gallery_items(slot_id),
        gr.update(choices=build_scene_dropdown_choices(slot_id), value=int(scene_idx))
    )


def replace_scene_with_upload(slot_id, scene_idx, uploaded_img, subtitle, duration):
    if not scene_idx or uploaded_img is None:
        return "⚠️ 請先選擇幕數並上傳圖片！", [], gr.update(), None
    slot_dir = get_slot_dir(slot_id)
    scenes = load_slot_scenes(slot_id)
    idx = int(scene_idx) - 1
    if idx < 0 or idx >= len(scenes):
        return "⚠️ 幕數無效", [], gr.update(), None

    pil_img = uploaded_img.convert("RGB") if isinstance(uploaded_img, Image.Image) else Image.open(uploaded_img).convert("RGB")
    img_path = os.path.join(slot_dir, scenes[idx]["image"])
    pil_img.save(img_path)

    scenes[idx]["subtitle"] = subtitle
    scenes[idx]["duration"] = float(duration)
    save_slot_scenes(slot_id, scenes)

    return (
        f"✅ 已用自訂圖片覆蓋第 {scene_idx} 幕！",
        build_gallery_items(slot_id),
        gr.update(choices=build_scene_dropdown_choices(slot_id), value=int(scene_idx)),
        img_path
    )


def insert_new_scene_after(slot_id, scene_idx, uploaded_img, new_prompt, new_subtitle, new_duration, negative_prompt, aspect_ratio, steps, seed, use_upscale):
    slot_dir = get_slot_dir(slot_id)
    scenes = load_slot_scenes(slot_id)
    insert_pos = int(scene_idx) if scene_idx else len(scenes)

    if uploaded_img is not None:
        pil_img = uploaded_img.convert("RGB") if isinstance(uploaded_img, Image.Image) else Image.open(uploaded_img).convert("RGB")
    elif new_prompt and new_prompt.strip():
        width, height = get_resolution_from_aspect(aspect_ratio)
        pil_img = generate_single_pil(
            prompt=new_prompt.strip(),
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            seed=seed,
            use_upscale=use_upscale
        )
    else:
        return "⚠️ 請上傳圖片，或輸入提示詞以生成新插入的一幕！", [], gr.update(), None

    temp_new_name = f"inserted_{int(time.time()*1000)}.png"
    pil_img.save(os.path.join(slot_dir, temp_new_name))

    new_scene_entry = {
        "index": insert_pos + 1,
        "image": temp_new_name,
        "prompt": new_prompt or "自訂上傳圖片",
        "subtitle": new_subtitle or "",
        "duration": float(new_duration or 5.0)
    }
    scenes.insert(insert_pos, new_scene_entry)
    scenes = save_slot_scenes(slot_id, scenes)
    new_idx = insert_pos + 1
    new_img_path = os.path.join(slot_dir, f"scene_{new_idx:03d}.png")

    return (
        f"✅ 已在第 {insert_pos} 幕之後成功插入新畫面（現在為第 {new_idx} 幕）！",
        build_gallery_items(slot_id),
        gr.update(choices=build_scene_dropdown_choices(slot_id), value=new_idx),
        new_img_path
    )


def delete_single_scene(slot_id, scene_idx):
    if not scene_idx:
        return "⚠️ 請先選擇要刪除的幕數！", [], gr.update(), "", "", 5.0, None
    slot_dir = get_slot_dir(slot_id)
    scenes = load_slot_scenes(slot_id)
    idx = int(scene_idx) - 1
    if idx < 0 or idx >= len(scenes):
        return "⚠️ 幕數無效", [], gr.update(), "", "", 5.0, None

    target_img = os.path.join(slot_dir, scenes[idx]["image"])
    if os.path.exists(target_img):
        os.remove(target_img)

    scenes.pop(idx)
    scenes = save_slot_scenes(slot_id, scenes)

    choices = build_scene_dropdown_choices(slot_id)
    next_val = min(int(scene_idx), len(scenes)) if scenes else None
    p, s, d, img = load_single_scene_detail(slot_id, next_val)

    return (
        f"🗑️ 已刪除第 {scene_idx} 幕，後續幕數已自動遞補對齊！",
        build_gallery_items(slot_id),
        gr.update(choices=choices, value=next_val),
        p, s, d, img
    )


def move_scene_order(slot_id, scene_idx, direction):
    if not scene_idx:
        return "⚠️ 請先選擇要調整順序的幕數！", [], gr.update()
    scenes = load_slot_scenes(slot_id)
    idx = int(scene_idx) - 1
    target_idx = idx - 1 if direction == "up" else idx + 1

    if target_idx < 0 or target_idx >= len(scenes):
        return "⚠️ 已經在最前面或最後面，無法再移動！", build_gallery_items(slot_id), gr.update()

    scenes[idx], scenes[target_idx] = scenes[target_idx], scenes[idx]
    save_slot_scenes(slot_id, scenes)
    new_scene_num = target_idx + 1

    return (
        f"✅ 已將原本第 {scene_idx} 幕移動至第 {new_scene_num} 幕！",
        build_gallery_items(slot_id),
        gr.update(choices=build_scene_dropdown_choices(slot_id), value=new_scene_num)
    )


# ==========================================
# 6. 影片合成 (支援 Ken Burns 動態運鏡 & 自動燒錄字幕)
# ==========================================
def format_srt_time(seconds):
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def build_srt_from_scenes(scenes, srt_path):
    cur_t = 0.0
    lines = []
    for i, sc in enumerate(scenes, start=1):
        dur = float(sc.get("duration", 5.0))
        sub = sc.get("subtitle", "").strip()
        if sub:
            lines.append(f"{i}")
            lines.append(f"{format_srt_time(cur_t)} --> {format_srt_time(cur_t + dur)}")
            lines.append(sub)
            lines.append("")
        cur_t += dur
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("
".join(lines))
    return len(lines) > 0


def render_final_video(
    slot_id,
    audio_file,
    enable_ken_burns,
    enable_subtitles,
    external_srt_file,
    subtitle_font_size,
    fps=30
):
    slot_dir = get_slot_dir(slot_id)
    scenes = load_slot_scenes(slot_id)
    if not scenes:
        return "⚠️ 目前選中的存檔槽沒有任何圖片，請先生成或上傳圖片！", None

    # 讀取第一張圖取得輸出解析度
    first_img_path = os.path.join(slot_dir, scenes[0]["image"])
    with Image.open(first_img_path) as im:
        out_w, out_h = im.size
        # 確保寬高為偶數以符合 H.264 編碼規範
        out_w = out_w - (out_w % 2)
        out_h = out_h - (out_h % 2)

    clip_paths = []
    for idx, sc in enumerate(scenes):
        img_path = os.path.join(slot_dir, sc["image"])
        if not os.path.exists(img_path):
            continue
        dur = float(sc.get("duration", 5.0))
        frames = max(1, int(round(dur * fps)))
        clip_path = os.path.join(slot_dir, f"_clip_{idx:03d}.mp4")

        if enable_ken_burns:
            # 交替使用緩慢推進 (Zoom In) 與緩慢拉遠 (Zoom Out)
            if idx % 2 == 0:
                z_expr = "min(zoom+0.0008,1.15)"
            else:
                z_expr = "if(lte(zoom,1.0),1.15,max(1.001,zoom-0.0008))"
            vf = (
                f"scale={out_w*2}:{out_h*2}:force_original_aspect_ratio=increase,"
                f"crop={out_w*2}:{out_h*2},"
                f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={out_w}x{out_h}:fps={fps},"
                f"format=yuv420p"
            )
        else:
            vf = (
                f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
                f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2,"
                f"format=yuv420p"
            )

        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-t", str(dur),
            "-i", img_path,
            "-vf", vf,
            "-r", str(fps),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            clip_path
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clip_paths.append(clip_path)

    if not clip_paths:
        return "⚠️ 找不到可用的圖片檔案。", None

    concat_list_path = os.path.join(slot_dir, "_concat.txt")
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for cp in clip_paths:
            f.write(f"file '{cp}'
")

    merged_silent_video = os.path.join(slot_dir, "_merged_silent.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", concat_list_path, "-c", "copy", merged_silent_video
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 處理字幕
    subtitled_video = merged_silent_video
    if enable_subtitles:
        srt_to_use = None
        if external_srt_file is not None:
            srt_to_use = external_srt_file
        else:
            auto_srt = os.path.join(slot_dir, "auto_subtitles.srt")
            if build_srt_from_scenes(scenes, auto_srt):
                srt_to_use = auto_srt

        if srt_to_use and os.path.exists(srt_to_use):
            subtitled_video = os.path.join(slot_dir, "_merged_subtitled.mp4")
            escaped_srt = srt_to_use.replace("\", "/").replace(":", "\:")
            style_str = f"FontSize={int(subtitle_font_size)},PrimaryColour=&H00FFFFFF,BackColour=&H80000000,BorderStyle=4,Outline=1,MarginV=28"
            subprocess.run([
                "ffmpeg", "-y",
                "-i", merged_silent_video,
                "-vf", f"subtitles='{escaped_srt}':force_style='{style_str}'",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                subtitled_video
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    final_output = os.path.join(slot_dir, f"audiobook_slot{slot_id}_{datetime.now().strftime('%H%M%S')}.mp4")

    if audio_file is not None and os.path.exists(audio_file):
        subprocess.run([
            "ffmpeg", "-y",
            "-i", subtitled_video,
            "-i", audio_file,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            final_output
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        shutil.copy(subtitled_video, final_output)

    # 清理暫存片段
    for cp in clip_paths:
        if os.path.exists(cp):
            os.remove(cp)
    for tmpf in [concat_list_path, merged_silent_video]:
        if os.path.exists(tmpf):
            os.remove(tmpf)

    return f"✅ 影片合成完成！（存檔 {slot_id}）", final_output


# ==========================================
# 7. Gradio 網頁介面建構
# ==========================================
def create_ui():
    init_state = load_slots_state()
    init_slot = init_state.get("active_slot", 1)

    with gr.Blocks(title="有聲書劇本 AI 自動生圖與製片 2.0", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎬 有聲書劇本 AI 自動生圖與製片 2.0")
        gr.Markdown("底層模型：`segmind/SSD-1B` + `IP-Adapter SDXL` + `Real-ESRGAN x2plus`")

        # 頂部全局 5 格滾動存檔列
        with gr.Row():
            slot_dropdown = gr.Dropdown(
                label="💾 5 格滾動式自動存檔槽（選擇要查看或編輯的存檔）",
                choices=get_slot_choices(),
                value=init_slot,
                scale=4
            )
            slot_lock_checkbox = gr.Checkbox(
                label="🔒 鎖定此存檔（防止批次生成時被自動滾動覆蓋）",
                value=init_state["slots"][str(init_slot)].get("locked", False),
                scale=2
            )

        with gr.Tabs():
            # ------------------------------------------
            # 分頁 1：劇本批次生成插圖
            # ------------------------------------------
            with gr.Tab("1️⃣ 劇本批次生成插圖"):
                with gr.Row():
                    with gr.Column(scale=3):
                        script_input = gr.Textbox(
                            label="劇本輸入（每行一幕，支援格式：[秒數] 畫面描述 | 字幕台詞）",
                            lines=10,
                            placeholder="[6秒] 倫敦雨夜，昏黃路燈下的濕漉石板路，亞瑟穿著深色風衣抽菸 | 倫敦的雨夜總是特別漫長。
[5秒] 亞瑟抬頭望向遠處陰暗的鐘樓 | 他知道今晚註定不會平靜。"
                        )
                        with gr.Row():
                            style_prefix_input = gr.Textbox(
                                label="🎨 全局畫風前綴鎖定",
                                value="masterpiece, storybook illustration, cinematic lighting, rich details",
                                placeholder="例如：watercolor storybook illustration, warm lighting"
                            )
                            char_lock_input = gr.Textbox(
                                label="👤 全局主角外觀描述鎖定",
                                placeholder="例如：Arthur, disheveled brown hair, sharp blue eyes, dark brown trench coat"
                            )
                        neg_prompt_input = gr.Textbox(
                            label="負面提示詞（避免出現的元素）",
                            value="blurry, low quality, deformed, ugly, text, watermark, signature, extra limbs"
                        )

                    with gr.Column(scale=2):
                        style_ref_image = gr.Image(
                            label="🖼️ 上傳風格參考圖片（IP-Adapter 風格遷移，選填）",
                            type="pil"
                        )
                        ip_adapter_scale = gr.Slider(
                            label="風格參考權重（越高越貼近參考圖畫風）",
                            minimum=0.0, maximum=1.0, value=0.6, step=0.05
                        )
                        aspect_ratio_radio = gr.Radio(
                            label="📐 畫面比例",
                            choices=["16:9 橫屏 (YouTube / 電腦)", "9:16 直屏 (Shorts / Reels)", "1:1 正方形 (IG / 封面)"],
                            value="16:9 橫屏 (YouTube / 電腦)"
                        )
                        with gr.Row():
                            steps_slider = gr.Slider(label="採樣步數 (Steps)", minimum=15, maximum=40, value=25, step=1)
                            seed_input = gr.Number(label="固定種子碼 (-1為隨機)", value=42, precision=0)
                        with gr.Row():
                            use_ollama_cb = gr.Checkbox(label="啟用本機 Ollama 繁中轉英文", value=False)
                            ollama_model_tb = gr.Textbox(label="Ollama 模型名稱", value="qwen2.5")
                        use_upscale_cb = gr.Checkbox(label="啟用 Real-ESRGAN 2倍無損畫質放大", value=True)

                batch_gen_btn = gr.Button("🚀 開始批次生成插圖（自動存入下一個可用存檔槽）", variant="primary")
                batch_status = gr.Textbox(label="執行狀態", interactive=False)

            # ------------------------------------------
            # 分頁 2：分鏡剪輯台（微調、重繪、覆蓋、插入、刪除、排序）
            # ------------------------------------------
            with gr.Tab("2️⃣ 分鏡剪輯台（微調 / 插入 / 刪除 / 排序）"):
                storyboard_gallery = gr.Gallery(
                    label="🎞️ 當前存檔分鏡總覽牆",
                    value=build_gallery_items(init_slot),
                    columns=5,
                    height="auto"
                )

                with gr.Row():
                    scene_selector = gr.Dropdown(
                        label="選擇要編輯的幕數",
                        choices=build_scene_dropdown_choices(init_slot),
                        value=1 if build_scene_dropdown_choices(init_slot) else None,
                        scale=3
                    )
                    move_up_btn = gr.Button("⬆️ 往前移一幕", scale=1)
                    move_down_btn = gr.Button("⬇️ 往後移一幕", scale=1)
                    delete_scene_btn = gr.Button("🗑️ 刪除此幕", variant="stop", scale=1)

                with gr.Row():
                    with gr.Column(scale=2):
                        current_scene_preview = gr.Image(label="當前幕數預覽", interactive=False)
                    with gr.Column(scale=3):
                        edit_prompt_tb = gr.Textbox(label="英文繪圖提示詞（可直接修改重繪）", lines=4)
                        edit_subtitle_tb = gr.Textbox(label="該幕字幕台詞", lines=2)
                        edit_duration_num = gr.Number(label="影片停留秒數（秒）", value=5.0)
                        with gr.Row():
                            save_meta_btn = gr.Button("💾 僅儲存文字與秒數修改")
                            regen_single_btn = gr.Button("🔄 重新生成此張插圖", variant="primary")

                gr.Markdown("### 📤 上傳自訂圖片（覆蓋當前幕數 或 插入全新一幕）")
                with gr.Row():
                    custom_upload_img = gr.Image(label="上傳本機圖片", type="pil", scale=2)
                    with gr.Column(scale=3):
                        custom_sub_tb = gr.Textbox(label="新圖片字幕台詞（選填）", lines=2)
                        custom_dur_num = gr.Number(label="新圖片停留秒數（秒）", value=5.0)
                        custom_gen_prompt_tb = gr.Textbox(label="若未上傳圖片，也可輸入提示詞直接「AI 生成並插入新幕」", lines=2)
                        with gr.Row():
                            replace_upload_btn = gr.Button("🔁 用上傳圖片覆蓋當前幕數")
                            insert_after_btn = gr.Button("➕ 在當前幕數之後插入新幕", variant="secondary")

                edit_status = gr.Textbox(label="剪輯台操作訊息", interactive=False)

            # ------------------------------------------
            # 分頁 3：一鍵合成有聲書影片
            # ------------------------------------------
            with gr.Tab("3️⃣ 一鍵製片（動態運鏡 & 自動字幕）"):
                with gr.Row():
                    with gr.Column(scale=2):
                        audio_input = gr.Audio(label="🎙️ 上傳配音音訊檔（MP3 / WAV，若未上傳則輸出無聲影片）", type="filepath")
                        enable_kb_cb = gr.Checkbox(label="🎥 啟用 Ken Burns 電影感動態微運鏡（緩慢推進/拉遠）", value=True)
                        enable_sub_cb = gr.Checkbox(label="📝 自動壓印同步字幕（優先使用外部 SRT，否則自動使用各幕台詞）", value=True)
                        external_srt_input = gr.File(label="📄 上傳外部 .srt 字幕檔（選填，留空則自動依劇本生成）", file_types=[".srt"])
                        sub_font_size = gr.Slider(label="字幕字體大小", minimum=16, maximum=48, value=24, step=2)
                        render_btn = gr.Button("🎬 開始合成最終有聲書影片", variant="primary")
                        render_status = gr.Textbox(label="製片進度與結果", interactive=False)
                    with gr.Column(scale=3):
                        final_video_output = gr.Video(label="成品影片預覽與下載")

        # ==========================================
        # 事件綁定區
        # ==========================================
        slot_dropdown.change(
            fn=on_slot_change,
            inputs=[slot_dropdown],
            outputs=[slot_lock_checkbox, storyboard_gallery, scene_selector, edit_prompt_tb, edit_subtitle_tb, edit_duration_num, current_scene_preview]
        )

        slot_lock_checkbox.change(
            fn=on_toggle_lock,
            inputs=[slot_dropdown, slot_lock_checkbox],
            outputs=[slot_dropdown]
        )

        batch_gen_btn.click(
            fn=batch_generate_images,
            inputs=[
                script_input, style_prefix_input, char_lock_input, neg_prompt_input,
                aspect_ratio_radio, steps_slider, seed_input,
                use_ollama_cb, ollama_model_tb, use_upscale_cb,
                style_ref_image, ip_adapter_scale
            ],
            outputs=[batch_status, slot_dropdown, storyboard_gallery, scene_selector]
        )

        scene_selector.change(
            fn=load_single_scene_detail,
            inputs=[slot_dropdown, scene_selector],
            outputs=[edit_prompt_tb, edit_subtitle_tb, edit_duration_num, current_scene_preview]
        )

        save_meta_btn.click(
            fn=update_scene_meta_only,
            inputs=[slot_dropdown, scene_selector, edit_prompt_tb, edit_subtitle_tb, edit_duration_num],
            outputs=[edit_status, storyboard_gallery, scene_selector]
        )

        regen_single_btn.click(
            fn=regenerate_single_scene,
            inputs=[
                slot_dropdown, scene_selector, edit_prompt_tb, edit_subtitle_tb, edit_duration_num,
                neg_prompt_input, aspect_ratio_radio, steps_slider, seed_input, use_upscale_cb,
                style_ref_image, ip_adapter_scale
            ],
            outputs=[edit_status, storyboard_gallery, scene_selector, current_scene_preview]
        )

        replace_upload_btn.click(
            fn=replace_scene_with_upload,
            inputs=[slot_dropdown, scene_selector, custom_upload_img, custom_sub_tb, custom_dur_num],
            outputs=[edit_status, storyboard_gallery, scene_selector, current_scene_preview]
        )

        insert_after_btn.click(
            fn=insert_new_scene_after,
            inputs=[
                slot_dropdown, scene_selector, custom_upload_img, custom_gen_prompt_tb, custom_sub_tb, custom_dur_num,
                neg_prompt_input, aspect_ratio_radio, steps_slider, seed_input, use_upscale_cb
            ],
            outputs=[edit_status, storyboard_gallery, scene_selector, current_scene_preview]
        )

        delete_scene_btn.click(
            fn=delete_single_scene,
            inputs=[slot_dropdown, scene_selector],
            outputs=[edit_status, storyboard_gallery, scene_selector, edit_prompt_tb, edit_subtitle_tb, edit_duration_num, current_scene_preview]
        )

        move_up_btn.click(
            fn=lambda s, i: move_scene_order(s, i, "up"),
            inputs=[slot_dropdown, scene_selector],
            outputs=[edit_status, storyboard_gallery, scene_selector]
        )

        move_down_btn.click(
            fn=lambda s, i: move_scene_order(s, i, "down"),
            inputs=[slot_dropdown, scene_selector],
            outputs=[edit_status, storyboard_gallery, scene_selector]
        )

        render_btn.click(
            fn=render_final_video,
            inputs=[slot_dropdown, audio_input, enable_kb_cb, enable_sub_cb, external_srt_input, sub_font_size],
            outputs=[render_status, final_video_output]
        )

    return demo


if __name__ == "__main__":
    app = create_ui()
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
