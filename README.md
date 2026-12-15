# Audio Book Graphic Tool

本地優先的有聲書圖像／影片生成工具，支援 Mac 與 Windows。

## 功能

- 簡易模式與進階模式（`[Character:]` + `[Pic:]`）雙重劇本解析
- SDXL + IP-Adapter Face 角色一致性
- 可選寬高比預設 + 手動調整寬度／高度
- 低記憶體模式（適合 8GB 顯示卡）
- Ken Burns 效果 + 字幕燒錄
- **可選** AnimateDiff（本地，8–12GB 較友善，預設關閉）
- **可選** fal.ai API（雲端高品質影片，Seedance / Kling 等，預設關閉）
- 批次重新生成、SRT／PDF 匯出、進度與 ETA

## 安裝

```bash
pip install -r requirements.txt
```

首次執行會自動下載必要模型（約數 GB）。

## 執行

```bash
python app.py
```

瀏覽器開啟 `http://127.0.0.1:7860`。

## 硬體建議

- 最低：8GB 顯示卡 + 低記憶體模式
- 建議：12GB 以上顯示卡
- Mac（Apple Silicon）可使用 MPS，速度較慢

## 進階影片功能

- **AnimateDiff**：勾選後啟用本地動態生成（建議搭配 ComfyUI）
- **fal.ai**：填入 API Key 後可使用雲端模型（需付費）

## 授權

本工具使用的基礎模型請遵守各自授權（SDXL、IP-Adapter 等）。
