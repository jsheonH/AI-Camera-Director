# Camera Director — C / Milestone 1

本機 Python + Streamlit 原型：A/B 選擇 → 偏好 profile → 上傳照片 → 候選生成 → baseline / personalized 比較。

**目前是 integration demo。合成題庫不是正式照片資料；mock ranker 不是 B 的正式模型；baseline 是待 A 確認／替換的暫用實作。不可用此版本聲稱已證明個人化效果。**

## 啟動

macOS 可雙擊 `run.command`，或：

```sh
cd '/Users/hsu/Desktop/CIS 5810 final project/ai_camera_director'
./run.command
```

瀏覽器開啟 http://127.0.0.1:8501 。按 Ctrl+C 停止服務。預設只接受本機連線。

若在另一台電腦：Python 3.11+，`python3 -m venv .venv`，再以 `.venv/bin/python -m pip install -r requirements.txt` 安裝。`requirements-lock.txt` 記錄這次驗證的套件版本。

## 兩分鐘 demo

1. `1 · Preferences`：輸入 local profile 名稱。構圖選至少 4 題，按 Fit；切換 Color，選至少 4 題，按 Fit。
2. `2 · Upload`：上傳 JPEG / PNG / WebP，或勾選 synthetic demo image。
3. 調整 subject box 的兩個範圍滑桿，包含完整主體。按 Generate。
4. `3 · Compare`：分別比較構圖及色彩的原圖 / baseline / mock personalized。
5. 下載圖片、result metadata 或 sidebar 的完整個人紀錄。重啟後會保留紀錄與最後一筆結果。
6. Blind evaluation 會隱藏兩種方法的標籤，選擇存入獨立表。若已看過 labeled comparison，不應把此次評估當成嚴格盲測。

4 筆只是 mock 的流程啟動門檻，沒有統計充分性的含義。未訓練、模型載入失敗或只有一個有效裁切時會明確顯示 baseline fallback，且禁止對 fallback 做個人化勝率評估。

## 實作範圍

- 12 組構圖與 12 組色彩合成練習題；每組同一來源；左右順序依 user + pair 穩定隨機化。
- SQLite 保存使用者的答案、model metadata、結果、評估；同一題重存不產生重複票。
- 3 個裁切尺度 × 5 個目標主體位置 + 原圖；維持原圖長寬比；移除不合法、重複及切到主體的候選。
- 11 種色彩候選，固定構圖；亮度、對比、飽和度與冷暖調整。
- 暫用構圖 baseline：在相同合法候選池選取主體中心最靠近三分交點的裁切。
- 暫用色彩 baseline：固定 RGB channel mean/std transfer；**不是 Lab/Reinhard 方法**。
- Mock ranker：簡單特徵的標準化 winner-minus-loser 平均方向，供驗證選擇→模型→評分→結果鏈路；沒有聲稱是 Bradley–Terry 訓練。特徵 schema 與 mean/scale 一起保存。
- 構圖與色彩分開跑，色彩處理原圖，方便控制變因。本版沒有串接兩者的 combined final image。
- EXIF 方向修正、透明背景合成白色、20 MB 上限、工作圖最長邊 1600 px、128 px 最小尺寸。
- 沒有帳號驗證、YOLO、自動主體框、即時相機、homography、optical-flow tracking 或正式效能評估。Local profile 是本機資料索引，不是安全帳號。

## 專案結構

```text
app.py                         應用入口與導航
ui/                            三個介面
services/preference_service.py 題目與盲測順序
services/recommendation_service.py 候選→評分→結果整合
candidates/                    裁切、色彩、上傳正規化
adapters/                      A/B 可替換介面
schemas.py                     共用 dataclass
storage.py                     SQLite 持久化
demo_data.py                   合成題庫（非研究資料）
import_pairs.py                A 的題庫匯入工具
tests/                         整合與 Streamlit 互動測試
INTEGRATION.md                 給 A/B 組員的契約
```

## 資料

預設 `data/` 內保存所有圖片與 `director.sqlite3`。由 `DIRECTOR_DATA_DIR` 指定其他資料夾。啟動預設在空題庫建立合成題；設定 `DIRECTOR_SEED_DEMO=0` 可關閉。資料及 `.venv` 不應提交到 Git。

沒有外部照片傳輸，無雲端 API。不要將 app 開放到公開網路當作正式多人服務。

## 測試

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

涵蓋裁切主體保留、色彩尺寸、EXIF、輸入錯誤、保存/重載、user/task 隔離、訓練與 heldout 區隔、評估不回流、候選分數與 fallback，以及 AppTest 完整 A/B→fit→generate→compare 互動。

Streamlit 官方介面參考：
- https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state
- https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader
- https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest
