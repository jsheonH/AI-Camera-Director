# Integration contract — A / B / C

## 共同約定

- `Candidate`、`Pair`、`CandidateScore`、`ResultBundle` 見 `schemas.py`。
- 影像為方向校正後 RGB，uint8 [0,255]。EXIF 轉正先於座標標記。
- 主體框 `subject_bbox=[left,top,right,bottom]` 使用該 candidate 的像素座標，右下界 exclusive。
- `params.crop_xyxy` 則是相對正規化來源圖的像素座標（最長邊 1600），不是原始相機檔案尺寸。
- 每個 A/B pair 同一 `source_image_id`、同一 task。Composition 只改構圖；Color 同樣尺寸及相同構圖。
- 圖片路徑只供本機使用。匯入器會轉成絕對路徑；移動題庫後需重新匯入新的資料目錄。
- score 越大越好；不同 task / model 之間的 score 不作比較。
- 所有時間戳記以 UTC ISO 8601 儲存。

## A：匯入正式題庫

建立 JSON manifest，欄位範例：

```json
{
  "schema_version": 1,
  "candidates": [
    {"candidate_id": "photo01-warm", "source_image_id": "photo01", "task": "color", "image_path": "images/warm.png", "params": {"warmth": 0.08}, "subject_bbox": null},
    {"candidate_id": "photo01-cool", "source_image_id": "photo01", "task": "color", "image_path": "images/cool.png", "params": {"warmth": -0.08}, "subject_bbox": null}
  ],
  "pairs": [
    {"pair_id": "photo01-color-01", "task": "color", "candidate_a": "photo01-warm", "candidate_b": "photo01-cool", "split": "train"}
  ]
}
```

`image_path` 相對 manifest 所在資料夾。source ID 必須代表同一原始照片，不能把同一照片換 ID 偷渡到不同 split。匯入器可檢查 ID、框、圖片及 split 一致性，無法自動證明兩張照片內容相同；這部分由 A 保證。

```sh
.venv/bin/python import_pairs.py /path/to/manifest.json --data-dir data_real
DIRECTOR_DATA_DIR=data_real DIRECTOR_SEED_DEMO=0 ./run.command
```

必須使用空題庫資料夾，避免覆寫已被使用者標記的題目。`heldout` pairs 可匯入及儲存，但目前 UI 只提供 train collection 與新結果的 blind evaluation；heldout prediction accuracy 由 A/B 的離線評估程式計算，不是目前 UI 的功能。

## A：替換 baseline

提供可 import 的 module，export `BaselineAdapter` 類別：

```python
class BaselineAdapter:
    label = 'A verified baselines v1'
    def composition_baseline(self, candidates): ... # return Candidate
    def color_baseline(self, image, source_id, output_dir): ... # return Candidate
```

`composition_baseline` 在 C 的同一合法候選池內選擇，方便公平比較；色彩 baseline 輸出影像到 output_dir。可透過 `DIRECTOR_BASELINE_MODULE=team_a_adapter` 啟用，不必修改介面。

## B：替換 ranker

提供 `team_b_adapter.py`（或其他 importable module）：

```python
class RankingAdapter:
    kind = 'learned'
    label = 'User preference ranker v1'
    def __init__(self, storage): ...
    def train_model(self, user_id, task): ... # persist artifacts, return metadata dict
    def load_model(self, user_id, task): ...  # return metadata/model dict or None
    def score_candidates(self, model, candidates): ... # list[CandidateScore]
```

啟動：`DIRECTOR_RANKING_MODULE=team_b_adapter ./run.command`。

回傳的 model 至少包含 `kind`, `task`, `version`, `choice_count`；建議也包含 `feature_schema`, `trained_at`, `training_pair_ids` 與模型檔路徑。由 B 的 adapter 負責 feature extraction、標準化、訓練、save/load，確保同一特徵順序與尺度。不要對 mock metadata 直接當正式模型載入。

答案來源：`storage.choices(user_id,task,split='train')`，排除 winner=None（跳過）。每筆包含 `pair_id`, `winner`, `left_id`, `right_id`, `timestamp`, `task`, `split`。`storage.candidate(id)` 取得候選圖片、bbox 與參數。不要從 evaluations table 訓練。

`score_candidates` 必須對每個候選回傳恰好一筆 CandidateScore，使用 candidate ID 對齊，不能只假設列表位置相同。score 必須 finite。缺模型回傳 None；可處理失敗拋例外，由 C 顯示 baseline fallback。正式模型的最低樣本數由 B 決定。

## C 的評估輸出

`evaluations` 獨立記錄 user/result/task、左右方法映射、winner 或 tie、timestamp。`results` 可追溯 source image、模型版本、候選分數、baseline、是否 fallback、執行時間。

隨機左右排列不等於完整研究盲測：使用者若先看 labeled comparison、使用 train source、或是 mock engine，A 需要剔除或另行標示。正式研究資料另建 data directory，預先劃分照片與題目。

## 下一次三人整合順序

1. A 交一組合法 manifest + 圖片，先測匯入。
2. B 以同一 schema 回傳可儲存/重載、可排序候選的 adapter。
3. A 確認／替換 baseline；B 替換 mock feature schema。
4. C 跑完整 UI flow，保存真實模型版本、結果與選擇。
5. A 在 heldout 照片／選擇做正式評估，與合成測試紀錄分開。
