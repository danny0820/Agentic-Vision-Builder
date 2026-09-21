# Train／Inference／Application 小型實測

這份測試從公開產品照片開始，經過資料匯入、真實分類模型訓練、Inference 保存版本與保留圖片檢測，再呼叫現有 Gemini Agent 生成可編輯的 Python 節點，逐一保存並連成 Application 流程，最後載入 Real-time 影片回放。

測試程式使用與頁面相同的 API。裡面的節點與連線是整合驗證資料，不會出現在產品介面作為應用模板；使用者仍從空白畫布加入節點並拉線。

## 資料與限制

來源為 [Fruits-360 官方固定版本](https://github.com/fruits-360/fruits-360-100x100/tree/911836bb2351860687a0f6a45f0e7f39295fa4d0)，授權 CC BY-SA 4.0。準備腳本只下載 apple、banana、orange 三類的 84 張 100×100 照片，原始 JPEG 合計 373,394 bytes，並保存來源網址、Git blob SHA、SHA-256、解碼影像雜湊及授權。

原始切分為 train 48、validation 18、test 18。來源的 Training/Test 含同一旋轉序列的相關影格，不能視為獨立實體產品的泛化測試。這裡的用途是檢查整個建立與執行流程；不代表工廠辨識準確率。

為符合實際「偵測後逐件裁切再分類」的輸入幾何，腳本把同一切分的照片放入 640×640 白底畫面，以可信任的本機 YOLO26n 真實偵測框裁切。只保留類別、所在區域與 0.4 信心門檻相符的唯一偵測；缺少或有歧義時明示排除，沒有用標註框或原圖代替。此步使用已知類別篩選訓練資料，分類結果因此以「通過偵測的裁切」為條件。

此次保留 train 43、validation 14、test 16；11 張香蕉照片未達偵測條件。所有接受與排除原因都在 manifest。另把三張保留測試照片組成 36 影格、12 FPS 的橫向移動影片，預期各跨線一次。影片畫面明確標示 COMPOSED TEST SEQUENCE，並非產線實拍。

## 重現方式

在專案根目錄執行，需既有 Python 3.12 環境、本機可信任權重、可用的 Gemini 設定與自訂節點隔離器。測試會實際呼叫 Gemini 並消耗服務額度，生成結果可能不同。

```bash
source .venv312/bin/activate
python scripts/prepare_application_smoke_data.py --detector-model models/yolo26n.pt --device cpu
python scripts/smoke_application_flow.py --run-dir data/application-smoke-runs/my-run --phase all --epochs 8 --device cpu
```

有空閒 CUDA GPU 時可指定 `--device cuda`。`--phase models`、`--phase agent`、`--phase application` 可分段執行，使用同一 `--run-dir` 接續已完成階段；要取得獨立的另一次生成結果請使用新的 run 目錄。脚本會載入 `.env` 的 Agent／模型設定，隨即將 `INSPECTFLOW_DATA` 指到該 run 下的 `runtime`，不會透過正在服務的 API 操作正式專案。

檢查以下產物：

- `data/application-smoke-fixtures/manifest.json`：來源、切分、裁切、排除、合成步驟與預期軌跡。
- `data/application-smoke-runs/<run>/report.json`：訓練設定、保留測試輸出、Agent 測試與修正次數、即時計數對照。
- `agent-crossing.py`、`agent-count.py`、`agent-classification.py`：該次真正生成並通過測試的原始碼。
- `agent-*.json`：生成回覆與獨立驗證結果。
- `provider-metadata-*.json`：真實服務回傳的完成原因及 token 用量；不保存請求標頭或金鑰。
- `provider-reply-*.json`：provider 已移除金鑰與隱藏推理內容之後的程式回覆，供追查中間修正；不代表已通過節點驗證。
- `application-flow.json`：逐一保存、明確連線的流程版本；`application-preview.json` 是實際單張試跑。
- `realtime-session.json`、`realtime-sampled-frames.json`：最終 Session 與輪詢觀察到的部分影格。輪詢樣本不是全部影格；完整處理數以 Session 為準。

資料、權重、生成程式與執行紀錄均放在既有忽略的 `data/`，不加入版本控制。

## 生成程式的要求

Agent 收到固定版本的節點 ABI 說明、原圖像素座標、正規化線段轉換責任、JSON Schema 支援範圍、可用模型類別、上游依賴與狀態容量。產生內容須先通過 Python／介面預檢，再於真實隔離 worker 執行自己提供的 expected 測試與平台獨立案例；失敗最多回饋修正兩次。

實際 Gemini 測試發現原本 8,192 token 回覆額度會在產生跨線程式前耗盡，服務回傳 `MAX_TOKENS`。自訂節點生成因此單獨使用最高 32,768 token 的有限額度，一般聊天維持原額度。截斷時明確回報長度問題，不能保存不完整程式。這個限制包含模型的推理用量，參考 [Google Gemini thinking 說明](https://ai.google.dev/gemini-api/docs/thinking)。

`required_checks` 可由使用者選擇跨線、去重計數或分類分流。指定後不能靠宣稱 `purpose=generic` 省略驗證；未指定時保留自由邏輯。預檢是防止常見生成錯誤的診斷，真正的程式隔離仍由 bubblewrap／seccomp、逾時及資料大小限制負責。

實測結果記錄於[驗證紀錄](planning/2026-09-19-custom-logic-validation.md)。USB 相機仍需在展示工作站接上實體設備驗收。

## 聊天直接建立 Application

新增 `scripts/smoke_application_agent.py` 驗證目前聊天入口：實際呼叫已設定的 Agent，讓它依節點庫與模型目錄產生節點和連線，保存該草稿，再回放測試影片。腳本不預先提供完整流程。它複製先前訓練完成的測試 runtime 到新的目錄，保留原始實測紀錄與正式專案。

此測試會將水果測試需求、模型 ID／類別、節點說明和參數結構送至 Agent 服務並消耗 API 額度；請在同意使用服務後執行。模型權重與測試影片只在本機使用。

```bash
source .venv312/bin/activate
python scripts/smoke_application_agent.py \
  --model-run-dir data/application-smoke-runs/20260919-real \
  --run-dir data/application-smoke-runs/my-application-agent-run
```

`--run-dir` 必須是尚未存在的新目錄。查看 `agent-reply.json`、`application-flow.json`、`realtime-session.json` 及 `report.json`；`report.passed` 同時要求完整處理影片、總數正確及各類別計数正確。`tests/application-agent-browser.mjs` 另外驗證預覽、取代草稿確認、載入後保存、Real-time 選用，以及缺少模型／切換專案時的行為，其 API 回覆使用測試資料，不作為真實模型效果的證據。

2026-09-21 實測：Gemini 3.5 Flash 經由 `/api/agent/chat` 產生 9 節點、8 條連線，正確引用偵測／分類模型及三個可編輯節點；保存後完整處理 36 影格，`total=3`，apple／banana／orange 各 1 件。紀錄位於忽略的 `data/application-smoke-runs/20260921-application-agent/`。影片仍是公開照片組成的測試序列，尚未以實體 USB 相機驗收。
