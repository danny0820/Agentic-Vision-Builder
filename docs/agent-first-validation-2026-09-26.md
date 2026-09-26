# Agent 優先工作站修復與驗證報告

日期：2026-09-26。後端修復、Agent 引導操作、共用節點動畫與階段狀態已完成下列驗證。程式碼同步至原專案；未修改原本的使用者資料庫。

本次在獨立 worktree 修改程式，以新的 `INSPECTFLOW_DATA` 執行驗證。原始稽核的腳本、資料庫、模型與失敗證據均保留。沒有以模擬推論替代不可用模型，也沒有修改已知影片的預期答案。

## 1. 驗證結果摘要

| 驗證組別 | 結果 | 證據範圍 |
| --- | --- | --- |
| 歷史系統節點稽核 | 75 項一般檢查通過，2 項舊缺陷斷言因修復而失敗 | 實際影像處理、資料匯入與隔離 API |
| 歷史應用流程稽核 | 54 項一般檢查通過，3 項舊缺陷斷言因修復而失敗 | 原生流程、固定預測輸入、真實 Windows 隔離節點 |
| 歷史稽核合計 | **129 項一般檢查通過、5 項已修復的舊缺陷斷言、0 項新增回歸** | 共 134 項，原始斷言與原始分類未改寫 |
| Windows 檔案與隔離回歸 | **7/7 通過** | 冷啟動、快取完整性、存取限制、進度與結果檔案 |
| Windows 逾時補驗 | 通過 | 無窮迴圈逾時後，worker 關閉且拒絕再次使用 |
| 應用流程專項 | **16/16 通過** | 前處理、座標、版本規則、能力相依、容量與重試 |
| 資料輸入專項 | **6/6 通過** | 縮放後重複、分類分組、影片解碼與清理 |
| Agent 傳輸專項 | **5/5 通過** | 暫時錯誤重試上限、診斷、憑證不回顯 |
| Agent schema 專項 | **4/4 通過** | 預檢、修正回饋、三輪上限、真實隔離統計輸出 |
| 真實外部 Agent | 通過一次實際 Gemini 生成及獨立隔離驗證 | HTTP 200；獨立輸入得到 `visible_count = [0, 0, 2]` |
| 真實 CUDA 偵測訓練 | **30/30 epochs 完成並發布產物** | 通過原本第 18 epoch 的失敗點 |
| 新模型影片回放 | **90/90 影格；總數 3** | bag、trouser、tshirt 各 1；原本應用門檻不變 |
| 引導式分類圖片測試 | **24/24 完成、24 張分類正確** | 72 張 train、24 張 validation、24 張 test；小型公開資料功能回歸 |
| Agent → 保存應用 → 影片測試 | **180/180 影格、0 丟幀、無錯誤** | 真實 Agent 建議與已發布模型；選取新保存應用而非先前的 A 應用 |
| 最終動畫與 Agent 階段顯示 | **實際 UI 驗證通過；21 項狀態回歸通過** | 真實訓練／Agent 請求／保存／影片，另含取消、失敗及專案隔離狀態檢查 |
| 最終型別、lint 與兩種建置 | **全部 exit 0** | TypeScript、Oxlint、雲端 build、工作站 build |
| 獨立審查 | **無待修的重要問題** | 原圖輸出標示、唯讀動作、版本切換及狀態隔離等發現均修正 |

各組檢查有重疊，不能把數量相加解讀為互不重複的功能數或準確率。

## 2. 已實作的修復

### Windows 冷啟動與進度檔案

原本在複製標準函式庫、設定 ACL 後重新命名整個 runtime 目錄；Desktop 資料目錄連續三次失敗。補充探查發現，完整目錄在套用 ACL **之前**也會重新命名失敗，而小目錄在相同 ACL 前後均能重新命名。以 Win32 開啟子目錄且不分享刪除權限，可穩定重現父目錄的 `WinError 5`；關閉該 handle 後即可重新命名。實際外部持有者未逐一識別，因此「開發服務的 watcher 造成占用」仍是有證據支持的推論，不當成已證實的程序歸因。

修復改為建立帶 fingerprint 的唯一目錄，完成內容雜湊與唯讀 ACL 驗證後，只發布小型 `.ready` 標記，不再搬動已填入檔案的目錄。舊版快取可沿用；未完成目錄會略過；已發布但內容遭修改的快取會拒絕執行。LPAC、Job、私有檔案限制、ACL 與雜湊檢查均保留。Vite 開發 watcher 亦排除資料、模型與虛擬環境目錄。

進度檔改用唯一暫存檔、寫入後 `fsync`、Windows `ReplaceFileW`，搭配分享讀取／寫入／刪除權限的 reader；遇到 Windows 分享衝突最多嘗試 6 次，刻意等待總計不超過 0.31 秒。一般 reader 長時間持有進度檔時，訓練記錄一次警告並繼續；checkpoint 與 durable `result.json` 保存失敗仍須報錯。相關實作為 `backend/runtime_io.py`、`training_worker.py` 與 `lifecycle.py`。

七項檢查涵蓋：持有子目錄下冷啟動、暖啟動與私有檔案讀取／runtime 寫入拒絕、快取重用與竄改拒絕／未完成目錄排除、短暫 reader 後重試、shared reader 期間替換、進度檔持續占用但訓練完成、durable 結果保存失敗仍拋錯。另以無窮迴圈驗證 0.15 秒逾時，實際呼叫約 0.172 秒返回，後續呼叫明確拒絕已關閉的 worker。

### 應用流程、版本與計數

- 模型節點可綁定 `version_id`，凍結發布版本與 artifact 的快照；仍支援舊 `artifact_id`。不符、遺失或被更動的資源會明確拒絕。
- 應用推論使用保存的 `vision.prepare_image` 前處理與版本規則。偵測座標會回映原始影格後，再做應用 ROI、追蹤與物件裁切；參考座標不相容的定位組合會拒絕。
- 已發布的類別、信心門檻、IoU 與品質判定規則會套用；省略應用信心值時沿用版本門檻，明確指定的值可收緊門檻。
- Agent、手動儲存與執行共用原生參數及能力驗證；`confidance` 拼字錯誤、缺少 `crossed_events` 或重複 `line_id` 均拒絕。沒有能力 metadata 的舊定義仍可載入。
- 影格重試快取納入像素形狀及 dtype，避免相同 bytes、不同形狀被當成同一輸入。
- 計數 state／metrics 上限為 1 MiB，通訊上限為 4 MiB，既有 worker 256 MiB 隔離限制保留。4096 個不同身分可保留，重播不增加計數，第 4097 個身分明確觸發容量錯誤，不會偷偷淘汰去重紀錄。
- 新增可選的跨類別 NMS 與追蹤設定，預設關閉。這些設定可以減少類別波動導致的重複，但也可能合併重疊的不同產品，不能取代模型品質驗證。

真實隔離 runner 的容量回放保留 4096 個 32 字元 opaque ID 與 120 字元 line ID，state 為 868,408 bytes；重播仍為 4096，新身分得到 `max_keys` 錯誤。

### 資料輸入與 Agent

- 分類匯入支援平面類別資料夾及 `train/val/test/類別` 分組。明確分組會保留，`test` 不進入訓練；缺少驗證集時拒絕，不從 test 補抽。
- 訓練前檢查模型實際縮放後的像素，阻擋原圖不同但縮放後相同的 train／validation 洩漏，並指出來源檔名。
- 上傳影片與本機影片至少須能解碼第一張影格；無效上傳會移除檔案且不留下資料庫紀錄。
- Agent 顯示服務商、上游 HTTP 狀態及已知 API 狀態；不直接回顯服務商原始訊息，以免洩露憑證或送出的資料。暫時性 5xx 只重試一次；參數、憑證、配額錯誤不重複送出。
- 自訂節點生成前明確區分 `outputs` 與 `metrics`。矛盾的 `output_schema` 與測試預期先產生診斷，再交給最多三輪的生成／修正流程，不把使用者要求的統計值刪掉來讓測試通過。

詳見 [資料匯入與 Agent 錯誤處理](data-inputs-and-agent-errors.md)。

## 3. 歷史稽核的五項「失敗」如何解讀

複製原始腳本後，只修改「runtime 已修改」與「本次正常冷建快取」的 metadata，保留所有舊斷言。原始型態的結果檔仍記錄 `fail`，另存分類報告說明，沒有直接把紅字改成綠字。

| 舊缺陷斷言 | 本次實際行為 | 分類 |
| --- | --- | --- |
| PatchCore UI 允許超過後端的尺寸 | API 仍拒絕 768；UI 已改為依方法使用 PatchCore 上限 512，舊 `max="1024"` 文字斷言失效 | 缺陷已修復；UI 最終操作驗證另列 |
| 縮放後相同的訓練／驗證樣本會被接受 | 在產生訓練資料前，以明確洩漏錯誤拒絕 | 缺陷已修復 |
| 儲存／執行未檢查上游能力 | 儲存缺少 `crossed_events` 的計數流程時拒絕 | 缺陷已修復 |
| 4096 設定先被 64 KiB state 擋住 | 歷史腳本實際跑完 3200 個事件且未出錯；另有專項驗證 4096／4097 邊界 | 缺陷已修復 |
| 未知原生參數默默接受 | 明確拒絕 `confidance` | 缺陷已修復 |

系統腳本因保留兩個舊斷言而回傳 exit 1；應用腳本原本即使記錄失敗也回傳 exit 0。因此結論取自逐項結果與 traceback，不只看程序退出碼。fresh LPAC 冷啟動在歷史應用重跑中花費 4.469 秒，沒有複製已完成快取。

## 4. 真實訓練及影片結果

使用原有可信任 `yolo26m.pt` 與 Fashion3 composite 原生 JSON manifest，在全新資料庫經正常 API、資料準備、worker subprocess、每 0.25 秒進度讀取及 artifact 發布流程完成訓練。

| 項目 | 本次設定／結果 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU |
| 資料 | train 24 張、validation 8 張，每張含三類物件；未用 test 調參 |
| 設定 | size 320、batch 4、epochs 30、patience 0、learning rate 0.001、seed 26、CUDA |
| 完成狀態 | 30/30 epochs；API 完成並發布不可變產物，總時間 60.391 秒 |
| checkpoint 選擇 | 以 validation mAP50-95 選第 29 epoch；完全同分取最早 epoch |
| validation | mAP50 = 0.9388；mAP50-95 = 0.84476；precision = 0.87117；recall = 0.90365 |
| checkpoint SHA-256 | `89634b585fbdb6a56702df59743305f0d21a1cbe3aa8d7dd133034ecb293718a` |

以下均使用已觀察過、包含三個已知產品的 90 影格診斷影片，保留原始失敗結果作比較。

| 模型／設定 | 完成影格 | 最終計數 | 說明 |
| --- | ---: | ---: | --- |
| 原 8-epoch 模型，既有預設 | 90/90 | 7 | 重現原本重複計數 |
| 原模型，開啟可選跨類別設定 | 90/90 | 4 | 有改善，仍多算 |
| 新 30-epoch 模型，既有預設不變 | 90/90 | **3** | bag、trouser、tshirt 各 1 |

最後一列 confidence 0.25、IoU 0.7，兩個跨類別選項均關閉；產生 6 個 track ID，跨線事件位於第 32、47、62 影格，含 warmup 約 11.937 秒。沒有依影片調整門檻，也沒有硬編碼答案。

這是既有診斷來源的功能回歸，不是新的盲測。數字不能外推成工業瑕疵準確率、不同產線的穩定性或任意影片的計數保證。

## 5. Agent 實際服務與測試替身的區別

`verify_agent_transport.py` 以受控 HTTP 回應驗證五種錯誤路徑；`verify_custom_node_schema.py` 以固定 Agent 草稿驗證修正邏輯，再用真實隔離環境執行生成程式。兩者本身不能證明線上模型服務可用。

另有一次實際 Gemini `gemini-3.5-flash` 請求：服務 HTTP 200、生成 API 200、runner ready，第一份草稿即通過，沒有修正輪次；再以三組獨立輸入驗證可見物件數得到 `[0, 0, 2]`，總耗時約 28 秒、外部請求 1 次。證據只記錄設定狀態與結果，不包含 API 金鑰。此結果是當時的一次實際服務成功，仍受後續網路、權限與供應商配額影響。

另以瀏覽器完成全流程：建立分類專案、上傳分組資料、真實訓練 15 epochs、保存「三類分類－引導流程驗證」、上傳並檢測 24 張獨立圖片。流程五個節點均完成，24 張分類與資料夾真值相符。接著請 Agent 建立應用，直接保存並切換到新應用，再上傳 12 秒分類影片；180 影格完整處理，總時間 21.45 秒（包含模型啟動），最後畫面明確標示為保留影格。

此實測發現 Agent 回覆仍使用旧畫布操作說法，且對單純分類多加前處理與品質門檻；更新提示後，再次實際請求得到 HTTP 200、約 9.74 秒回覆。新建議為 `input → classifier → result`，沿用具名發布版本，沒有多餘門檻、待辦或 raw ID 使用者說明，正確引導「保存應用並測試影片」。

最終介面再實際訓練 15 epochs，確認僅一個當前節點有 `node-execution-orbit`，一條接入連線有原本的光點動畫，監控視圖沒有可執行訓練的節點按鈕。完成後，執行動畫節點與光點均為 0；Agent 從模型訓練進度切換為訓練完成。接著由 UI 再次請求三節點應用，觀察到「分析需求與規劃回覆 → 建議已備妥，等待確認 → 保存應用版本 → 應用版本已保存」。

同一三節點應用完成 180/180 影格，0 丟幀；首次含啟動約 7.28 秒。另重播確認影片在背景執行時，返回 Agent 仍顯示「逐幀執行檢測」，完成後更新為 180 張影格及完成狀態。此暖啟動重播約 5.39 秒；與先前五節點流程的時間不作受控效能比較。瀏覽器最終錯誤日誌為空。

## 6. 資料與證據位置

以下縮寫僅為避免重複長路徑：

- `W`：`C:\Users\user\.codex\worktrees\agent-guided-inspection\Agentic-Vision-Builder`
- `O`：`C:\Users\user\Desktop\Agentic-Vision-Builder`

| 證據 | 位置 |
| --- | --- |
| 原始稽核與失敗紀錄，唯讀保留 | `O\data\validation-2026-09-26` |
| 歷史重跑總報告、分類與來源 hash | `W\data\fixes-2026-09-26\historical-reaudit-{report.md,classification.json,provenance.json}` |
| 歷史系統／應用原始結果 | `W\data\fixes-2026-09-26\system\results.json`；`application\coverage.json` |
| Windows 七項結果 | `O\data\fixes-windows\verify-2ltrnqz0\evidence.json` |
| Windows 根因與補驗 | `W\data\fixes-windows\fix-summary.md`、`timeout-result.json`；`O\data\fixes-windows\cold-characterization.json`、`acl-characterization.json` |
| 應用專項與冷 API | `W\data\validation-fixes-2026-09-26\application\regressions-after.txt`、`cold-api.json`、`report.md` |
| 真實容量／舊模型回放 | `W\data\validation-fixes-2026-09-26\application\real-replay\summary.json` |
| 新 30-epoch 模型回放 | `W\data\validation-fixes-2026-09-26\application\detector30-replay\{summary,result,flow}.json` |
| 真實 30-epoch 訓練 | `O\data\fixes-windows\detector30-fixed-jjb1rogu\{configuration,progress-history,final-job,artifact,summary}.json`；其 `runtime-data` 保留 worker log、request、progress、result 與 checkpoint |
| 資料與 Agent 專項 | `W\data\fix-validation-2026-09-26\data-input-results.json`、`agent-transport-results.json`、`custom-schema-results.json` |
| 真實外部 Agent | `W\data\fix-validation-2026-09-26\real-agent-verified.json` |
| 瀏覽器端到端與圖片真值比對 | `W\data\fixes-2026-09-26\ui\classification-images-{job,summary}.json`、`classification-video-session.json`、`agent-generated-pipeline.json` |
| 精簡 Agent 應用的真實回覆 | `W\data\fixes-2026-09-26\ui\agent-final-guidance.json` |
| 最終動畫及影片狀態 | `W\data\fixes-2026-09-26\ui\animation-training-job.json`、`minimal-application-video-sessions.json`、`training-shared-animation.png`、`agent-requesting.png` |
| 本次服務與建置日誌 | `W\data\fixes-2026-09-26\logs`；`final-checks` 中保存最終 exit code、完成時間及完整日誌 |

原專案的 `O\data\fixes-2026-09-26` 亦保存 UI 證據、最終建置結果、歷史重跑分類與來源同步雜湊清單。測試用預覽使用獨立資料目錄；日常原服務若尚未重啟，請於下次啟動時載入新版後端。

`data/`、資料集與模型都保持忽略，不放進 Git。Git 保存本報告與可重用驗證腳本；重現真實模型案例仍需本機保留上述資料與可信任權重。

## 7. 重現命令

使用 Windows PowerShell，在 worktree 內啟用 Python 3.12 環境。以下範例使用本次現有虛擬環境，請依機器調整絕對路徑。

```powershell
$repo = 'C:\Users\user\.codex\worktrees\agent-guided-inspection\Agentic-Vision-Builder'
$original = 'C:\Users\user\Desktop\Agentic-Vision-Builder'
Set-Location -LiteralPath $repo
. "$original\.venv312\Scripts\Activate.ps1"

python scripts/verify_windows_runtime.py --data-root "$original\data\fixes-windows"
python scripts/verify_application_runtime.py
python scripts/verify_data_inputs.py
python scripts/verify_agent_transport.py
python scripts/verify_custom_node_schema.py
node --experimental-strip-types scripts/verify_agent_activity.mjs
npx tsc --noEmit
npm run lint
npm run build
npm run build:local
```

Windows 腳本建立新的唯一驗證目錄；資料與 schema 腳本自行使用暫存 persistence。`verify_application_runtime.py` 使用固定預測邊界驗證應用契約。執行資料輸入的負向測試時，FFmpeg 的 `moov atom not found` 是故意損壞影片的預期診斷。安裝環境的 Starlette/httpx 相容性棄用訊息亦已觀察到，相關 API 檢查仍完成。

重跑歷史稽核時先建立另一個資料目錄，避免覆寫本次證據：

```powershell
$audit = Join-Path $repo ('data\reaudit-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path "$audit\system", "$audit\application", "$audit\assets\public" | Out-Null
Copy-Item -LiteralPath 'data\fixes-2026-09-26\system\validate_system.py' -Destination "$audit\system"
Copy-Item -LiteralPath 'data\fixes-2026-09-26\application\run_application_checks.py' -Destination "$audit\application"
Copy-Item -LiteralPath "$original\data\validation-2026-09-26\assets\public\zidane.jpg" -Destination "$audit\assets\public"
python "$audit\system\validate_system.py"
$env:INSPECTFLOW_DATA = "$audit\application\runtime-data"
python "$audit\application\run_application_checks.py"
```

這兩份腳本仍含舊缺陷斷言，預期依第 3 節判讀，不能把所有原始 `fail` 都當成新增問題。

真實 CUDA 訓練的本機重現腳本如下。它建立新資料目錄，使用原 audit manifest 與原可信任模型；不要把它當成不需要 GPU／權重的快速檢查。

```powershell
python data/fixes-windows/run_detector30.py
```

影片重播可用追蹤中的腳本。此命令會測容量及兩組跨類別設定；本報告新模型「3 個」的結論對應 `legacy-defaults` 那次，且重跑輸出請用新目錄。

```powershell
$replayOutput = Join-Path $repo ('data\replay-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
python scripts/verify_application_replay.py `
  --flow data/validation-fixes-2026-09-26/application/detector30-replay/flow.json `
  --video "$original\data\validation-2026-09-26\assets\paired-videos\fashion3-detection-tracking-test.mp4" `
  --output $replayOutput
```

真實外部 Agent 的腳本保留在 `data/fix-validation-2026-09-26/check_real_agent_verified.py`，需已有可用服務設定；它會實際呼叫外部服務，與上述不連網的傳輸測試不同。

## 8. 驗證限制

- 介面驗收使用本機瀏覽器、鍵盤與實際資料上傳。取消、錯誤和跨專案狀態包含純函式回歸及程式審查；未列出的瀏覽器競態組合不宣稱逐一手動重現。
- 最終建置均成功；工具仍輸出實驗性 glob、較大 bundle、靜態路由分類等非阻擋提示。
- 七項 Windows 回歸中的小型訓練使用 callback／checkpoint fixture；另列的 30-epoch 工作才是真實 GPU 訓練。兩種證據不可混稱。
- 原始診斷影片與資料已被觀察；尚未建立新的盲測集、長時間產線負載、相機擷取或工業瑕疵準確率驗證。
- 影片匯入只檢查首張可解碼影格，不能保證後段內容無損。舊有誤分組的匯入資料不會自動重寫，需重新匯入。
- 持續占用進度檔時，UI 可能暫時停留在舊進度；訓練仍以 durable 結果與最終工作狀態為準。
- 只確認現有 Windows 主機與 Python 3.12 的實際行為；本次沒有執行 Linux 隔離 runner 的作業系統層回歸。
