# 2026-09-22 系統完整流程驗證

本文件是當時版本的歷史驗證紀錄。後續專案清理已移除 `tests/`、獨立驗證腳本與
本機測試 log；下列重現命令需切換至當時的 Git 版本才能執行。

本輪以目前程式支援的三種方法（PatchCore、影像分類、物件偵測）及 Application 為範圍，分別驗證真實模型流程、API／節點規則與瀏覽器操作。測試使用獨立 runtime 或 pytest 暫存資料，不操作正式專案；前端建置在暫存程式副本執行，不覆寫正在服務的 `dist/`。

「通過」表示下列明列案例成功。有限資料與節點組合不等於所有可能組合、產線精度或 USB 相機效能皆已驗證。模型資料來源、實際數量與結果另見下方實測紀錄。

| 最終結論 | 本輪結果 |
|---|---|
| 三種模型的訓練／保存／Inference | 均完成真實 API 流程 |
| PatchCore | 兩種流程各 19／20 正確，各漏 1 個缺陷 |
| 新產品偵測器 | 18 張測試、54 個產品全命中，0 額外框／漏框 |
| 與偵測器配對的新分類器 | 54／54 測試裁切分類正確 |
| 新模型的自由組合應用 | 7 種情境通過，影片分類 108／108，分類後計數三類各 1 |
| 新模型的 Real-time 頁面 | 真實瀏覽器上傳及完成 36 幀，影像、分類及總數 3 一致 |
| 真實 Agent | 上游 HTTP 503，本輪生成未通過 |
| 回歸 | 754 passed、6 skipped；前端／瀏覽器／兩種建置通過 |
| 未解決／未實測 | 批次 trace 資料量、單 GPU 推論後再訓練限制、未接實體相機 |

## 功能覆蓋範圍

| 功能 | 本輪檢查內容 | 證據入口／界線 |
|---|---|---|
| 專案與三種模式 | 建立、更新衝突、切換 Train／Inference／Application、各方法資料隔離、刪除阻擋進行中工作 | `test_inspection.py`、`test_project_deletion.py`、`flow-mode-browser.mjs` |
| 分類資料匯入 | 類別資料夾、CSV＋原圖、JSON＋圖片、相對路徑、重複內容、壞圖、類別覆蓋、train／validation 切分 | `test_classification_datasets.py`、`test_training_json_upload.py`；分類資料瀏覽器測試實際連接獨立 FastAPI |
| 偵測資料匯入 | YOLO 圖片／標註配對、類別列表、空白負樣本、錯誤座標、問題項目清理、資料切分 | `test_yolo_dataset_upload.py`、`detection-dataset-review.mjs` |
| Label 工作區 | 偵測框、分類、正常／異常三種獨立標註；匯出 YOLO／CSV；分類 CSV 再匯入訓練 | `test_labeling.py`、`test_label_isolation.py`、`test_classification_datasets.py`；偵測框移動、八方向縮放及保存重載由瀏覽器操作 |
| 幾何及影像前處理 | 參考圖、模板平移定位、ROI 裁切、亮度／對比、降噪、灰階、CLAHE、縮放；順序、座標映射與預覽 | `test_image_processing.py`、`test_inspection.py`、`test_node_execution.py`；使用實際影像運算，部分下游模型以測試替身驗證串接 |
| 資料擴增 | 翻轉、90／180／270 度旋轉、亮度／對比、HSV、Mosaic、MixUp、CutMix；方法限制、機率、框同步及不擴增驗證集 | `test_augmentation.py`、`test_yolo_augmentation.py`；不宣稱每種擴增皆改善準確率 |
| 三種 Train 流程 | 資料輸入、前處理、PatchCore 特徵／coreset／memory bank 或分類／偵測訓練、進度及產物 | 真實資料實測見下方；`test_workflow_contracts.py`、`test_supervised_training.py`、`test_patchcore.py` 驗證契約與錯誤 |
| 校準、版本與 Inference | 校準規則、低信心、熱圖、框與原圖座標、版本保存／啟用／刪除、來源與權重完整性、獨立測試資料隔離 | `test_lifecycle.py`、`test_lifecycle_integrity.py`、`test_calibration_*.py`、`test_evaluation.py` |
| Application 組合 | 自由連線、模型綁定、追蹤、逐件裁切、分類、自訂節點及結果；非法順序／分支拒絕、保存版本固定 | `test_pipelines.py`、`test_application_agent.py`、`custom-flow.test.mjs` |
| 檢測 ROI | 真正裁去區域外像素再送模型；縮放後還原原圖座標、有效框邊界、ROI 與有限線段交集 | `test_pipeline_roi.py`；`application-roi-browser.mjs` 實際拖曳、保存與重載 |
| 產品碰線計數 | 偵測框碰到有限線段即加一；持續接觸／重新接觸不重複、斜線、端點、延長線、追蹤與 session 狀態 | `test_application_contact_count.py`；真實模型影片結果見下方 |
| 原有中心跨線計數 | 跨線方向、確認影格、去抖、逐產品去重、分類累計 | `test_application_nodes.py`、`test_custom_counting_flow.py`；保留原規則，沒有改成框接觸 |
| 產品分類應用 | 偵測→追蹤→逐件裁切→分類→分類分流；類別、路由、個別／預設信心門檻及待確認結果 | `test_pipelines.py`、`test_application_nodes.py`；真實模型影片結果見下方 |
| 自訂功能節點 | 建立與版本、參數表單、進階程式、測試、ABI、超時／錯誤不提交狀態、禁止主機檔案／網路／子程序 | `test_custom_nodes.py`、`test_custom_node_checks.py`；真實 bubblewrap／seccomp 隔離 worker |
| Agent 使用介面與約束 | 聊天、提案預覽、載入畫布、保存及 Real-time 選用；現有模型／節點限制；自訂功能不要求使用者輸入 JSON | `test_agent_*.py`、`test_workflow_agent.py`、`test_application_agent.py`、`application-agent-browser.mjs`；此組使用 provider 測試替身，真實服務結果另記 |
| Real-time 影片 | 上傳、讀取、保存流程執行、逐影格 checkpoint、畫面／ROI／線段、事件上限、停止與資源釋放 | `test_realtime.py`、`test_realtime_roi_overlay.py`；完整模型回放另記 |
| 工作與環境錯誤 | 取消、重新啟動清理、無權重、GPU 忙碌、裝置選擇、外部 Origin、代理錯誤提示 | `test_lifecycle_integrity.py`、`test_training_gpu.py`、`test_network_access.py`、`test_https_proxy.py`、`api-errors.mjs` |

## 自動化回歸紀錄

實際執行使用 Python 3.12 的 `.venv312` 與 Node.js 24.18.0；Python 數值函式庫執行緒限制為 1，避免與真實模型訓練競爭資源。

| 檢查 | 狀態／紀錄 |
|---|---|
| 後端 `python -m pytest -q` | **754 passed, 6 skipped**，162.52 秒；`/tmp/inspectflow-system-pytest-20260922-final2.log` |
| GPU 排程修正專項 | **29 passed**；`/tmp/inspectflow-system-gpu-green-20260922.log` |
| 真實 GPU UUID 查詢 | 通過；numeric mask `2` 連續選擇兩次皆為實體 GPU 2／`cuda:0`，API 程序前後均未初始化 CUDA；`/tmp/inspectflow-system-gpu-real-probe-20260922.json` |
| 前端 Node.js／SSR | **15 支腳本通過**；`/tmp/inspectflow-system-node-20260922.json` |
| 五組互動瀏覽器 | **全部通過**：Label、分類／偵測資料上傳、模式切換、Application Agent、ROI／碰線；`/tmp/inspectflow-system-browser-20260922-final.json` |
| ResizeObserver 瀏覽器 fixture | 通過；原生對照重現 1 次 loop error，修正後／正式掛載後皆 0 次；`/tmp/inspectflow-system-resize-browser-20260922.json` |
| TypeScript `npx tsc --noEmit` | 通過；`/tmp/inspectflow-system-tsc-20260922-final2.log` |
| Oxlint `npm run lint` | 通過；`/tmp/inspectflow-system-lint-20260922-final2.log` |
| Cloud 建置 `npm run build` | 通過；`/tmp/inspectflow-system-build-20260922-cloud.log` |
| Workstation 建置 `npm run build:local` | 通過；`/tmp/inspectflow-system-build-20260922-local.log` |

建置副本：`/tmp/inspectflow-system-build-20260922-k8eggmgy`。`/tmp` 僅為本機本輪執行紀錄，可能被環境清理；正式可重現的測試入口保留在 repository。

六個略過項目為五個預設關閉的真實模型選用測試（分類／偵測各一個訓練器及完整 API 測試、PatchCore 完整 API 測試），以及 Linux 不適用的 Windows DPAPI 測試。本輪另以公開照片執行真實訓練與完整 API 流程，結果單獨記錄。兩個警告是既有 Starlette／AnyIO 相容性棄用提示。

本輪修正測試維護問題：`inference-input.cjs` 的圖片選擇器斷言仍指向舊版 HTML 包裝，已對齊現有折疊元件，保留來源排除／選取張數／單張預覽驗證；`classification-dataset-browser.mjs` 改用目前 JSON 區段標題並依實際展開狀態操作，對應 fixture 也明確加入目前預設沒有的選用 ROI；`label-box-editor-browser.mjs` 關閉測試中不需要的檔案監看，避免主機 inotify 上限造成 `ENOSPC`。

## 實測資料與模型結果

此節由本輪公開資料訓練、推論及應用影片的 `report.json` 彙整；未使用單元測試中的模擬預測作為模型效果。

### PatchCore 異常檢測

使用 [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) bottle 原始公開照片的小型固定子集：獨立模板 1 張、正常訓練 16 張、校準 10 張（正常 4／缺陷 6）、保留測試 20 張（正常 8／缺陷 12）。來源照片依 CC BY-NC-SA 4.0 使用；原始相對路徑、SHA-256 及切分見 `data/system-validation-20260922/anomaly-cpu/dataset/manifest.json`。此次從本機既有公開資料副本選取，沒有重新下載整份資料集。

| 真實流程 | 完整 API 流程 | 保留測試 | Image AUROC |
|---|---|---|---|
| 基準 PatchCore | 通過 | 19／20，正常 8／8，缺陷 11／12 | 0.9896 |
| 定位→90% ROI→亮度／對比→降噪→灰階→CLAHE→PatchCore | 通過 | 19／20，正常 8／8，缺陷 11／12 | 1.0000 |

兩個流程均真實建立 409 個向量的 Memory Bank，完成校準、保存／啟用版本、保留測試與每張熱圖／疊圖下載，也驗證修改 Train 草稿不改變既有版本及資料洩漏拒絕。兩者都漏掉 `test/contamination/003.png`；沒有依保留測試結果修改門檻。API 圖片本身不含品質真值，因此準確率由腳本以公開資料標籤比對，不把 API 的未標註列當成錯誤或完美結果。

紀錄：`data/system-validation-20260922/anomaly-cpu/report.json`、同目錄 `SUMMARY.md`。重現入口：`scripts/validate_anomaly_e2e.py`。使用 CPU、size 128、seed 37、coreset 0.1；未評估像素遮罩定位準確率。

### 影像分類

使用 [Fruits-360 固定版本](https://github.com/fruits-360/fruits-360-100x100/tree/911836bb2351860687a0f6a45f0e7f39295fa4d0) 的 apple／banana／orange（CC BY-SA 4.0），由真實偵測器裁切形成訓練 43、驗證 14、保留測試 16 張。原先選取 84 張中有 11 張未滿足偵測條件，明確記錄並排除，不以原圖或標註框補成功。

本輪重新訓練 EfficientNet V2-S 8 epochs，以驗證集選出 epoch 2；完成資料匯入、真實訓練、模型產物、僅辨識版本保存及 Inference。保留測試 **16／16 分類正確**，最低信心 **0.811357**。此結果限於成功裁切的影像；相同實體水果的跨照片獨立性無法由來源證明。此分類流程沒有另外執行品質規則校準，真實校準由上方 PatchCore 流程驗證。

紀錄：`data/system-validation-20260922/supervised/report.json`。重現入口：`scripts/validate_supervised_e2e.py`。

### 偵測及兩個主要應用

偵測訓練使用 [Ultralytics COCO8](https://docs.ultralytics.com/datasets/detect/coco8/) 的 4 張訓練／4 張驗證照片，保留原始框座標並將類別收斂為 `object`。資料小，且與 COCO 預訓練存在來源重疊，只作訓練／推論鏈路驗證。保留下載包的 AGPL-3.0 說明；原始 COCO／Flickr 照片可能有各自授權條件。

| 新訓練偵測器 | 訓練→僅辨識版本→Inference | 驗證集選取結果 | 未參與本輪訓練的兩張照片 |
|---|---|---|---|
| 30 epochs | 完成 | epoch 23；mAP50 0.2066、mAP50–95 0.11872 | 兩張均完成推論，但 0.25 門檻下沒有偵測框 |
| 固定增加至 200 epochs | 完成 | epoch 1；mAP50 0.20538、mAP50–95 0.10377 | 兩張均完成推論，但 0.25 門檻下仍沒有偵測框；最高原始信心 0.017047 |

兩張檢測照片為 Ultralytics 公開的 `bus.jpg`／`zidane.jpg`，SHA-256 與來源位址保存於報告，與本次 train／validation 不重複；没有獨立人工框真值，故不計算這兩張的 mAP。本輪 **已證明偵測訓練及推論流程能執行，但這個四張訓練圖的單一類別模型效果不適合展示**。增加 epochs 未解決問題，不能將工作完成狀態寫成偵測效果通過。原先 30 epochs 的不理想結果也保留在 `detector_attempts`，沒有只留下最後一次。

Application 先使用可信任的既有 80 類 YOLO26n 與本輪新訓練的水果分類器，驗證應用計數與分類串接；它不作為上述新訓練單類別偵測器的效果證明。Application 重現入口為 `scripts/validate_application_e2e.py`。

### 重新訓練適合展示的產品偵測器

COCO8 的四張一般場景訓練圖不足以驗證水果應用，因此另外使用 Fruits-360 的原始切分，建立 48 張訓練、18 張驗證及 18 張保留測試組合圖，每張放入三種水果，變動位置、大小與排列。各 split 分別使用 48／18／18 張不跨組的來源照片；每張來源照片只在同一 split 重用三次，沒有從展示影片取訓練影格。

框標註由白底照片中 `min(RGB) < 240` 的最大連通區加 2 像素邊界決定，再映射至組合圖。這是可重現的自動衍生標註，沒有拿模型預測當真值；仍只代表白底受控資料，不等於人工產線標註。保存全部原圖及組合圖 SHA-256、来源、授權與標註方法。

本轮經正式資料匯入及 Train API，重新訓練單類別 `product` 的 YOLO26n：640 像素、batch 8、固定 100 epochs、seed 37、learning rate 0.001，以驗證集選出 epoch 25。訓練 176.139 秒，驗證 mAP50 **0.995**、mAP50–95 **0.97214**。另保存僅辨識版本，再由 Inference API 執行獨立測試：

| 保留測試 | 實測結果 |
|---|---|
| 固定 confidence 0.4、IoU 比對門檻 0.5 | 18／18 張皆恰好檢出 3 個產品 |
| 真正命中／額外框／漏框 | **54／0／0** |
| Precision／Recall | **1.0／1.0** |
| 最低匹配信心 | 0.756800 |
| 模型版本完整性 | 保存版本仍有效；通過品質條件後才供下游驗證選用 |

模型 artifact：`599daf7914a949788bcc6592485356a6`。完整證據：`data/system-validation-20260922/supervised/product-detector-report.json` 與 `product-detector-fixtures/manifest.json`。重現入口：`scripts/validate_product_detector.py`。測試後沒有改門檻或重新選最佳 epoch。

### 產品計數與分類：真實模型逐幀測試

影片由 Fruits-360 保留測試照片組成，沒有從影片抽圖加入訓練。三個水果沿固定軌跡移動；來源位置與類別另外保存為真值。這些是有明確預期結果的受控展示影片，108 個觀測值來自 3 個水果的連續 36 幀，不能當成 108 個獨立產品的泛化準確率。

| 自行組合的應用流程／情境 | 既有偵測器＋新分類器實測 |
|---|---|
| 偵測→追蹤→碰線計數 | 36 幀共 3 件；同一保存流程重新啟動後由 0 重新累計至 3 |
| ROI→偵測→追蹤→碰線計數 | ROI 原圖範圍 `[16,16,400,400]`，只計 apple、banana 共 2 件；輸出框均在 ROI 內 |
| 只涵蓋 apple 高度的短計數線 | 只計 1 件，線段延長線上的另外兩件不計 |
| 同一批產品停留後折返 | 80 幀仍共 3 件，不因再次碰線而增加 |
| 空白畫面 | 6 幀沒有偵測框、累計 0 |
| 偵測→追蹤→逐件裁切→分類→分流 | 108／108 觀測分類正確；漏件 0、額外件 0、待確認 0 |
| 分類→分流→碰線計數 | 總數 3，apple／banana／orange 各 1；108／108 分類正確 |

每幀以獨立幾何判斷核對偵測框是否接觸有限線段，並核對加一時機、事件、追蹤身分及分類累計。新增 8 項驗證器測試，確保「固定回傳 3」、延遲至中心跨線、漏事件、漏件／重複件／分類錯誤不能通過。

紀錄：`data/system-validation-20260922/applications-pretrained/report.json`，各案例目錄保存實際 `frames.json`、`pipeline.json`、`session.json`、解碼確認的 `preview.jpg`。所有流程均由一般節點 API 保存與執行；測試組合不是提供給使用者套用的應用模板。

真實瀏覽器另外載入保存流程，在 Real-time 上傳同一影片並開始執行，完成 36 幀、顯示三個產品及總數 3；沒有 API 回應替身。`browser-report.json`、`browser-application.png`、`browser-realtime.png` 保存於同一目錄。測試初版的 Playwright 請求攔截漏掉 multipart 檔案內容，造成 422；已改成 Vite 串流代理並重跑通過，未修改產品上傳邏輯。

### 串接新偵測器後的裁切差異

在 `data/system-validation-20260922/applications/report.json` 保留的第一次新模型串接中，計數、非零原點 ROI、有限計數線、折返去重、空白画面及重新啟動全通過，但分類只有 **96／108** 正確，23 個觀測落入待確認，碰線累計為 apple 1、orange 1、UNKNOWN 1。

原因是新產品偵測器的香蕉框與原先訓練分類器時使用的通用偵測框不同；雖然兩個模型各自的圖片測試都通過，裁切幾何改變仍使串接失準。因此不能只測分類器原本的 test crops 就認定整條應用通過。後續以新偵測器實際裁切同切分來源照片，重新建立配對分類資料；原失敗資料保留，不以降低信心門檻掩蓋。

配對資料由正式 Application 的偵測→裁切執行器產生，再按已知來源位置作 IoU 一對一標籤關聯；不依偵測類別過濾，不以標註框替補。共 143 train／53 validation／54 test，只有兩張同 split 完全重複的裁切被排除。重新以固定 8 epochs 訓練分類器，驗證集選第 2 epoch，訓練 15.352 秒。資料與模型證據保留於 `data/system-validation-20260922/supervised-cascade/`，腳本為 `scripts/validate_cascade_classifier.py`。

新分類器的 Inference API 保留測試 **54／54 正確**，最低信心 **0.999758**，低於固定 0.8 門檻為 0 張；核對測試 ID 完整、不重複及保存版本有效。分類 artifact 為 `c083641b26a8424b8501ad69ca7af225`，完整結果以 `cascade-classifier-report.json` 為準；原模型與結果保存在 `previous_classifier_artifact`／`previous_classifier_validation`。

接著使用本輪新訓練的偵測器與配對分類器，在新的 `data/system-validation-20260922/applications-cascade/` 重跑上述 7 種應用情境，**全部通過**，包括同一流程重新啟動歸零：

| 最終模型組合 | 實測 |
|---|---|
| 一般碰線／限制 ROI／短線 | 分別 3／2／1 件；未接分類時類別正確保持偵測器的 `product` |
| 停留再折返／空白影片 | 分別 3／0 件，無重複累計或空畫面偽檢 |
| 逐件分類 | 108／108 正確，漏件 0、額外件 0、待確認 0 |
| 分類後碰線計數 | 總數 3，apple／banana／orange 各 1；108／108 分類正確 |

最終結果不是只接回既有通用偵測器取得；兩個模型都由本輪 API 真實訓練產生。這是發現串接失準後的修正驗證，保留測試曾用來診斷問題，不能視為完全未參與開發判斷的盲測。

最後以真實瀏覽器載入此新模型流程，在 Real-time 實際上傳影片、開始執行、處理完 36 幀；確認最後 JPEG 已成功解碼且為 640×640、分類標籤正確、計數總數 3 且三類各 1、沒有 JavaScript 錯誤。證據為 `applications-cascade/browser-report.json`、`browser-application.png`、`browser-realtime.png`；測試服務正常關閉。這次通過的流程由測試腳本使用一般節點 API 組成，沒有宣稱是本輪真實 Agent 生成。

### 真實 Agent 服務

本輪實際呼叫已設定的 Gemini `gemini-3.5-flash`，要求依自然語言建立可編輯的碰線計數節點，再組合 ROI、偵測、追蹤、逐件分類與計數。第一次自訂節點 API 收到上游暫時性錯誤，重試一次仍失敗；觀察到的上游狀態為 **HTTP 503**，本機 API 正確回傳 502 錯誤提示，沒有產生可執行節點。

本輪 **真實 Agent 生成未通過**，不能由 provider 測試替身通過而宣稱生成效果正常。證據：`data/system-validation-20260922/applications/agent-first-attempt.log`、`agent-retry.log`、`provider-events.json` 及同目錄 `report.json`；HTTP 狀態觀察在第二次加入，因此 JSON 只記錄重試的 503，第一次保留本機 502 回應日誌。不保存請求標頭或金鑰。需待外部服務恢復後重跑 `--phase agent`，才能驗證這一輪的真實生成與組合結果。

## 本輪發現與修正

GPU 排程原本在 API 程序直接呼叫 PyTorch 裝置屬性，以取得 CUDA 可見順序。這個查詢本身會建立 CUDA context，造成下一次訓練被系統判定 GPU 已有計算程序。本輪改為具 10 秒逾時、輸出驗證與錯誤回報的短生命週期子程序，沿用 `CUDA_VISIBLE_DEVICES`／`CUDA_DEVICE_ORDER`，避免排程查詢污染 API 程序；仍嚴格拒絕其他計算程序或非 0% 使用率的 GPU。

這個修正不等於清除已經載入的 GPU 推論模型。只有一張可見 GPU 時，在同一程序完成 GPU 推論後，模型快取與 CUDA context 仍可能使下一次 GPU 訓練收到 422「沒有空閒 GPU」。本輪訓練驗證因此把階段放在不同程序，或使用 CPU；這是明列的執行限制，不能宣稱單 GPU 的訓練→推論→再次訓練已無縫通過。未以忽略其他 PID 的方式放寬排程安全判斷。

批次偵測另外發現效能限制：18 張產品圖片最終均完成，但工作內容重複保存各節點原始預測及 trace，14 張時工作 JSON 已約 20.8 MB（results 約 10.7 MB、node_outputs 約 10 MB），完整工作輪詢與序列化隨批次增加變慢。這不影響本次框數結果，但大量圖片的批次體驗仍需改善；尚未改動 trace/API 契約。

## 尚需實機驗證的範圍

- USB 相機尚未接上，不能由影片回放推論相機權限、斷線重連或展示機 FPS 已通過。
- 公開小型資料與合成移動影片用於流程及規則驗證；實際產線的遮擋、密集重疊、反光、速度、追蹤 ID 切換與重複計數仍需對應資料。
- 測試涵蓋目前支援方法與各節點的代表案例，沒有枚舉任意自訂 Python 程式或所有參數／節點排列。
- 訓練平台依賴的 Windows DPAPI 測試在 Linux 不適用；真實模型的選用測試需另外開啟環境旗標，不能把預設略過解讀為已訓練成功。

## 重現入口

先安裝 README 所列依賴，啟用 `.venv312`，備妥可信任本機權重。公開水果資料可由 `python scripts/prepare_application_smoke_data.py --detector-model models/yolo26n.pt --device cpu` 下載及準備；MVTec 路徑則指向合法取得的 bottle 原始資料目錄。每次完整重測使用新的 run 目錄，避免混用舊模型與結果。

`validate_supervised_e2e.py --phase all` 還需要先將以下官方檔案下載至新 run 的 `fixtures/`（以下命令使用 `data/system-validation-20260922/repeat-supervised/fixtures/`）。已下載的本輪三個檔案可從 `supervised/fixtures/` 複製；驗證腳本會再次核對固定 SHA-256，不會自行下載或接受更換後的檔案。

| 檔名／官方下載 | SHA-256 |
|---|---|
| [coco8.zip](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip) | `54c67fe9ef88313e021ec0e92b73c200167bb0a86633e8df8658d832cca828c9` |
| [bus.jpg](https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg) | `c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63` |
| [zidane.jpg](https://raw.githubusercontent.com/ultralytics/assets/main/im/zidane.jpg) | `16d73869e3267a7d4ed00de8e860833bd1657c1b252e94c0c348277adc7b6edb` |

```bash
source .venv312/bin/activate
python scripts/validate_anomaly_e2e.py --dataset /path/to/MVTec-AD/bottle --run-dir data/system-validation-20260922/repeat-anomaly
python scripts/validate_supervised_e2e.py --run-dir data/system-validation-20260922/repeat-supervised --phase all --device cpu
python scripts/validate_product_detector.py --run-dir data/system-validation-20260922/repeat-supervised --device cpu
python scripts/validate_cascade_classifier.py --source-run-dir data/system-validation-20260922/repeat-supervised --run-dir data/system-validation-20260922/repeat-cascade --device cpu
python scripts/validate_application_e2e.py --model-run-dir data/system-validation-20260922/repeat-cascade --run-dir data/system-validation-20260922/repeat-applications --phase applications
```

上列選 CPU 方便在無空閒 GPU 時重現，訓練速度會不同。CUDA 訓練可在啟動前設定本機空閒卡的 `CUDA_VISIBLE_DEVICES` 並指定 `--device cuda`；Application 的 `--cuda-visible-devices` 可明確覆寫 `.env` 僅供本次測試使用。分類／偵測驗證會在各阶段重用同一隔離專案，但不使用正式資料庫。

瀏覽器入口：設定 `APPLICATION_RUN_DIR` 指向應用 run，執行 `node tests/application-live-browser.mjs`；需安裝 Playwright，或以 `PLAYWRIGHT_MODULE` 指定其模組路徑。脚本會啟動僅綁定 localhost 的獨立後端與前端，測試完關閉。

實際 Agent 驗證另以同一 `--model-run-dir`／`--run-dir` 加上 `--phase agent` 執行，會傳送這個公開測試專案的需求及模型／節點資訊至已設定的服務，並可能消耗 API 額度。模型驗證與一般應用測試不會呼叫外部 Agent。歷次生成與執行失敗需連同成功紀錄保留，不能只依程序 exit 0 宣稱模型精度合格。
