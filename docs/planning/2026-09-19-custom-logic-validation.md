# 自訂節點與 Real-time 驗證紀錄

日期：2026-09-19。操作方式見[使用指南](../custom-nodes-and-realtime.md)。

## 自動檢查

| 檢查 | 結果 |
|---|---|
| `python -m pytest -q`（`.venv312`） | 633 passed、6 skipped；選用模型相關測試略過 |
| Agent 草稿保留／最終獨立驗證的針對性測試 | 32 passed；含完整回歸之後新增的修正紀錄案例 |
| `node tests/custom-flow.test.mjs` | 4 passed |
| `npx tsc --noEmit` | 通過 |
| `npm run lint` | 通過 |
| `npm run build` | 通過 |
| `npm run build:local` | 通過 |
| `git diff --check` | 通過 |

前端兩種建置在相同原始碼的暫存副本執行，共用已安裝的依賴，沒有覆蓋正在使用的正式 `dist`。建置仍有既有的大型 chunk 與 Vinext 路由靜態分類提示，沒有阻止建置。

新測試涵蓋：

- 真實 bubblewrap／seccomp worker：無法讀取主機測試憑證、禁止網路、非 root、無窮迴圈逾時、超量回傳、錯誤行號、不同實例狀態隔離。
- 手寫／Agent 來源程式、預期結果及連續測試、失敗修正上限、專案 revision、程式雜湊與不可變版本。
- 有限線段、方向、容許帶、跨側確認、預測觀測排除、過期觀測、事件重送去重。另以手動連接的 detector → tracker → 自訂跨線 → 自訂去重鏈驗證計數不會因再穿越或同 frame_id 重送而增加。
- 三件產品以不同顏色裁切資料驗證身分對應，包含超出原圖框的裁切、不同分類分數與低信心 UNKNOWN；原始分類資料保留。
- 實際 AVI 解碼／逐格播放、Session 互斥、新 run_epoch、精確影格 JPEG、來源時間、事件／指標／狀態檢查點一致保存及事件紀錄大小限制。
- 停止時立即釋放取像程序，分類只完成正在執行的單次呼叫，剩餘產品不再執行，取消影格不提交狀態。
- 暖機模型在 Session 中重用，避免每個裁切產品重新讀取整份權重。

原本兩筆 ROI 祖先執行測試的 fixture 只在 Inference 加 crop，會被既有「訓練／推論前處理一致」遷移移除；這次補齊對應 Train crop，使測試繼續驗證其原本的逐節點執行目的，沒有修改既有遷移行為。

## 瀏覽器操作

使用獨立暫存資料庫、8189 API 與 5189 前端測試，沒有操作公開服務的專案資料。已操作新增空白畫布、加入節點、實際拖曳接點拉線、撰寫／執行連續 Python 測試、保存／重載流程及程式版本、影片上傳／執行、桌面與窄螢幕顯示。16 幀測試影片逐格完成，最後顯示第 16 幀、相符程式指標與來源時間；這個測試程式累計的是測試影格，不能當成產品辨識準確率。

Agent 生成 API 的單元測試使用 provider 邊界替身，生成原始碼的驗證與執行使用真實隔離 worker。另已新增真實 Gemini 與公開資料的整合實測，見下節；兩種測試結果分開記錄。

瀏覽器亦驗證 Agent 回傳兩個草稿時：第一個能更新原本接線的節點，第二個可單獨加入，切回第一個仍可保存下一版；不會產生意外斷線或使用舊 base_version。修改封閉參數 schema 時，已移除的舊欄位不會殘留阻止流程保存。

最新入口改為單一 Train／Inference／Application 列。`tests/flow-mode-browser.mjs` 使用完整攔截的 API fixture 驗證模式切換、未存畫布／Python 草稿保留、Agent required_checks，以及訓練中返回進度／取消、延遲切換不覆蓋新選擇、返回 Application 更新模型下拉清單。它是瀏覽器互動回歸測試，不冒充模型或 Gemini 的實測。

## 公開資料與真實模型

重現方式與來源限制見[小型實測指南](../application-smoke-test.md)。實際產物位於 `data/application-smoke-runs/20260919-real/`，與正式資料分離。

- 下載 Fruits-360 固定版本的 84 張真實照片，來源、授權與雜湊已保存。11 張香蕉照片未達偵測條件，明確排除；使用實際偵測框得到 train 43、validation 14、test 16 張裁切圖。
- 透過資料集匯入 API 與 Train API 訓練 EfficientNetV2-S：96×96、8 epochs、seed 37、batch 8、learning rate 0.0003、CUDA。依驗證結果選第 2 epoch 的權重。
- 保存 recognition-only 版本後，以 Inference API 對 16 張保留裁切圖檢測，16／16 分類正確，最低信心約 0.811。這是相關旋轉照片且先通過偵測篩選的小資料流程檢查，不是獨立產品泛化準確率。
- YOLO26n 對三件照片組成的 36 影格影片逐格真實偵測，每影格皆有 3 件，追蹤 ID 全程穩定。影片原始設定 12 FPS；這個數字不是後端實測處理 FPS。

實際 Gemini 在原額度的跨線生成測試收到 `MAX_TOKENS` 截斷；診斷回覆包含 7,860 推理 token、318 輸出 token。自訂節點回覆上限調整為 32,768，保留一般聊天 8,192，並補上明確截斷錯誤。後續跨線程式經一次自動修正通過獨立驗證。計數生成期間另遇服務端暫時錯誤，測試從未完成步驟接續，沒有以替身節點取代。

最終使用 `gemini-3.5-flash` 生成三份真正原始碼：跨線、去重計數、分類分流，各自經一次自動修正並保存。計數與分類的初始 schema 使用了不支援的 object 形式 additionalProperties，平台拒絕後由 Agent 改正。服務在部分新請求／修正請求回傳暫時錯誤，已補上保留草稿、測試及 attempts 的行為；失敗回覆不當成通過。最後另以最終版 checker 對三份程式的自身測試與獨立案例全部重驗通過，結果為 `final-node-verification.json`。

Application 經 API 逐一建立並連接：input → detector → tracker → object_crop → classifier → 自訂分類分流 → 自訂跨線 → 自訂去重計數 → result。單張預覽得到三件產品，保存的流程載入 Real-time 影片後：

| 實際執行 | 結果 |
|---|---|
| 處理／捕捉／丟棄影格 | 36／36／0 |
| 最終 Session | completed |
| 累積總數 | 3 |
| 依產品類別計數 | apple 1、banana 1、orange 1 |
| 跨線事件 | 第 20 影格各產生一次 negative 方向事件 |
| 最後影格分流 | APPLE／BANANA／ORANGE，皆通過 0.8 門檻 |

這次 Session 含暖機約 5.2 秒，不將影片設定的 12 FPS 稱為處理速度。原始碼、實際模型輸出、流程快照、事件與對照結果均保存於測試目錄。

另外使用 8189 隔離 API 與 5189 前端，以真實瀏覽器載入九節點 Application 流程，在 Real-time 頁上傳同一段 AVI 並按開始。再次得到 completed、36 影格、0 丟棄、總數 3 與三類各 1，沒有瀏覽器 JavaScript 錯誤；不是攔截 API 的模擬結果。保存 `browser-result.json`、`application-browser.png`、`realtime-browser.png`。兩個臨時服務均已停止，正式服務未變更。

最後將結構化指標改為通用名稱／數值列表，避免 by_class 的 JSON 在小卡片斷行；總數仍以大字顯示。此排版以已記錄的實際 Session 資料做獨立展示測試，保存 `realtime-metrics-display.png`，標示「已記錄結果展示」。它沒有重新推論模型；排版更新後的 TypeScript、lint、本機建置及瀏覽器檢查均通過。

## 現場驗收範圍

此環境沒有可用實體 USB 相機（未找到 `/dev/video*`）。公開水果的合成影片已完成串接驗證；競賽現場產品與實拍影片仍需另外驗收。相機硬體接入、實際模型準確率、產品漏計／重複率、遮擋時追蹤身分與 FPS 必須在展示設備上量測。新畫布目前支援線性 detector／classifier 應用；原有 PatchCore 畫布保持相容。

目前公開正式服務未重新部署；程式、文件與檢查已在工作分支備妥，部署需使用專案既有服務管理流程。
