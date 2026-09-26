# GPU 執行稽核

檢查日期：2026-09-25。範圍依使用者確認：所有模型訓練／推論與特徵計算強制 GPU，其餘 CPU 步驟保留並列明。合成資料驗證不建立工業檢測準確度保證。

## 訓練、校準與檢測

| 階段 | 修正後的運算位置 | 保留的 CPU 工作 |
| --- | --- | --- |
| GPU 裝置選擇 | `gpu_selection.inference_device` 一律要求 CUDA，不受舊 `INSPECTFLOW_REQUIRE_GPU` 值影響；`auto` 解析為第一張可見 CUDA 卡，沒有 CPU／MPS 回退 | 環境與裝置編號驗證 |
| PatchCore 特徵提取 | CUDA 正規化、WideResNet50-2 和 patch 特徵聚合；真正使用設定的 Batch size，最後不足一批照常處理 | 解碼、保持原契約的 OpenCV uint8 縮放、BGR 資料排布、特徵寫入磁碟 |
| PatchCore Coreset | CUDA 隨機投影乘法、初始距離、最遠點選擇與距離更新；投影矩陣留在 GPU，工作暫存分塊；不足顯存報錯 | 固定種子產生投影係數／初始索引、進度與取消輪詢、保存選中原向量 |
| PatchCore 檢測 | CUDA 特徵提取、分塊精確最近鄰搜尋、分數圖插值與平滑 | 模型／Memory Bank 讀取、序列化；閾值、連通區域與視覺化仍在 CPU |
| EfficientNet V2-M | CUDA RGB／ImageNet 正規化、訓練 forward／backward／optimizer、驗證及推論；產物重新載入後也在 GPU 驗證 | 圖片讀取、原 OpenCV 縮放、資料載入、指標彙整與權重檔讀寫 |
| YOLO 分類／物件偵測 | CUDA 模型、訓練與驗證；偵測及版本化分類的推論輸入正規化也在 GPU；檢查實際預測張量裝置 | 原影像／dataset resize、loader 資料增強、類別／框管理、指標整理、CPU 輸出 JSON |
| 驗證與校準 | 使用保存的訓練產物，同一套 GPU 模型入口 | 校準規則、門檻、評估報表、資料重疊檢查 |

偵測訓練要求 `ultralytics>=8.4.161,<9`，並在 worker 入口檢查最低版本。實機檢查的 8.4.161 版指派器在顯存不足時逐張於 GPU 重試；不接受可能在舊版依賴內部轉用 CPU 的執行路徑。

既有 artifact 格式維持可讀，影像 resize 契約維持 OpenCV。GPU 與 CPU 浮點運算及批次形狀可能產生微小數值差異，不能保證所有資料的 Coreset 索引逐位相同；重新建庫後仍須重新校準。保存 CPU／MPS 執行設定的舊工作會明確拒絕執行，不能藉由歷史設定繞過 CUDA 政策。

## 應用節點與即時檢測

| 節點／階段 | 運算位置與實際行為 | 稽核來源 |
| --- | --- | --- |
| 影像輸入 `input` | CPU 讀取與解碼 BGR 影像；不是模型計算 | `backend/pipelines.py:preview_pipeline`、`backend/realtime.py:_capture_worker` |
| 檢測 ROI `detection_roi` | CPU 驗證座標並於整張影格偵測後過濾框；不裁切模型輸入 | `backend/pipeline_runtime.py:PipelineExecutor.process` |
| 前處理 `preprocess` | CPU OpenCV `cv2.resize(..., INTER_AREA)`；目前只提供尺寸調整 | `backend/pipeline_runtime.py:PipelineExecutor.process` |
| 物件偵測 `detector` | 呼叫共用 `supervised.load_model`／`supervised.predict`，傳入產物設定的 `device`；GPU 約束由共用模型層執行。方框座標轉換與 JSON 組裝在 CPU | `backend/pipeline_runtime.py:PipelineExecutor.warmup/process` |
| 物件追蹤 `tracker` | CPU Python 幾何 IoU／距離配對；沒有神經網路或模型權重 | `backend/pipeline_runtime.py:track_objects` |
| 逐件裁切 `object_crop` | CPU NumPy 切片／複製 | `backend/pipeline_runtime.py:PipelineExecutor.process` |
| 影像分類 `classifier` | 每個物件呼叫共用 `supervised.predict`，傳入產物設定的 `device` 並重用已載入模型；GPU 約束由共用模型層執行。JSON 類別判讀在 CPU | `backend/pipeline_runtime.py:PipelineExecutor.warmup/process` |
| 自訂邏輯 `custom_logic` | CPU 隔離 Python 標準函式庫。輸入是 JSON 偵測結果／狀態，不是 GPU Tensor；不提供 PyTorch 或 CUDA 模型執行環境 | `backend/custom_runner.py`、`backend/custom_worker.py`、`backend/windows_custom_runner.py` |
| 結果 `result` | CPU JSON 序列化與狀態提交 | `backend/pipeline_runtime.py:PipelineExecutor.process` |
| 即時畫面顯示 | CPU OpenCV 框線／文字繪製、預覽縮圖與 JPEG 編碼；相機、影片解碼亦由輸入程序處理 | `backend/realtime.py:_overlay` |

內建應用節點「跨線事件判斷」、「產品去重計數」、「產品分類判斷」、「碰線計數」都使用相同自訂邏輯沙箱。它們處理已產生的物件、分類機率與事件，沒有再次呼叫模型。尤其「產品分類判斷」是門檻與路由判斷；真正的模型推論在其上游 `classifier`。

## 入口覆蓋

- 應用流程單張預覽：`components/pipeline-workbench.tsx` → `/api/projects/{pid}/pipelines/{identifier}/preview` → `pipelines.build_executor` → `PipelineExecutor.warmup/process`。
- 相機／影片即時檢測：`components/realtime-workbench.tsx` → `/api/projects/{pid}/realtime` → `realtime._run` → 相同 `build_executor` 與 `warmup/process`。
- 自訂節點編輯器測試：`components/custom-node-editor.tsx` → `/api/custom-nodes/test` → `custom_nodes.test_definition` → 相同 `CustomRunner`。此入口只執行 JSON 邏輯，並非另一條模型推論途徑。
- 自訂節點檢查：`custom_node_checks.py` 使用相同隔離 runner；不會載入替代模型。
- 檢測流程保存綁定不可變的模型產物快照；`build_executor` 驗證快照與內容雜湊後取出模型資源。執行裝置仍由共用模型入口驗證，不應在應用層新增可略過 GPU 約束的分支。

## 範圍與限制

「模型訓練／推論使用 GPU」與「整個應用流程完全沒有 CPU 運算」是不同要求。CPU 仍負責檔案與影片 I/O、影像前處理、輸出資料、幾何追蹤及業務判斷。自訂 Python 沙箱不可宣稱為 GPU 執行，也不應為了宣稱 GPU 而開放主機模型、使用者檔案或 CUDA 裝置存取。若後續要求這些非模型影像演算法亦使用 GPU，應實作相容的 GPU 原語並驗證像素／座標行為；任意 Python 使用者程式不能自動保證在 GPU 上執行。

## 本次驗證

實機：RTX 5070 Ti Laptop GPU，專用顯存 12,227 MiB；Python 3.12.12、PyTorch 2.14.0+cu130、Torchvision 0.29.0+cu130、Ultralytics 8.4.161。

- 實際本機 WideResNet50-2 權重：batch=2 加尾批=1 的建庫、manifest 驗證、GPU 推論通過；batch=8、256px 的卷積輸入為 CUDA `[8, 3, 256, 256]`，峰值配置約 961 MiB。顯存佔用不高不等於未使用 GPU。
- CUDA 最近鄰結果對 CPU float64 參考值、跨分塊並列、重複向量通過；Coreset 固定種子與投影的小型參考 fixture 索引相符；分數圖對 OpenCV 最大絕對差約 `2.98e-7`。
- Coreset 合成微型基準（16,000×128、選 500）GPU 約 0.072 秒，舊 CPU 約 2.821 秒；此數字不包含完整資料前處理、檔案與進度保存，不代表實際資料集的整體加速倍數。
- 取消輪詢不再每個代表向量讀取一次工作 JSON：選 2,048 個的 fixture 從 2,051 次降至 107 次；仍在至多 64 次 GPU 選取之間檢查，並保留完成／發布前檢查。取消後未發布 Memory Bank 或 manifest。
- 真實 EfficientNet V2-M 與 YOLO26n 權重各完成合成資料的一輪訓練、驗證、保存／重載、一般與快取應用推論。卷積與梯度 hooks 共檢查 1,790 次 forward、371 次梯度，皆在 CUDA；分類正規化 FP32 差值小於 `1e-6`。
- CPU／MPS、不可用 CUDA、錯誤 GPU 編號的快取、CPU predictor／後端與混合 buffers 都在模型 forward 前拒絕；PatchCore 的 CUDA OOM 與取消路徑已檢查。
- 臨時 `INSPECTFLOW_DATA` 下冷啟動 localhost API：即使 `INSPECTFLOW_REQUIRE_GPU=0`，健康檢查仍回報 GPU-only；CPU／MPS／無 CUDA 訓練請求回傳 422 且未排入工作。
- TypeScript 型別、Oxlint、前端正式建置、Python 編譯及 diff 檢查通過。瀏覽器已確認 PatchCore 顯示 Batch size=8，裝置清單只有 GPU。
- 確認正式本機 API 沒有排隊／執行中工作、沒有即時工作後，重新啟動已辨識的工作站程序；API 與前端健康檢查通過，GPU-only 和 PatchCore CUDA available 皆為 true。

驗證腳本位於 ignored `data/gpu_patchcore_smoke.py`、`data/gpu_supervised_smoke.py`、`data/gpu_api_audit.py`。沒有加入舊式 tests suite，也沒有以合成資料宣稱產線準確度。
