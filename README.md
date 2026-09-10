# InspectFlow AI · 本機 MVP

這是一個可操作的瑕疵檢測流程工作站，不是概念展示頁。目前為 V0.3，加入正常參考分支、節點側欄設定及可編輯的標註工作區；不包含權限分級。

程式與歷次規劃文件已集中在此資料夾。先讀 [專案說明](專案說明.md)；歷次文件位於 `docs/planning/`，現行功能以本 README 與程式為準。

## 先開始操作

### Windows 照片流程測試

已安裝依賴後，雙擊 `start-inspectflow.cmd`，開啟 `http://127.0.0.1:5173/`。
建立專案後，在「流程建置」左側直接選擇 DINOv3、影像分類或物件偵測流程；不需要使用 Agent。
到「資料與標註」上傳 PNG／JPEG／WebP，再按「結果顯示」節點的「執行」，可查看整條流程的輸出。
分類／偵測快速流程預設只辨識，顯示 `UNSCORED`，不會自行將通用物件當成瑕疵。
要測試 OK／NG，選取品質判定節點、勾選「啟用 OK／NG 品質判定」，並設定合格類別或物件數量。
「環境與說明」可實際驗證三個模型，分類／偵測驗證後會列出可辨識類別。

官方 YOLO11n 分類／偵測示範權重可透過以下命令下載，會存入忽略的 `models/` 並填入 `.env` 空白設定；既有非空設定保留。
這些模型分別使用 ImageNet／COCO 類別，並未針對使用者的工件瑕疵訓練。

```powershell
.venv312/Scripts/python.exe scripts/setup_models.py
```

DINOv3 需先在 [官方模型頁](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) 取得帳號存取核准，再於本機終端機登入及下載（勿將 token 貼到對話或提交 Git）：

```powershell
.venv312/Scripts/hf.exe auth login
.venv312/Scripts/python.exe scripts/setup_models.py --dino
```

完成後重啟服務。DINOv3 需要同尺寸正常 Golden 與待測照片；單張試跑僅供查看差異，正式獨立測試仍須先完成校準。
可用 `.venv312/Scripts/python.exe -m scripts.smoke_models` 驗證已安裝權重的上傳、推論與結果介面；使用暫存資料和官方範例照片，缺少 DINOv3 時明確回報未完成。
目前已驗證 YOLO 實際推論及 Python 測試；DINOv3 隨機小模型測試僅驗證架構接線，正式權重需要上述授權。

在已完成安裝的這台 Mac，雙擊 **啟動InspectFlow.command**。瀏覽器網址為 http://127.0.0.1:5173/ 。請保留啟動的終端機視窗。

1. 建立專案，切到「資料與標註」。
2. 沒有圖片時，可在「流程建置」按「載入合成練習流程」。它會明確使用 **像素差異（非 AI）**，讓你先練習節點執行、裁切與差異圖查看，不提供 OK／NG 門檻校準；它不是 DINOv3 展示或工業準確率證據。
3. 使用自己的資料時，在「資料與標註」上傳多張圖片或資料集資料夾。選擇「YOLO 物件標註」框選物件，或「整圖正常／異常審核」判定整張圖片。整圖模式只有「正常／異常」兩個判定按鈕，點選即儲存並前往下一張待審圖片，不需額外按儲存。全部圖片審核完成後可下載 ZIP，解壓後為「正常」與「異常」兩個資料夾；可重新選圖修改判定後再次下載。
4. 需要正常參考時，先將圖片審核為正常並切分為「正常參考」，儲存後在流程的正常參考節點選為 Golden。在 ROI 節點設定檢查區域；需要平移對齊時，再框「定位模板」。本版會在整張待測圖搜尋模板，不支援旋轉、尺度或透視。
5. 為每張校準圖標示真實 OK／NG，保存標記；測試圖片另放「獨立測試」。
6. 回流程畫布，使用助手產生建議並「套用到畫布」，或自己增刪方塊、連線。按「檢查流程」與「儲存專案」。
7. 點選方塊會在右側顯示設定。ROI 在一張圖框選並套用後，會以相同比例套用到全部圖片；同尺寸圖片對應相同像素位置。按節點 B 的「執行」會對目前資料集全部圖片，沿接線逐張從影像輸入執行至 B，再自動展開 B 的輸出；正常參考圖節點只處理 Golden。按「顯示」在節點旁展開固定大小的圖片預覽：影像輸入直接顯示目前資料集的全部圖片，不必先執行，預設從所選圖片開始；其他節點只顯示實際產生的輸出，預設顯示最新一張。使用「上一張／下一張」切換圖片，不會重新執行或改變所選圖片。預覽會隨節點移動，按「收合」可隱藏，不使用彈出視窗或圖片縮放控制。右側僅保留節點設定。上游不需要後面模型已就緒。
8. 只有 DINOv3 流程需要在「DINOv3 異常門檻」節點開啟「校準集試跑與門檻校準」，試跑後人工調整差異門檻及最小面積；保存校準後才能評估獨立測試集。分類與偵測使用自己的類別、信心篩選及品質規則，可在「結果顯示」節點開啟「批次試跑與檢查結果」進行批次評估。

「資料與標註」是頂層獨立工作區，流程節點不提供跳轉入口。資料上傳、標註儲存與移除圖片不會儲存或覆蓋流程草稿；標註選圖也不改變節點試跑圖片。流程與資料仍可使用同一專案的圖片，資料變動仍會使校準失效。YOLO 模式只提供物件框選與類別標註，不顯示整圖品質判定，也不要求先做正常／異常審核才能匯出已標註的物件框。整圖審核可不畫框，既有物件框會保留；下載以整個專案的已儲存審核為準，新增待審圖片後會暫停下載，直到全部完成；篩選使用已儲存的品質，避免審核草稿讓圖片提早離開待審清單。匯出 ZIP 包含圖片、dataset.json 整圖審核資料、COCO 與 YOLO。

試跑與校準沒有獨立頁籤：資料集逐節點執行使用節點的「執行／顯示」，門檻調整與批次校準由異常門檻節點開啟，批次評估、歷史工作及逐張結果由結果顯示節點開啟；操作視窗關閉後，背景工作仍會繼續。

流程與標註分開儲存。標註可新增、選取、移動、八方向縮放、修改類別及像素座標、刪除與復原／重做；支援 B 畫框、V 選取、Delete 刪除、Ctrl+Z 復原、Ctrl+S 保存。圖片及頁籤切換會保留每張圖片的未儲存草稿，離開頁面會提醒；草稿尚未保存時不可切換專案或執行批次評估。重新整理／關閉頁面仍需先保存。未實作自動標記、SAM、多邊形及像素遮罩。

## 已完成與尚未完成

| 功能 | MVP 狀態 |
|---|---|
| 多個本機專案、圖片上傳、SQLite 保存、縮圖、軟移除 | 已實作 |
| 流程拖曳、增刪節點、連線、復原、JSON 匯入／匯出 | 已實作；一條待測路徑，另支援正常參考來源接入 DINOv3；尚不支援任意分支 |
| Golden、固定 ROI、平移 Template Matching | 已實作；尺寸不符、定位失敗與越界明確報錯 |
| DINOv3 原始局部特徵比對 | 已實作本機 ViT adapter；需自行提供合法取得的預訓練權重 |
| 像素差異檢測 | 已實作真正的 OpenCV 計算，名稱與 DINOv3 明確分開 |
| 批次工作、逐圖進度、取消、節點耗時、結果快取 | 已實作；單背景執行緒，一次一工作，取消在目前圖片完成後生效 |
| 固定色階熱圖、Threshold／連通區校準、誤判／漏檢瀏覽 | 已實作；門檻校準只限 DINOv3，不重跑特徵模型 |
| 校準失效、測試集鎖定門檻、群組切分、重複圖片檢查 | 已實作 |
| OK／NG 標示、可編輯瑕疵框、COCO／YOLO／資料清單匯出 | 已實作；YOLO 排除 reference 與沒有框的 NG／未判定圖片 |
| 文字需求到流程 | 預設離線規則式模板助手；可選本機 Ollama 需求規劃 |
| Detector／Classifier 推論 | 已實作本機 Ultralytics adapter、前處理、專用篩選／判定；需提供已訓練模型 |
| Detector／Classifier 訓練 | 尚未實作訓練 UI；本版提供標記、資料匯出與外部訓練模型推論 |
| 逐節點執行與輸出 | 已實作上游子流程執行、節點旁圖片預覽、前後張切換、舊輸出提示；同一圖片重跑更新最新輸出，不增加張數，已移除圖片不列入預覽；重新開啟專案會載入最近 20 筆工作的節點輸出 |
| Agent 影像語意理解、自動多輪試跑修正 | 尚未實作；目前分析文字、資料數量與 Golden 基本統計，套用／試跑由使用者操作 |
| 多正常參考品、SIFT、相機、SAM、分割與設備串接 | 依路線圖留待後續版本 |

**本 MVP 沒有 PatchCore，也不將 DINOv3 沒有就緒的情況偷偷替換成其他方法。**

## 安裝到另一台電腦

建議 Python 3.12 與 Node.js 22.13 以上。先進入此專案目錄：

```sh
python3.12 -m venv .venv312
.venv312/bin/python -m pip install -r requirements.txt
npm ci
.venv312/bin/python scripts/launch.py
```

Windows 請使用虛擬環境的 `Scripts/python.exe`，前端及後端也可分開啟動；本次未驗證 Windows 啟動器。

```sh
# 終端機一
.venv312/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
# 終端機二
npm run dev
```

前端是 Sites 產生的 React／TypeScript／Vinext（Vite）基底，使用 React Flow 與 Base UI／Shadcn。後端是 FastAPI、Pydantic、SQLite、NumPy、OpenCV；模型為 PyTorch／Transformers。這是依本機推論需求調整的 Sites 介面，不部署到 Cloudflare 執行 DINOv3。

`npm run build` 可驗證前端建置。**目前交付入口是本機開發伺服器；不是網路對外服務。** 不要直接將 5173／8000 開放到網際網路。

## 啟用真正的 DINOv3

```sh
.venv312/bin/python -m pip install -r requirements-model.txt
```

模型需由你依官方條款取得。支援 Hugging Face 格式的 DINOv3 ViT，例如 `facebook/dinov3-vits16-pretrain-lvd1689m`，目錄中需有 config、preprocessor config 與完整 safetensors。不要使用 ConvNeXt 權重、單獨 `.pth` 或其他模型冒充。

在專案新增 `.env`（可參考 `.env.example`）：

```dotenv
DINO_MODEL_PATH=/你的完整路徑/dinov3-vits16
CLASSIFIER_MODEL_PATH=/你的完整路徑/classifier-best.pt
DETECTOR_MODEL_PATH=/你的完整路徑/detector-best.pt
OLLAMA_MODEL=
OLLAMA_URL=http://127.0.0.1:11434
```

停止原服務後用啟動器重新啟動。啟動器讀取 `.env`；手動執行 uvicorn 時，請自行 export 變數。頁面「環境與說明」可查看設定與載入狀態。模型目錄存在只代表已設定，第一次試跑才真正驗證權重。

實作會排除 CLS 與 register tokens，保留空間 patch 特徵，計算 `d = (1 - cosine_similarity) / 2`。Golden 與待測圖共用明確的方形 Resize、正規化與輸入尺寸；不進行隱藏中心裁切。原始長寬比會被縮放，因此小瑕疵及長條 ROI 需實測解析度是否足夠。

Golden 特徵快取到 `data/features/`，分數圖、Crop、熱圖及工作快照保存到專案工作目錄。更換 Golden、ROI、定位、輸入尺寸或模型檔案狀態會改變指紋，舊校準不可再使用。模型更新檢查採檔名、大小、mtime，並非全檔密碼學完整性驗證。

移除目前 Golden 時，確認視窗會提示將解除正常參考設定；確認後會一併清除 Golden 並使校準失效，仍保留本機原檔與歷史工作。需要正常參考的節點必須重新選圖後才能執行。

目前沒有下載／使用工業預訓練權重，**不能宣稱 DINOv3 的實際瑕疵召回率**。模型整合測試使用隨機初始化的小型 DINOv3 架構，只验证 token、形狀、正規化、相同比對與快取，不代表檢測效果。

## 分類與物件偵測

```sh
.venv312/bin/python -m pip install -r requirements-supervised.txt
```

在 `.env` 設定 `CLASSIFIER_MODEL_PATH`／`DETECTOR_MODEL_PATH`，使用自己已訓練的對應 Ultralytics classify／detect 模型。啟動器重新啟動才會讀取設定；沒有設定權重時仍能執行 Input、ROI Crop、前處理，但模型節點會明確回報未就緒。不自動下載通用預訓練模型，也不以模擬結果取代推論。

- 分類：Input → [平移定位] → ROI Crop → 前處理 → 分類模型 → 分類品質判定 → Result。
- 偵測：Input → [平移定位] → ROI Crop → 前處理 → 物件偵測 → 信心／類別篩選 → 瑕疵／數量判定 → Result。
- 前處理完整縮放 ROI 成正方形，輸入尺寸在前處理節點設定；正規化由模型介面負責。模型的訓練前處理必須相容，否則可能降低準確率。
- 分類品質判定預設合格名稱為 `OK,normal`，請依模型實際類別改寫；最高機率低於「最低信心」則為 UNKNOWN，否則依合格名稱決定 OK／NG。
- 偵測篩選只保留指定類別與信心足夠的框；留空代表保留全部類別。預期數量為 -1 表示「有選定瑕疵即 NG」；非負整數表示「框數剛好等於預期才 OK」。
- 偵測輸出含模型輸入座標 `bbox` 與原圖座標 `original_bbox`，不應混用。模型推論本身會做 NMS，adapter 的低信心起點為 0.001。
- 上述信心值是模型輸出的篩選設定，不是 DINOv3 的異常差異門檻。它們同樣應以獨立驗證資料確認，不代表不需要人工驗證。
- 只載入可信任的模型檔案；某些 PyTorch 權重格式可包含可執行內容。此本機開發版不是不可信模型的沙盒。

目前提供官方通用分類／偵測權重下載工具，並已在本機安裝 Ultralytics、驗證真實推論；尚未以使用者的工件驗證模型效果。單元測試使用可控輸出驗證接線、篩選、座標與判定規則；通用模型和測試結果不能宣稱工業精度。

## 啟用本機語言模型助手

先自行安裝並啟動 Ollama，準備可用模型，在 `.env` 設定 `OLLAMA_MODEL` 為該模型名稱，重新啟動 Python 服務。

只有選擇「根據需求選擇」時，才呼叫本機模型。傳入使用者文字與資料統計，沒有傳送工件圖片；回覆只允許 `dinov3`、`detector`、`classifier` 與平移需求，之後仍用同一節點契約生成及驗證。模型失敗會報錯，不偽裝成 AI 已回覆。

沒有設定 Ollama 時，介面清楚標示「離線規則模式 · 非 LLM」。請勿將此模式在競賽中描述成完整自主 Agent。已預留真實本機 LLM adapter，但本次沒有已配置的 Ollama 模型可做端到端驗證。

## 資料及校準規則

- `data/inspectflow.sqlite`：專案、工作、資料標記；`data/<project_id>/`：原圖、分數與衍生影像。
- UI 移除圖片採軟刪除，原檔及紀錄仍保留；本版沒有 UI 復原入口，需開發者恢復 removed 旗標。
- 同一圖片內容不可重複上傳至同一專案。同一非空群組不得跨 reference／train／calibration／test，請用群組 ID 表示同一實體零件或相近連拍。
- 定位失敗、影像尺寸不符等是 `UNKNOWN`，不混入 OK／NG 指標分母。
- 差異門檻使用 `>`；最小連通區使用 `>=`。面積為原 ROI 像素，不是毫米，也不是整張影像比例。
- DINOv3 測試集只讀取已保存門檻。不得拿測試集反覆選門檻，再宣稱是獨立測試結果。
- 修改圖片標示會撤銷已保存校準；原始分數仍可在資料切分未改變時重用，再次人工確認。
- 流程單一路徑有型態與順序限制：DINOv3 待測路徑是 Input → [Align] → [Crop] → DINOv3 → Threshold → Result，另有 Reference → DINOv3 正常參考分支；像素差異為 Input → [Align] → [Crop] → Pixel Compare → Result（UNSCORED，只供差異查看）；分類／偵測見上節。Golden／ROI 仍為專案設定；Reference 節點輸出正常參考 ROI，DINOv3 內部對兩張 ROI 使用相同縮放／正規化並比對 patch 特徵，不會每張圖重新訓練模型。
- 單節點試跑只驗證所選節點及其上游，因此允許下游尚未接完；Reference 可獨立執行，不要求選擇待測圖或載入 DINOv3；全流程仍拒絕斷線、循環、重複與錯誤型態。每次會重跑上游，不是任意中途續算。
- 節點輸出是執行快照。修改圖片或設定後會提示舊輸出，需重新執行；只移動方塊不影響結果。試跑輸出不計入正式校準／測試指標。
- 每個工作保留流程快照與耗時；移除歷史原圖可能令舊工作原圖預覽不可用，衍生結果仍在磁碟。

## 驗證

```sh
.venv312/bin/python -m pytest -q
npx tsc --noEmit
node tests/resize-observer.mjs
node tests/frame-resize-observer.mjs
npm run build
npm audit
```

測試會用獨立暫存目錄，不更動你在 UI 裡的資料。包含 API 端到端校準、獨立測試、座標、門檻、資料匯出、未知模型與失效檢查；模型依賴未裝時，DINOv3 架構測試會跳過。已用本機合成資料人工驗證畫框、移動／縮放、改類別、草稿保留、保存與 Reference 獨立輸出；未執行真實工件效能測試。

WebMCP 在支援瀏覽器中以漸進增強方式提供讀取專案及暫存模板工具；無支援環境時不影響手動使用。本次未在 WebMCP runtime 驗證，不視為已完成驗收的對外功能。

尺寸監聽的原生瀏覽器回歸測試：啟動開發伺服器後開啟 `http://127.0.0.1:5173/tests/frame-resize-observer.html`。測試先刻意以原生 ResizeObserver 觸發循環通知，再驗證延後回呼與實際頁面初始化都沒有該通知；預期頁面顯示 `passed: true`。此測試不使用專案資料。

## 參考與原創範圍

參考其他專案的公開製作方式，但此 MVP 的後端執行器、資料契約、校準 API 與操作介面為本次撰寫，沒有複製第三方應用原始碼。

- [Ultralytics Predict 文件](https://docs.ultralytics.com/modes/predict/)：分類機率、物件框與本機推論介面。
- [Roboflow Workflows](https://docs.roboflow.com/workflows)：可組合視覺處理方塊與本機執行概念。
- [ComputerVisionFlowUI](https://github.com/FlorianVal/ComputerVisionFlowUI)：React Flow＋視覺節點預覽的參考方向。
- [DINOv3 官方實作](https://github.com/facebookresearch/dinov3)與 [Transformers DINOv3 文件](https://huggingface.co/docs/transformers/model_doc/dinov3)：局部 token 與模型載入。
- [DINOv3-Sentry](https://github.com/massimilianoviola/dinov3-sentry)：正常特徵比對與面積觸發思路；未移植其 memory bank 演算法。

套件與模型各自保有其授權。商用或競賽公開原始碼前，另行確認模型與依賴條款；目前不附帶第三方預訓練權重。

## V0.3：節點與標註操作

- 新建 DINOv3 流程帶有獨立 Reference → DINOv3 連線。舊流程保持相容，可按「補上正常參考節點」加入來源，不會覆寫既有 ROI 或門檻。
- DINOv3 是正常圖特徵比對，不是通用物件偵測器。單張 Golden、相同取像尺寸、對位與照明穩定是目前方法的限制；更強的多參考記憶庫與工業效能評估不在本版內。
- Label 是人工真值：OK／NG 用於品質評估，瑕疵框和類別可匯出做外部偵測模型訓練。保存標註不會自動訓練 DINOv3 或 YOLO。
- 匯出 ZIP 保留全部原圖、dataset.json 與 coco.json，另包含 yolo/data.yaml、images/{train,val,test}、labels/{train,val,test}。calibration 對應 val；reference 排除；OK 無框會輸出空標籤；NG／unknown 無框不會被當成負樣本。空切分及沒有類別的資料集仍需補齊才能用來訓練。
- 標註 ROI 與瑕疵標記分離：檢查 ROI／定位模板在節點右側設定；瑕疵框在「資料與標註」編輯。
- 標註幾何檢查：`node tests/annotation-geometry.mjs`。

互動方式參考 [Roboflow Workflows](https://docs.roboflow.com/workflows) 與 [Roboflow Annotate](https://docs.roboflow.com/annotate/use-roboflow-annotate) 官方公開說明；這是本機工作站的對應實作，不宣稱完整複製 Roboflow 的雲端訓練、任意 DAG、多人審核、SAM 或自動標記能力。
