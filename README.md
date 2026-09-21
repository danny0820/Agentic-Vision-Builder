# Agentic Vision Builder

**以流程節點完成資料準備、模型訓練與視覺檢測的工作站。**

Agentic Vision Builder（程式內部名稱 InspectFlow AI）整合 **PatchCore 異常檢測、影像分類、物件偵測**，讓使用者在瀏覽器中建立流程、上傳資料、訓練模型、調整檢測規則並保存可重複使用的版本。另提供獨立標註工作區，以及依自然語言提出流程建議的 AI Agent。

模型訓練與推論在執行後端的電腦上進行。單機使用時資料保存在本機；部署至伺服器時，使用者正式上傳的圖片、標註與模型會保存在**伺服器磁碟**。

[快速開始](#快速開始) · [資料準備](#資料準備) · [部署指南](部署與執行指南.md) · [完整技術介紹](系統介紹報告.md) 

## 系統可以做什麼

| 方法 | 適合的問題 | 訓練資料 | 檢測結果 |
|---|---|---|---|
| PatchCore 異常檢測 | 正常外觀相對固定，缺陷樣本難以蒐集 | 正常圖片，用於建立特徵 Memory Bank | 正常／異常、異常分數與熱圖 |
| 影像分類 | 判斷整張圖片屬於哪個類別 | 依類別分資料夾的圖片 | 類別名稱；未達設定門檻時提示低於信心門檻 |
| 物件偵測 | 找出圖片中物件的位置與種類 | 圖片及對應 YOLO 框標註 | 在圖片上呈現偵測框、類別與數量 |

分類使用 EfficientNet V2-S；物件偵測預設使用 YOLO26n；PatchCore 使用預訓練特徵抽取器建立正常樣本記憶庫。模型缺失或格式不符會回報錯誤，不會以模擬結果代替。

### 工作區

- **流程建置**：在同一列切換 Train／Inference／Application，編輯節點與連線，檢查輸入輸出，執行訓練、校準、檢測及應用流程。
- **Label 標註**：匯入圖片、資料夾或 ZIP，獨立選擇物件偵測、影像分類或正常／異常品質標註。影像分類可自訂多個類別，使用類別按鈕快速保存並切換下一張。
- **Agent 聊天助理**：以聊天方式詢問資料準備、標註、訓練與檢測操作，也能附加參考圖片、請 Agent 建立或調整流程。介面以單一聊天視窗為主，可點選常見問題直接開始對話；一般問答不建立流程。產生建議後，按「查看流程建議」開啟預覽視窗，確認設計理由、節點用途與資料擴增評估，再手動套用。
- **Application**：在流程建置內自由加入與拉線連接模型、追蹤、逐件裁切和 Python 自訂節點。判斷程式可手寫或由現有 Agent 生成、測試、修改與保存，不需套用計數／分類模板；可指定獨立的跨線、去重計數或分類分流驗證要求。
- **Agent 建立應用**：直接在聊天描述應用需求，Agent 依目前專案的模型、節點庫與畫布產生可編輯的節點及連線。節點庫已準備跨線事件、產品去重計數與產品分類判斷三個可修改的 Python 節點。預覽後載入 Application 畫布，保存即可供 Real-time 選用。
- **Real-time 檢測**：載入保存的自訂檢測流程，呼叫後端 USB 相機或上傳影片執行；顯示逐件結果、追蹤 ID、自訂指標及事件。

画布具有節點型態與順序驗證，新的檢測流程支援線性串接及隔離執行的自訂 Python 判斷。自訂節點需要 Linux bubblewrap、系統 Python 3.12 和 libseccomp2；隔離不可用時會明示。操作與環境限制見[自訂節點與即時檢測指南](docs/custom-nodes-and-realtime.md)。

公開小型水果資料的下載、真實模型訓練、Agent 自行生成節點與 Real-time 整合測試，見[小型實測與重現方式](docs/application-smoke-test.md)。

## 從資料到檢測

```mermaid
flowchart LR
    A[建立專案與選擇方法] --> B[輸入訓練資料]
    B --> C[檢查資料與類別]
    C --> D[前處理與選用資料擴增]
    D --> E[訓練模型或建立 Memory Bank]
    E --> F[校準與驗證]
    F --> G[保存檢測版本]
    G --> H[切換 Inference 並選擇版本]
    H --> I[輸入新圖片]
    I --> J[查看類別、偵測框或異常熱圖]
```

訓練資料在流程的**輸入資料節點**準備，模型訓練節點接續使用該資料，不需要重複上傳。訓練完成後，後續校準與保存版本沿用這次的模型；執行檢測時才選擇要使用的既有模型／版本。

版本保存模型與相關流程、校準設定，使後續檢測能沿用一致條件。調整會影響結果的設定後，應重新完成對應校準與驗證。

## 資料準備

### 影像分類：一個子資料夾代表一個類別

上傳包含分類子資料夾的根目錄，系統依其下一層資料夾辨識類別名稱與類別數。

```text
products/
├── scratch/
│   ├── sample-001.jpg
│   └── sample-002.jpg
├── dent/
│   └── sample-003.jpg
└── good/
    └── sample-004.jpg
```

此例有 `scratch`、`dent`、`good` 三類。範例只說明目錄結構；實際訓練每類需要足夠圖片，才能拆出訓練與驗證資料。

側邊設定可調整資料切分比例，預設 **80% 訓練、20% 驗證**。這裡的驗證集用於訓練評估，不等於完全獨立的最終測試集。需要正式驗收時，另準備未參與訓練與校準的測試資料。

### 物件偵測：先圖片資料夾，再標註資料夾

1. 上傳圖片資料夾。
2. 上傳對應的 YOLO `.txt` 標註資料夾。
3. 提供類別名稱，可使用 `classes.txt`。
4. 在資料檢查視窗處理問題後，再正式匯入訓練資料。

```text
images/                     labels/
├── part-001.jpg            ├── part-001.txt
├── part-002.jpg            ├── part-002.txt
└── batch-a/                └── batch-a/
    └── part-003.jpg            └── part-003.txt
```

每行標註為 `class_id center_x center_y width height`，座標相對圖片尺寸正規化至 0–1。類別編號從 0 開始；沒有物件的負樣本需提供空白標註檔，缺少標註不會直接視為負樣本。

系統會檢查缺少或多餘標註、重複檔案、圖片損壞、不支援格式及不合法的框座標。視窗支援補上／替換檔案、逐筆移除，以及**一鍵移除所有問題項目**。移除作用於當次待匯入清單，不會刪除使用者電腦上的原始檔案。

未切分的資料可依側邊比例拆成訓練／驗證集；為維持類別覆蓋，實際張數可能略有調整。已包含 `train` 與 `val`／`valid`／`validation` 的資料可保留既有切分；`test` 不作為訓練資料匯入。

### 既有 JSON 與標註工作區

進階資料來源可選擇既有 JSON 檔案，並依資料格式提供其引用的圖片。JSON 是既有資料整合入口，一般使用者可直接使用資料夾上傳。伺服器絕對路徑來源只適合可信任管理者使用。

Label 工作區有三種獨立標註模式。物件偵測可建立框標註並匯出 YOLO 標註、類別列表、資料設定與清單；影像分類可設定 1–256 個類別與名稱，點擊對應按鈕即可保存並跳到下一張，下載 ZIP 僅含 CSV 標註對照表與類別資訊，不重複包含圖片；正常／異常僅用於品質標註。分類類別與品質標籤分開保存，不會把其他類別轉成異常。分類 CSV 記錄原圖片相對路徑、類別編號與名稱；可在分類流程的「訓練資料」節點選擇「使用 Label 標註 CSV＋原圖片」，上傳解壓縮後的 `labels.csv` 與原圖片資料夾，不必依類別重新整理資料夾。系統以 CSV 的類別名稱配對已標註圖片，沿用側邊欄的訓練／驗證比例；至少需要 2 類，每類至少 2 張不同圖片。CSV 中的相對路徑必須對應原圖片目錄，缺圖或有歧義的配對會拒絕匯入。標註用於訓練，檢測時選擇訓練好的模型即可。物件偵測下載 YOLO TXT，保留原圖片相對路徑與同名檔案；正常／異常下載品質標籤 CSV。三種模式皆只匯出已完成的標註，不包含圖片。

標註記錄保存於 `data/inspectflow.sqlite` 的 `label_datasets` 與 `label_images`，圖片保存於 `data/labeling/<資料集 ID>/<圖片 ID>.png`。下載時才產生 TXT／CSV／ZIP，不另外保存一份匯出檔；如有設定 `INSPECTFLOW_DATA`，以上路徑改以該資料根目錄為準。

### 上傳限制與保存位置

物件偵測資料夾匯入目前限制為：圖片與標註各最多 10,000 個檔案、總計 256 MiB；單張圖片最多 12 MiB／1,600 萬像素；單個標註 TXT 最多 1 MiB；JSON 最多 2 MiB。其他匯入入口可能有不同限制，以介面與 API 驗證為準。

一般圖片先在瀏覽器檢查；部分格式的驗證會暫時送到後端解碼。正式匯入後，資料保存在後端的資料目錄。預設目錄為 `data/`，可透過 `INSPECTFLOW_DATA` 改變。

## 影像處理與資料擴增

前處理包含 ROI 裁切、模板平移定位、亮度／對比調整、高斯降噪、灰階、CLAHE 與縮放。訓練與檢測應維持相容的前處理條件。

資料擴增節點的**隨機套用比例預設皆為 15%**，可各自調整。

| 擴增 | 用途 |
|---|---|
| 翻轉 | 增加方向變化 |
| 旋轉 | 增加 90°、180°、270° 的方向變化 |
| 亮度／對比 | 模擬照明差異 |
| HSV | 調整色相、飽和度與亮度 |
| Mosaic | 組合多張圖片，增加物件尺度與場景變化 |
| MixUp | 混合樣本內容 |
| CutMix | 以另一張圖片區塊替換局部內容 |

可用方法與執行模式由節點設定及後端驗證限制。YOLO 原生擴增適用於偵測訓練，會同步處理框標註。分類資料也需評估擴增後是否仍保留原類別語意，例如方向本身就是分類依據時，不宜任意翻轉。

Agent 以直接對話的語氣說明建議，預設不加入資料擴增。資訊不足時會提出最多 3 個檢測條件問題，可點選選項或補充文字，再按「送出回答」；同一段對話會保留先前問題、回答與流程建議供後續評估，聊天紀錄可捲動查看；按「新的對話」會清空目前視窗並開始新的上下文。頁面重新整理後不會自動還原聊天視窗。在條件未確認或回答「還不確定」時，先建立不擴增的基準，也可直接套用此基準流程。只有具體需求支持、變換不改變標籤且通過方法限制時，才提出擴增節點與逐項理由。方向／極性、色差、細微刮傷、固定數量或布局檢查等任務需特別保守；YOLO 也不會自動套用 Mosaic、MixUp 或 CutMix。這些檢查只能約束建議，仍須以獨立資料比較效果，無法保證提升準確率。

15% 代表每個節點獨立隨機套用的機率，不保證剛好有 15% 圖片被選中；多個節點可能作用於同一張圖片。擴增只用於訓練資料，不套用到驗證、校準或檢測資料。離線擴增與 YOLO 訓練期間擴增的圖片數計算方式不同。

## 系統架構

```mermaid
flowchart TB
    Browser[瀏覽器：流程建置 / Label / Agent]
    Proxy[Caddy：選用 HTTPS 入口]
    Frontend[React / TypeScript / Vinext]
    API[FastAPI：資料驗證、流程、工作與版本]
    Queue[背景工作與訓練子程序]
    Models[PatchCore / EfficientNet V2-S / YOLO]
    DB[(SQLite：專案、工作、版本)]
    Disk[(伺服器磁碟：圖片、標註、權重、輸出)]
    Gemini[Google Gemini API]
    Browser --> Proxy
    Proxy -->|頁面| Frontend
    Proxy -->|/api/*| API
    Frontend -->|開發環境 API 代理| API
    API --> Queue --> Models
    API --> DB
    API --> Disk
    Models --> Disk
    API -. 使用者送出 Agent 需求與參考圖片 .-> Gemini
```

- **前端**：React、TypeScript、Vinext、React Flow 與 Tailwind CSS，提供節點畫布和操作介面。
- **後端**：FastAPI 負責資料匯入、流程契約、模型執行、工作狀態與版本持久化。
- **模型**：PyTorch／Torchvision 與 Ultralytics 在後端執行；監督式訓練使用獨立子程序。
- **保存**：SQLite 保存結構化紀錄，檔案系統保存圖片、模型與工作輸出。
- **HTTPS**：正式部署可使用 Caddy；大型 API 上傳直接代理至 FastAPI，避免經過前端 rewrite 的逾時限制。

### GPU 與工作管理

訓練可自動選擇可見範圍內沒有計算程序、使用率為 0% 的 NVIDIA GPU，並遵守 `CUDA_VISIBLE_DEVICES` 限制。沒有空閒 GPU 時會明確回報，可手動選 CPU。分類／偵測訓練子程序固定使用選定的實體 GPU，子程序內顯示為 CUDA 裝置 0。

系統提供工作進度、取消與重新啟動後的狀態處理；目前不是多租戶訓練叢集或跨程序 GPU 資源預約器。

## 快速開始

### 環境需求

- Python 3.12。
- Node.js 22.13.0 以上與 npm。
- 足夠的磁碟空間保存套件、資料集、權重與訓練輸出。
- 模型功能需要 PyTorch／Torchvision；YOLO 另需 Ultralytics。CUDA 套件須與主機驅動相容。

以下為 Linux／macOS shell 指令，在專案根目錄執行：

```sh
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements.txt
npm ci
# 保留已存在的設定。
if [ ! -f .env ]; then cp .env.example .env; fi
```

安裝模型依賴並準備預訓練權重：

```sh
python -m pip install -r requirements-model.txt
python -m pip install -r requirements-supervised.txt
python scripts/setup_models.py --all
```

模型準備腳本需要網路，將權重放入本機 `models/` 並協助設定路徑。也可使用 `--patchcore` 或 `--supervised` 只準備需要的模型。僅載入可信任來源的權重；未安裝模型依賴時，基礎介面不代表已能執行模型工作。

啟動開發環境：

```sh
python scripts/launch.py --no-browser
```

瀏覽器開啟 **http://127.0.0.1:5173**。啟動器會載入 `.env` 並管理前後端；停止前景程序可使用 `Ctrl+C`。已有 HTTPS 正式部署的機器請使用下方管理腳本，避免同時啟動第二組服務。

### 正式部署

```sh
source .venv312/bin/activate
python -m pip install -r requirements-deploy.txt
./scripts/deploy.sh
./scripts/service.sh status
```

常用管理指令：

```sh
./scripts/start.sh
./scripts/stop.sh
./scripts/service.sh restart
./scripts/service.sh logs
```

有進行中的工作時，管理腳本可能阻止停止或重啟；只有確定要中斷工作時才加 `--force`。HTTPS、網路設定與問題排查請見[部署與執行指南](部署與執行指南.md)。

### 主要設定

實際值放在未追蹤的 `.env`；可提交的範本是 [.env.example](.env.example)。

| 變數 | 用途 |
|---|---|
| `INSPECTFLOW_DATA` | 後端資料保存根目錄，預設 `data/` |
| `PATCHCORE_MODEL_PATH` | PatchCore 特徵抽取模型權重 |
| `CLASSIFIER_MODEL_PATH` | 分類模型權重 |
| `DETECTOR_MODEL_PATH` | 偵測模型權重 |
| `CUDA_VISIBLE_DEVICES` | 限制程序可使用的 GPU |
| `INSPECTFLOW_HOST` | 前端監聽介面，預設使用本機回環位址 |
| `INSPECTFLOW_ALLOWED_ORIGINS` | 允許存取的瀏覽器來源 |
| `INSPECTFLOW_PUBLIC_URL` | 正式公開網址；Caddy 從此讀取站台入口 |
| `VINEXT_TRUSTED_HOSTS` | 前端信任的代理主機名稱 |
| `INSPECTFLOW_CADDY_BINARY`／`INSPECTFLOW_CADDY_CONFIG` | 選用 Caddy 執行檔與設定路徑 |
| `GEMINI_API_KEY` | 選用 Agent 的伺服器端金鑰 |

## 資料與存取邊界

**目前是共用工作站，沒有完整的使用者登入、角色權限或租戶資料隔離。** 多人連入同一後端會操作同一份工作站資料。Origin／Host 檢查不等於使用者身分驗證；對外提供服務前應透過可信任網路或具身分驗證的入口控制存取。

圖片、標註、SQLite、模型與日誌都應視為部署資料。部分刪除採軟刪除，介面移除不代表磁碟空間立即釋放；目前沒有完整的自動保留期限或每人容量配額。請另行安排磁碟監控、備份及清理策略。

一般模型訓練和檢測不需要把圖片送到外部 AI 服務。使用 Agent 時，需求文字、先前需求與問答內容、附加參考圖片會送至 Google Gemini API；請依資料使用要求決定是否啟用。聊天流程建議由使用者套用；Application 的自訂節點 Agent 另會生成可修改的 Python，先在隔離 worker 執行測試，保存並加入流程後才用於檢測。

## 專案結構

```text
app/                 頁面、版面與全域樣式
components/          流程畫布、資料匯入、訓練、檢測與 UI 元件
lib/、hooks/         前端型別、規則與共用邏輯
backend/             API、資料契約、影像處理、模型及背景工作
scripts/             啟動、部署與模型準備
tests/              Python 與前端邏輯測試
deploy/             HTTPS 代理設定
docs/               技術文件與歷史規劃
models/             本機模型權重，不應提交
data/               執行資料、資料庫及日誌，不應提交
```

## 驗證與開發

```sh
source .venv312/bin/activate
python -m pytest -q
npx tsc --noEmit
npm run lint
npm run build
```

部分測試需要選用模型依賴、Caddy 或實際權重，未具備時可能略過。合成圖片與 mock 測試驗證程式行為，不能證明真實產線準確率。部署前仍應以獨立資料驗證漏檢、誤檢、定位品質、速度與資源使用，並手動確認上傳、校準及檢測介面。
