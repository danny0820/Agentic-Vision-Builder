# Agentic Vision Builder

中文：AI Agent 驅動之無程式碼視覺檢測建置系統

英文：Agentic Vision Builder

**本機視覺檢測工作站｜V0.4｜文件更新：2026-09-14**

Agentic Vision Builder 將圖片準備、流程編輯、模型訓練、品質規則校準與版本化檢測整合在同一個工作站。使用者可選擇 **PatchCore 異常檢測、影像分類、物件偵測**，在 **Train（訓練）／Inference（檢測）**之間切換，並逐節點查看實際輸出。

系統另提供獨立 **Label 標註工作區**與 **Agent 流程規劃工作區**。圖片訓練與檢測在本機執行；使用 Agent 時，需求文字及當次附加的參考圖片會送至系統預設的 Google Gemini API。

- [詳細系統介紹報告](系統介紹報告.md)：架構、演算法、資料生命週期、API、驗證與限制。
- [部署與執行指南](部署與執行指南.md)：其他設備連線網址、主機正式部署、背景啟停及第 3 張 GPU 限制。

本設備正式入口：**https://140.113.164.135/**，使用 Let's Encrypt IP 憑證與 Caddy 自動續期。日常啟動使用 `./scripts/start.sh`，重新部署使用 `./scripts/deploy.sh`，停止使用 `./scripts/stop.sh`；以下未帶 `--production` 的命令適用於未啟用 Caddy 的開發環境。
- [環境變數範本](.env.example)：模型路徑及選用的 Agent 設定。
- [歷史規劃](docs/planning/)：設計沿革；現行行為以程式碼、本 README 與系統介紹報告為準。

> V0.4 的異常檢測已改為 PatchCore。舊 [專案說明](專案說明.md) 與部分早期檢查文件描述 V0.2／DINOv3，保留作為歷史資料，不適用於目前操作。

## 主要功能

| 工作區／功能 | 目前可用內容 |
|---|---|
| 流程建置 | 節點與連線編輯、方法預建流程、Train／Inference 草稿、接線驗證、逐節點執行及輸出預覽 |
| PatchCore | 以正常圖片建立 Memory Bank，人工校準整圖與區域門檻，保存版本後檢測新圖片 |
| 影像分類 | 從分類子資料夾或外部 JSON 資料集微調 EfficientNet V2-S，或匯入已訓練模型，輸出類別與信心 |
| 物件偵測 | 從外部 JSON 框資料訓練或匯入模型，依類別、信心與數量規則判定 |
| 影像處理 | 固定 ROI、模板平移定位、亮度／對比、高斯降噪、灰階、CLAHE、完整 ROI 縮放 |
| 版本管理 | 保存模型產物、校準與檢測版本；檢測使用版本固定的流程和規則 |
| Label | 獨立資料集、物件框或正常／異常標註、圖片／資料夾／ZIP 匯入及已標註資料匯出 |
| Agent | 依文字及參考圖片產生既有節點組成的訓練／檢測流程，預覽後手動套用 |
| 本機保存 | SQLite 專案、工作與版本紀錄，磁碟圖片、模型產物及中間輸出 |

流程目前是一條受型態與順序約束的影像路徑；PatchCore 檢測另外接入 Memory Bank 資源。畫布不代表已支援任意分支圖。

## 環境需求

| 項目 | 需求與說明 |
|---|---|
| Python | 建議 3.12，啟動器要求至少 3.12；使用專案虛擬環境 |
| Node.js | 22.13.0 以上，使用 npm 與專案的 `package-lock.json` |
| 模型執行 | PyTorch／Torchvision；EfficientNet V2-S 使用 Torchvision，YOLO26 偵測與舊 YOLO 模型需要 Ultralytics |
| GPU | Train 預設 CUDA；無 GPU 時明確報錯，可手動選 CPU。PatchCore 可選 auto／CPU／CUDA／MPS，分類與偵測訓練目前限 CPU 或 CUDA GPU 0 |
| 儲存 | 須容納套件、權重、來源快照、Memory Bank 與工作輸出；容量依圖片數與輸入尺寸而變 |
| 連線 | 安裝套件與下載權重需要網路；模型準備完成後，本機流程不需要 Agent API |

## 首次安裝

### 1. 建立環境與安裝基礎依賴

在專案根目錄執行。

Linux／macOS：

```sh
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements.txt
npm ci
# 只在尚無設定時建立 .env。
if [ ! -f .env ]; then cp .env.example .env; fi
```

Windows 命令提示字元（CMD）：

```bat
py -3.12 -m venv .venv312
.venv312\Scripts\activate.bat
python -m pip install -r requirements.txt
npm ci
if not exist .env copy .env.example .env
```

### 2. 安裝模型依賴

**Linux／NVIDIA V100：先執行以下命令，再執行共通安裝。** 本機已驗證的組合為 PyTorch `2.14.0+cu126` 與 Torchvision `0.29.0+cu126`。

```sh
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
```

共通安裝：

```sh
python -m pip install -r requirements-model.txt -r requirements-supervised.txt
python -m pip check
```

其他 GPU 需使用符合硬體的 PyTorch 安裝包。安裝 CUDA 套件不會自動將所有工作改用 GPU；請在訓練節點的「運算裝置」選擇裝置。

### 3. 準備本機模型

```sh
python scripts/setup_models.py --all
```

也可只準備特定方法：

```sh
python scripts/setup_models.py --patchcore
python scripts/setup_models.py --supervised
```

安裝工具會：

- 將官方 WideResNet50-2 ImageNet V1 與／或 EfficientNet V2-S ImageNet V1、YOLO26n detect 權重放入 `models/`。
- 檢查 PatchCore 與 EfficientNet 權重的官方 SHA-256 前綴，將來源及完整雜湊記錄至 `models/sources.json`。
- 重用已存在的檔案，填入 `.env` 缺少或空白的模型路徑，保留非空設定。

分類／偵測預訓練模型使用通用 ImageNet／COCO 類別，沒有針對你的工件瑕疵訓練。PatchCore 的 ImageNet 骨幹仍需搭配自己的正常圖片建庫。

### 4. 啟動

```sh
python scripts/launch.py
```

開啟 **http://127.0.0.1:5173/**。啟動器讀取 `.env`，啟動前端與後端，並嘗試開啟瀏覽器。保留終端機；按 `Ctrl+C` 停止該啟動器啟動的服務。

Linux 無桌面環境：

```sh
python scripts/launch.py --no-browser
```

使用 VS Code Remote SSH 時，將遠端 **5173** 連接埠轉送至本機。前端已代理 `/api`，不必另外開放 8000。

Windows 可使用 `start-inspectflow.cmd`；macOS 可使用 `啟動InspectFlow.command`。本次環境驗證在 Linux 執行，未重新驗證這兩個平台的雙擊啟動器。

## 日後啟動與更新

本設備 Linux 正式服務可直接呼叫以下腳本，不需手動啟用虛擬環境：

```sh
cd /data/Danny/AIAD_system
./scripts/deploy.sh           # 更新程式後：停止、檢查、重新建置並背景啟動
./scripts/start.sh            # 啟動現有建置；已啟動時不會重複啟動
./scripts/stop.sh             # 停止前端、後端與 HTTPS
./scripts/service.sh restart  # 僅重啟，適用後端或 .env 修改
./scripts/service.sh status   # 查詢程序與 HTTPS 健康狀態
./scripts/service.sh logs     # 持續查看日誌；Ctrl+C 只離開日誌
```

前端修改需重新部署；後端、`.env` 或 Caddy 設定修改需重啟；僅修改 Markdown 不需重啟。不確定更新範圍時可執行 `deploy.sh`。部署會短暫停止服務。

依賴清單有更新時使用 `./scripts/deploy.sh --install-deps`，更新基礎 Python 與 npm 依賴；模型依賴及權重需另行依安裝章節處理。管理腳本使用 `requirements-deploy.txt`，目前設備已安裝。腳本不會自動拉取 Git 程式碼或覆寫本機修改；更新前請保存程式修改並備份 `.env`、`models/`、`data/` 與外部資料集。

有執行中或排隊工作時，停止、重啟及部署會拒絕中斷；確定要中斷可加 `--force`。重新建置失敗時會恢復舊前端建置並保持停止，但不會回復原始碼與依賴。完整流程、日誌位置及排錯見[部署與執行指南](部署與執行指南.md)。

開發環境仍可啟用虛擬環境後使用 `python scripts/launch.py --no-browser`；上述正式管理腳本適用 Linux。從 DINOv3 舊版升級時，需要 `PATCHCORE_MODEL_PATH`；舊草稿轉換後需重新訓練與校準。

分類預設使用 TorchVision EfficientNet V2-S（ImageNet-1K V1），偵測預設使用 YOLO26n。分類微調保留完整 ROI 縮放並加上 ImageNet mean/std 正規化，使用驗證 Top-1 accuracy 選擇最佳 epoch；輸出 `data/<專案ID>/<工作ID>/artifact/model.pt`，內含架構、state_dict、類別、尺寸與前處理版本，旁邊的 `artifact.json` 保存指標與來源。舊 YOLO 分類／偵測產物仍可讀取。

官方來源：[EfficientNet V2-S](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_v2_s.html)、[YOLO26](https://docs.ultralytics.com/models/yolo26/)。

## 本機設定

模型已另外搬入時，可依 `.env.example` 設定；相對路徑以啟動器切換後的專案根目錄為基準。

```dotenv
PATCHCORE_MODEL_PATH=models/wide_resnet50_2-95faca4d.pth
CLASSIFIER_MODEL_PATH=models/efficientnet_v2_s-dd5fe13b.pth
DETECTOR_MODEL_PATH=models/yolo26n.pt
```

| 變數 | 用途 |
|---|---|
| `PATCHCORE_MODEL_PATH` | 可信任的 WideResNet50-2 ImageNet state_dict |
| `CLASSIFIER_MODEL_PATH` | 本機 Ultralytics classify 起始權重 |
| `DETECTOR_MODEL_PATH` | 本機 Ultralytics detect 起始權重 |
| `INSPECTFLOW_DATA` | 選用的執行資料目錄；預設為專案內 `data/` |
| `CUDA_VISIBLE_DEVICES`、`CUDA_DEVICE_ORDER` | 限制後端及訓練子程序可用的 GPU；本機已指定第 3 張卡的 UUID，程序內對應 `cuda:0` |
| `INSPECTFLOW_HOST` | 內部前端監聽介面；HTTPS 部署為 `127.0.0.1`，外部由 Caddy 443 接入 |
| `INSPECTFLOW_ALLOWED_ORIGINS` | 允許瀏覽器操作的系統網址，以逗號分隔；本機為 `https://140.113.164.135` |
| `INSPECTFLOW_PUBLIC_URL` | 正式操作網址與 HTTPS 就緒檢查位址，本機為 `https://140.113.164.135` |
| `INSPECTFLOW_CADDY_BINARY`、`INSPECTFLOW_CADDY_CONFIG` | Caddy 執行檔與設定檔；設定後由啟動器同步管理 HTTPS 代理 |
| `VINEXT_TRUSTED_HOSTS` | 允許 Caddy 傳入的 Host；本機為 `140.113.164.135`，讓前端辨認 HTTPS |
| `GEMINI_API_KEY` | 由管理員提供的 Gemini 金鑰；模型由系統固定，使用者無需設定 |
| `OLLAMA_MODEL`、`OLLAMA_URL` | 舊 `/plan` 相容 API 使用；現行 Agent 頁面不使用此介面 |

Agent 頁面不提供供應商、模型或金鑰設定，設定 API 也不接受寫入。Windows 後端可使用目前使用者的 DPAPI 加密金鑰；新部署由管理員透過 `GEMINI_API_KEY` 提供。若將金鑰寫入 `.env`，它仍是本機明文設定；不要提交金鑰、權重與資料集。

若分開啟動前後端，需自行匯出模型與 Agent 環境變數；直接執行 uvicorn 不會套用啟動器的 `.env` 讀取邏輯：

```sh
# 終端機一，先啟用虛擬環境及匯出需要的變數。
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
# 終端機二。
npm run dev
```

本機正式部署先執行 `npm run build:local`，再以 `python scripts/launch.py --production --no-browser` 啟動整套服務。日常開發仍使用原本不帶 `--production` 的啟動命令。`npm run build`／`npm start` 保留 Cloudflare／Wrangler 路徑，不會代替 FastAPI；兩種建置共用 `dist/`，正式本機部署前須以 `build:local` 產生最後建置。背景執行與 GPU 設定見[部署與執行指南](部署與執行指南.md)。

## 第一個 PatchCore 檢測流程

1. 在「流程建置」新增專案，選擇「異常檢測」與「訓練」。
2. 在「訓練資料」上傳正常工件圖片。該節點的訓練圖片全數參與建庫；應排除瑕疵、不同工件及不一致的取像條件。
3. 設定 ROI、輸入尺寸與選用的影像處理。只有加入模板定位時，才需定位基準圖與模板框；PatchCore 本身不要求單張 Golden。
4. 在「PatchCore 建庫」設定模型、裝置、Coreset 比例等參數，按「開始建立 Memory Bank」。
5. 在「驗證與校準」的品質規則區上傳另外準備的校準圖片，執行校準。不要使用建庫圖片或相同工件群組。
6. 查看原圖、熱圖、判定疊圖與分數散點圖，調整整圖門檻、區域門檻及最小區域面積，保存校準與品質規則。
7. 輸入名稱並保存檢測版本。訓練完成產生的「模型產物」尚不等於可直接使用的「檢測版本」。
8. 切換「檢測」，選用該版本，上傳獨立待測圖片，執行單張或批次檢測。

PatchCore 分數是最近鄰**平方 L2 距離**，可大於 1，不是瑕疵機率。整圖分數大於整圖門檻才判 `NG`；區域門檻與面積只控制異常位置顯示，不能將整圖 `NG` 改判 `OK`。

修改草稿不會覆寫已保存版本。更動 ROI、影像處理或模型後，要以新產物重新校準並保存版本。

## 分類與偵測

| 方法 | 訓練來源 | 輸出與品質規則 |
|---|---|---|
| 影像分類 | 上傳分類資料夾並依比例切分，或提供含類別及 train／validation 分組的 JSON；至少兩類，且每類在兩個分組都有樣本 | 整張 ROI 類別與信心；低信心為 `UNKNOWN`，其餘依合格類別清單判 OK／NG |
| 物件偵測 | 外部 JSON，含每張圖片的物件框、類別及分組；無物件圖片明確使用空框陣列 | 物件位置與信心；依類別及信心篩選後，判斷是否存在瑕疵或總數是否符合要求 |

兩者均可在訓練面板匯入可信任的已訓練 `.pt`，通過模型與圖片試跑後再保存版本。關閉品質判定時輸出 `UNSCORED`。偵測預期數量為 `-1` 時，有保留框即 `NG`；非負值時，保留框總數恰好相符才為 `OK`。

影像分類在「訓練資料」節點選擇「上傳分類資料夾」，選取以下結構的根目錄：

```text
資料集/
  正常/
    001.jpg
    002.jpg
  刮傷/
    003.jpg
    004.jpg
```

每個含有圖片的直接子資料夾是一個類別，資料夾名稱就是類別名稱；更深層的批次子資料夾仍歸屬第一層類別。空資料夾、隱藏檔與非圖片檔不計入。至少需要 2 類，每類至少 2 張不同圖片；重複圖片會被拒絕。支援 PNG、JPEG、WebP、BMP、TIFF，單張上限 12 MB，單次最多 10000 張、256 MB。

側邊欄可設定訓練集比例（5%–95%，預設 80%），其餘為驗證集。每類分別隨機切分、四捨五入，兩邊至少各保留 1 張；表格顯示實際張數。切分依訓練設定中的隨機種子固定，保存流程後可恢復資料集與比例。驗證集用於挑選訓練 checkpoint，並非獨立的最終測試集。需要設定 ROI／定位時，可在框選視窗直接上傳框選用圖片，訓練仍使用匯入的資料集。

既有 JSON 可在「進階：使用既有 JSON 資料集」選擇 JSON 檔案，再按「匯入 JSON 資料集」。若 JSON 使用相對圖片路徑，請一併選取 JSON 所在的圖片資料夾；若使用工作站上的絕對路徑，只需選 JSON。偵測訓練的資料集也使用相同選檔操作。JSON 使用檔案原有的分組，不套用上述比例；JSON 檔案上限 2 MB，整批圖片最多 10000 張、256 MB。分類 JSON 格式：

```json
{
  "samples": [
    {"image_path": "train/normal/a.png", "split": "train", "target": {"classification_label": "normal"}},
    {"image_path": "train/scratch/b.png", "split": "train", "target": {"classification_label": "scratch"}},
    {"image_path": "val/normal/c.png", "split": "validation", "target": {"classification_label": "normal"}},
    {"image_path": "val/scratch/d.png", "split": "validation", "target": {"classification_label": "scratch"}}
  ]
}
```

偵測樣本的 `target` 格式：

```json
{"boxes": [{"label": "scratch", "x": 0.2, "y": 0.3, "w": 0.1, "h": 0.2}]}
```

`x`、`y` 為原圖左上角比例，`w`、`h` 為原圖寬高比例；這與 YOLO 匯出檔的中心座標不同。相對圖片路徑以 JSON 所在目錄為基準。可選填 `group_id` 防止同工件跨分組；重複影像會被拒絕。詳細資料契約見 [系統介紹報告](系統介紹報告.md)。

### 訓練資料擴增

分類與 YOLO 流程可從節點庫的「資料擴增（分類／YOLO）」加入以下可選節點，接在模型前處理之後、模型訓練之前：

| 節點 | 設定 |
|---|---|
| 翻轉擴增 | 水平、垂直或雙向翻轉 |
| 旋轉擴增 | 順時針 90°、180° 或 270°，完整保留圖片 |
| 亮度／對比擴增 | 隨機亮度偏移與對比倍率範圍 |

所有擴增節點都有「隨機套用圖片比例（%）」欄位，可設定 0–100%。例如 30% 代表每張訓練圖片獨立有 30% 機率套用該節點，各節點獨立抽樣；實際張數不保證恰好等於百分比。0% 關閉，100% 每張都嘗試套用。所有新建資料擴增節點的套用比例預設 15%，已保存的自訂比例保持不變。

擴增只在完整訓練時執行：保留原始訓練圖片，每張最多新增一張依節點連線順序組合的擴增副本。YOLO 物件框會同步翻轉／旋轉，類別標籤保持不變。擴增圖若與原始資料（含驗證集）或已產生副本重複，會跳過；實際新增張數記錄在訓練產物的 dataset.augmentation。驗證、校準與檢測圖片不會擴增，沒有加入擴增節點時沿用原本行為。相同資料、節點設定及隨機種子會產生相同副本。

#### YOLO 訓練時擴增

物件偵測流程另可加入「YOLO 訓練時擴增」節點，放在上述固定副本擴增之後、YOLO 訓練之前：

| 節點 | 用途 | 加入時的初始設定 |
|---|---|---|
| Mosaic 四圖拼接 | 隨機拼接四張訓練圖片並同步縮放、裁切框 | 套用比例 15% |
| MixUp 影像混合 | 隨機加權混合兩張訓練圖，保留雙方標註 | 套用比例 15% |
| CutMix 區域混合 | 將另一張圖的矩形區域貼入，同步篩選與裁切框 | 套用比例 15% |
| HSV 色彩擴增 | 擾動色相、飽和度、明度 | 套用比例 15%；強度 0.015／0.4／0.2 |

這四種由 Ultralytics 在每輪訓練隨機套用，不增加固定圖片張數。Mosaic／MixUp／CutMix／HSV 的套用比例均可設 0–100%；HSV 三個強度另可各自設 0–1。HSV 的套用比例控制有多少圖片會做色彩變換，與變換強度分開。原始來源僅限訓練集，驗證與檢測不使用擴增。CutMix 找不到合適區域時會跳過，因此設定機率並不保證每次都產生混合圖。

YOLO 依其內建順序組合這些擴增，不依畫布上四個節點的排列改變演算法順序；目前不在最後幾輪自動關閉混合擴增（`close_mosaic=0`）。訓練產物的 `dataset.augmentation.yolo_training` 保存實際設定。沒有加入這些節點時均關閉；舊版 Ultralytics 若缺少已啟用的參數，會明確報錯。本機已以 Ultralytics 8.4.150 驗證。

更多演算法說明見 [Ultralytics 官方擴增指南](https://docs.ultralytics.com/guides/yolo-data-augmentation/)。

## Label 與 Agent

### Label：獨立標註資料集

不必先建立檢測專案。建立資料集後，可選「物件偵測」或「正常／異常」，上傳圖片、資料夾或 ZIP，完成標註後下載。

- 偵測匯出圖片、YOLO 框、類別清單、`data.yaml` 及 manifest；已確認無物件的圖片輸出空標籤。
- 正常／異常依 `normal/`、`anomaly/` 資料夾匯出。
- 只匯出已確認標註的圖片；ZIP 內原有標註不會自動套用。
- Label 不自動切分 train／validation，也不會自動轉成流程訓練 JSON 或啟動訓練。

### Agent：產生可檢查的流程建議

Agent 固定使用 [Gemini 3.5 Flash](https://ai.google.dev/gemini-api/docs/generate-content/whats-new-gemini-3.5)，不採用舊設定中的供應商或模型覆寫。使用者直接描述需求，可附最多 4 張參考圖片，每張最多 8 MiB，預覽後套用流程即可。金鑰僅由後端使用，不會回傳給前端或寫入專案匯出。

Agent 產生兩套流程及資料準備事項，經後端 schema 與接線驗證後供使用者預覽、修改需求與套用。它只組合已支援的節點，不執行系統命令、不修改原始碼，也不自動訓練或保存檢測版本。無效回覆最多修正一次，失敗會明確回報。

套用至既有專案會替換所選方法的 Train／Inference 流程，清除該方法目前的校準與啟用版本；其他方法、圖片、已保存版本及歷史工作保留。

## 專案結構

```text
AIAD_system/
├── app/                       主頁、版面與全域樣式
├── components/                流程、訓練、校準、Label、Agent 與共用 UI
├── lib/                       前端契約、節點規則與圖片選取邏輯
├── hooks/                     共用 React hooks
├── backend/                   FastAPI、流程契約、訓練／推論、標註、Agent
├── scripts/                   啟動器、模型安裝與模型 smoke checks
├── tests/                     Python、前端邏輯與瀏覽器回歸檢查
├── docs/                      設計與歷史規劃
├── public/                    靜態資源
├── requirements*.txt          基礎／模型／監督式模型依賴
├── .env.example               本機設定範本
├── README.md                  安裝與操作入口
├── 系統介紹報告.md             詳細系統介紹與技術說明
├── models/                    本機權重，Git 忽略
└── data/                      SQLite、圖片與工作產物，Git 忽略
```

不要只備份 SQLite：工作紀錄會引用圖片、模型產物與外部訓練來源。請在服務停止後，一併保存資料目錄、權重、外部來源與設定。

## 驗證

基礎與前端檢查：

```sh
python -m pytest -q
npx tsc --noEmit
npm run lint
npm run build
python -m pip check
```

模型與完整訓練生命週期（使用暫存資料）：

```sh
python scripts/smoke_patchcore.py --model-path models/wide_resnet50_2-95faca4d.pth --size 256
python -m scripts.smoke_models
# 可選：使用一張自己的本機照片測試 adapter。
python -m scripts.smoke_models --image /完整路徑/photo.png
```

Linux／macOS 的完整測試開關：

```sh
INSPECTFLOW_RUN_TRAINING_SMOKE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -m pytest -q -rs
```

Windows CMD：先執行 `set INSPECTFLOW_RUN_TRAINING_SMOKE=1`，再執行 `python -m pytest -q -rs`。此開關會實際執行分類／偵測一個 epoch 及 PatchCore 建庫等較重測試，不代表生產模型已充分訓練。

前端邏輯檢查（Linux／macOS；瀏覽器 fixture 另行執行）：

```sh
for test in tests/*.mjs tests/*.cjs; do
  case "$test" in *-browser.mjs) continue ;; esac
  node "$test" || exit 1
done
```

最近一次驗證紀錄為 **2026-09-13**，以 `11d89b0` 加本機 Linux 程序回收修正為基準：

| 項目 | 結果 |
|---|---|
| 開啟真實訓練的完整 pytest | 330 通過、1 跳過；跳過項目為 Windows DPAPI |
| TypeScript／lint／正式建置 | 通過；建置仍有 bundle 大小與路由分類提示 |
| 前端邏輯檢查 | 通過 |
| 模型 | PatchCore 建庫、保存／重載、分類與偵測真實推論通過；PatchCore CUDA 載入通過 |
| 瀏覽器 | 新版建立專案、上傳圖片、PatchCore 建庫及 Label／Agent 頁面切換通過 |
| Python 相依性 | `pip check` 通過；測試仍有第三方套件棄用警告 |
| npm 安全稽核 | 仍有 4 項 high，位於 Cloudflare／Wrangler 相關相依鏈，尚未修正 |
| 外部 Agent 實際連線 | 2026-09-14 已用後端加密金鑰完成 Gemini 文字加合成圖片的流程建議、接線驗證與隔離專案套用；自動化測試使用模擬回應 |

以上驗證確認程式與資料流可執行，不構成工業瑕疵召回率、誤報率或準確率證據。

## 常見問題

| 現象 | 檢查方式 |
|---|---|
| pull 後仍看到舊 API 或找不到新功能 | 停止原啟動器並重啟；確認工作目錄及虛擬環境正確 |
| 找不到 PatchCore／分類／偵測模型 | 檢查 `.env` 路徑、模型檔與套件，執行 `setup_models.py --all` 後重啟 |
| V100 無法執行 CUDA | 檢查是否安裝本機已驗證的 `cu126` 版本，並確認選定的運算裝置 |
| Inference 沒有可用版本 | 先完成產物、必要校準與保存版本；來源遺失或權重變更也會使版本失效 |
| 校準／待測圖片被拒絕 | 檢查是否與建庫、訓練、validation 或校準來源重複／群組重疊 |
| Label 匯出後不能直接訓練 | 另行準備 train／validation 分組與外部 JSON；Label 與流程資料分離 |
| Gemini 服務尚未就緒 | 由管理員檢查後端加密金鑰或 `GEMINI_API_KEY`；使用者不需輸入 API 設定 |
| 連接埠已被占用 | 查看原啟動器與程序；啟動器不會自動終止不相關的連接埠使用者 |

## 目前限制

目前為共用資料的工作站，本設備已開放 `https://140.113.164.135/` 供可連達此主機的其他設備使用，Caddy 管理 IP 憑證及自動續期。尚無個別使用者帳號、多人權限、自訂網域、相機／PLC 串接、旋轉／縮放／透視定位、SAM、自動標註、任意流程分支或多 GPU 訓練排程。重型工作同時只執行一個。

一般流程圖片沒有連接 Label 真值；畫面顯示的判定統計不等於準確率。正式效果仍需用獨立、有真值的工件資料驗證。YOLO 通用預訓練模型、合成圖片與一輪訓練測試都不能代替這項驗證。

系統只應載入可信任的權重。預訓練模型及依賴套件各有授權，權重不納入版本控制。更多實作細節與限制請參閱 [系統介紹報告](系統介紹報告.md)。


物件偵測訓練資料可在「訓練資料」節點分步匯入：先選圖片資料夾，再選 YOLO TXT 標註資料夾，依相對子路徑及同名檔案配對（例如 `images/batch/a.jpg` 對應 `labels/batch/a.txt`）。每行採 `class_id x_center y_center width height`，座標為 0–1；無物件圖片須提供同名空白 TXT。缺標註、額外標註、重複檔名、無效框及重複圖片會拒絕匯入。

確認區可填寫類別編號對應的名稱，標註資料夾根目錄的 `classes.txt` 可依每行順序自動帶入。已有 `train`／`val`（也接受 `valid`、`validation`）子資料夾時沿用分組；未分組時預設訓練 80%、驗證 20%，可在上傳前調整。切分保留兩側各類別的樣本，實際比例可能調整；無法保留類別時會要求自行分組。`test` 圖片不納入訓練。選取圖片與標註後會自動檢查格式及配對；有問題時開啟視窗，提供逐筆補檔、替換及從本次清單移除，不會刪除使用者電腦或既有資料集的檔案。一般圖片先在瀏覽器解碼檢查，TIFF 則送至伺服器暫時驗證而不保存。按「確認並上傳訓練資料集」後才正式儲存圖片與標註，成功後替換目前設定，失敗不影響既有資料集。既有 JSON 匯入保留在「其他格式」中。
