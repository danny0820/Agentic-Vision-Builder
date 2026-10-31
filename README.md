# Agentic Vision Builder

**AI Agent 驅動之無程式碼視覺檢測建置系統**

以自然語言、流程節點與參數表單，完成資料準備、模型訓練與視覺檢測應用。

Agentic Vision Builder（程式內部名稱 InspectFlow AI）是一套在瀏覽器操作、
由本機或自管伺服器執行的視覺檢測工作站。它把資料匯入與標註、流程設計、
模型訓練、校準、版本保存、批次推論及即時應用放在同一個系統中。目前支援
PatchCore 異常檢測、EfficientNet V2-M 影像分類與 YOLO 物件偵測
（預設初始權重為 YOLO26m）。

系統不會在模型缺失或格式錯誤時改用模擬結果。模型訓練與推論都在後端主機
執行，正式匯入的圖片、標註、SQLite 紀錄、模型與輸出也保存在該主機磁碟。

[快速開始](#快速開始) · [資料準備](#資料準備) ·
[完整系統介紹](docs/system-introduction.md) ·
[J.A.R.V.I.S. 操作架構](docs/agent-runtime.md) ·
[系統介紹圖像索引](docs/images/system-introduction/README.md) ·
[部署與執行指南](部署與執行指南.md) ·
[Windows 本機 GPU 工作站](docs/windows-local.md) ·
[2026-09-24 Windows 驗證紀錄](docs/windows-validation-2026-09-24.md) ·
[2026-09-22 驗證紀錄](docs/system-validation-2026-09-22.md)

## 適用方法

| 方法               | 適合的問題                       | 訓練資料                            | 主要輸出                                   |
| ------------------ | -------------------------------- | ----------------------------------- | ------------------------------------------ |
| PatchCore 異常檢測 | 正常外觀相對固定，缺陷樣本少     | 正常圖片，用於建立特徵 Memory Bank  | 正常／異常、異常分數、熱圖                 |
| 影像分類           | 判斷整張圖片或物件裁切屬於哪一類 | 依類別整理或由 Label 匯出的分類資料 | 類別與信心；低於門檻時顯示「低於信心門檻」 |
| 物件偵測           | 找出物件的位置、類別與數量       | 圖片及對應的 YOLO 框標註            | 偵測框、類別、信心與數量                   |

預訓練權重只是起點。PatchCore 仍須使用正常樣本建立 Memory Bank 並校準；
分類器與偵測器必須用符合實際場景的已審核資料訓練及獨立驗證。模型準備腳本
下載的通用 YOLO 權重只適合一般影像示範，不能視為工業缺陷模型。

## 四個工作區

### 流程建置

同一個節點畫布依用途切換三個模式：

- **訓練（Train）**：匯入訓練資料，串接前處理與資料擴增，建立 PatchCore Memory
  Bank 或訓練分類／偵測模型。
- **檢測（Inference）**：選擇已保存的模型版本，輸入新圖片，查看類別、偵測框、
  異常分數與熱圖。
- **應用（Application）**：自由組合已保存模型、檢測 ROI、追蹤、逐件裁切、分類
  分流、計數與隔離執行的自訂功能節點，再保存成 Real-time 可使用的流程。

畫布會驗證節點型態、必要輸入與順序。訓練資料在輸入資料節點準備一次，
後續訓練、校準與版本保存沿用該次工作產物；執行推論時再選擇已保存版本。
Application 節點庫提供碰線計數、跨線事件、產品去重計數與產品分類判斷四個
可修改的 Python 節點。分類分流與信心門檻可用表單設定，其他清單或群組參數
也可直接編輯。「碰線計數」在偵測框接觸有限線段時累計，同一追蹤產品只計一次；
「跨線事件」則判斷框中心穿越，再交由產品去重計數處理。現行 Application
支援線性偵測／分類鏈，未提供分支 DAG、PatchCore 即時節點或 PLC 控制。

### Label 標註

Label 是獨立的標註工作區，可匯入圖片、資料夾或 ZIP，並分別進行：

- 物件偵測框標註，匯出 YOLO TXT、類別列表、資料設定與清單。
- 影像分類標註，設定類別後快速保存並切換下一張，匯出 `labels.csv`。
- 正常／異常品質標註，匯出品質標籤 CSV。

三種標註彼此獨立，只匯出已完成的標註，不會把圖片重複包進輸出檔，也不會
把其他分類類別自動當成異常。

### J.A.R.V.I.S.（Agent）

「J.A.R.V.I.S.」分頁與其他頁面右下角的小視窗是同一個 Agent，由 Google Gemini
驅動，以多步工具呼叫直接操作工作站，每一步都走與按鈕相同的程式路徑。小視窗
縮小後收進頂端列的主題切換按鈕旁，不會遮住頁面上的按鈕。

| 類型                     | J.A.R.V.I.S. 直接執行                                                                                                  |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| 讀取（R0）               | 專案摘要、圖片清單、版本、結果分析、門檻試算、診斷、檢查接線                                                           |
| 畫面與草稿（R1）         | 切換頁面與訓練／檢測流程、套用整套訓練＋檢測流程配方、加入／移除節點、調參數、框 ROI、選圖片集、訓練設定、應用流程草稿 |
| 不留永久變更的運算（R2） | 用已保存版本檢測圖片、用已保存應用測試影片、應用流程試跑、停止自己啟動的工作                                           |

保存草稿、建立專案、上傳圖片、開始訓練、執行與保存校準、調整判定門檻或最低信心、
發布或選用版本、保存應用、開始即時檢測、建立資料集、保存標註、測試或保存自訂節點等
永久操作一律**交棒**：畫面會框出真正的按鈕並說明原因，由你親手按下（或按「略過」），
J.A.R.V.I.S. 收到結果後才繼續。交棒結果附上提示框顯示的操作名稱；保存校準或發布
版本時另附實際保存的門檻、最低信心與版本名稱，J.A.R.V.I.S. 回報時只引用這些值，
不會把自己的建議值說成已保存。刪除資料、啟動相機、登錄本機路徑與匯入外部模型不屬於
Agent 的能力；你自己開始的即時相機檢測也不會被 Agent 停止。

J.A.R.V.I.S. 只操作確定的內容；要看現場畫面或品質標準才能決定的值（ROI、檢測區域、
計數線、判定門檻、最低信心）不會自己填，而是交棒請你設定：模型流程的 ROI 會開啟節點
對話框讓你框選，應用節點會指向它的設定，你設定好按「完成」或套用設定後才繼續。
門檻與最低信心只由你調整：J.A.R.V.I.S. 用 `calibration.evaluate` 試算並說明取捨，
再交棒 `calibration.adjust` 請你親手設定並保存校準。標註也由你親手完成，
J.A.R.V.I.S. 只開啟資料集、切換圖片並指出操作位置，不提供標註建議。草稿已保存時，
J.A.R.V.I.S. 可直接切換訓練／檢測流程；有未保存草稿時改為交棒，切換前會先保存草稿。
訓練面板裡尚未保存的校準規則或尚未發布的版本名稱不在草稿內，會在切換流程或專案時
遺失，這時 J.A.R.V.I.S. 不切換，改請你先保存校準或發布版本；會切換流程或專案的交棒
在這些設定能保存時，也會先框出對應的保存按鈕，你保存後才指向原本的按鈕。你自己切換
流程、切換或新增專案、載入其他方法的預建流程時，若有這些未保存的設定，會先詢問是否放棄。

操作過程全部看得見：

- 對話時間軸：計畫清單、「我的判斷」（觀察 → 決定）、每個步驟與理由、失敗後
  的「修正」、等待工作的即時進度、提問與交棒卡片，以及最後的洞察與建議下一步。
- 操作列：顯示目前步驟、待辦進度與 token 用量，可「跟隨畫面」、暫停或停止。
  任務暫停、等你操作或等待工作時，只有操作列的按鈕接收點擊，操作列也會移到不遮住
  頁面按鈕的位置（上方、下方、側邊或縮成精簡列；都放不下時收進頂端列的狀態區）；
  任務結束的提示不攔截點擊。
- 虛擬游標與焦點框指出正在操作的位置；畫布上的新節點逐一出現並發光，參數變化
  顯示「前 → 後」標記。J.A.R.V.I.S. 的步驟自己取景；你在應用畫布手動加入節點時，
  空白畫布的第一個節點以原尺寸置中，之後的節點只在落到畫面外時平移到可見處。
- 開啟「跟隨畫面」且草稿已保存時，J.A.R.V.I.S. 開始圖片檢測後畫面會切到「檢測
  流程」，像你自己開始檢測一樣顯示進度並鎖定編輯到工作結束。關閉跟隨、草稿未保存
  或無法切換時不切換也不鎖定，進度只顯示在時間軸，完成後可再開啟結果。開始影片
  測試時，畫面同樣會切到「影片與即時檢測」顯示這個影片工作。
- 同一回合中有步驟失敗時，J.A.R.V.I.S. 排在後面的修改與交棒不會執行，看過失敗原因
  後再決定，交棒說明不會把失敗的步驟說成已完成。
- 交棒要你按的按鈕若不在你開著的節點設定視窗裡（例如上傳校準圖片時開著「訓練資料」
  視窗），提示框會先指向視窗的「完成」或「套用並保存」，你關閉視窗後再指向正確的按鈕。
- J.A.R.V.I.S. 操作某一步時你動手點擊或輸入，任務會自動暫停；按「繼續」恢復。
  你暫停或接手後再繼續時，J.A.R.V.I.S. 會先重新讀取畫面，不執行暫停前預定的步驟。
- 任務進行中重新整理頁面會遺失未保存的草稿（包括 J.A.R.V.I.S. 先前步驟的修改）：
  重新整理後的第一個回報會告知 J.A.R.V.I.S.，排在後面的步驟不執行，它要先重新讀取
  畫面並看過結果，才能再修改畫面或交棒。用 F5 或 Ctrl／⌘+R 重新整理不算接手。
- 只有開啟輸入框旁的「看圖」時，J.A.R.V.I.S. 才能查看結果圖；標註圖不會送出。

每個任務最多 40 個步驟、預設 60,000 有效 token；系統提示與工具宣告固定放在
請求前段以命中 Gemini 隱式快取，專案狀態只用 `img3`、`v1` 這類短參照。
2026-10-28 以 `gemini-3.5-flash` 實測：建立 PatchCore＋CLAHE 流程並設定參數
2 次呼叫約 5.8k 有效 token（快取 84%），同一對話追問約 2.5k；閒置一段時間後的
第一個任務因快取失效約 14k–29k。架構、完整工具清單與可靠性規則見
[J.A.R.V.I.S. 操作架構](docs/agent-runtime.md)。

驗證 Agent：

```bash
python scripts/verify_agent_runs.py
```

以模擬模型檢查執行協定（計畫、server／瀏覽器步驟、失敗後修正、交棒、回覆）；
加上 `--live` 會用真實 Gemini 執行三個情境並列出 token 用量（會產生 API 費用）。
2026-10-28 的 live 驗證與桌面瀏覽器操作（建立流程 → 檢查接線 → 交棒保存 → 繼續）
皆完成；訓練、校準與推論因該環境未設定模型權重，只以模擬與測試工具驗證。

需要新功能時，`custom_node.draft` 會開啟自訂節點編輯器，由自訂節點產生器產生
可編輯的 Python、測試資料與 schema，並在隔離 worker 中測試；保存與加入畫布仍由
你按下。舊版單次回覆的 `/api/agent/chat` 與測試任務 API 仍保留在後端以維持相容，
介面已不再使用。

### Real-time

Real-time 載入已保存的 Application 流程，可選 FLIR Blackfly（Spinnaker／
PySpin）、一般 USB 相機（OpenCV）、上傳影片或本機影片路徑逐幀執行，顯示處理畫面、
ROI、計數線、追蹤 ID、分類結果、自訂指標與事件。Blackfly 沿用螺紋檢測
系統的取像設定；安裝方式見 [Windows 本機 GPU 工作站](docs/windows-local.md)。
影片回放已納入系統驗證；實體 Blackfly 已完成短時間取像、預覽與重新啟動
測試。長時間連續運作、斷線與展示機 FPS 仍須在現場驗證。

## 從資料到版本

典型流程是：準備資料 → 檢查資料 → 選擇前處理與擴增 → 訓練或建立 Memory
Bank → 校準與驗證 → 保存並啟用版本 → 切換 Inference 或組成 Application。

PatchCore 校準由使用者依試跑結果手動設定異常判定門檻，不會自動搜尋最佳值。
分類與偵測目前在流程 UI 中完成
信心與預覽檢查後，保存的是 `recognition_only` 版本；類別品質判定、預期數量等
業務規則不會由這兩種方法的目前校準畫面發布，應在 Application 以分類分流、
計數或自訂節點實作。版本保存模型產物、相容流程與校準設定，使後續推論使用
一致條件。修改會影響輸出的前處理、模型、資料或門檻後，應重新完成相應驗證。
訓練中的 validation split 用於選擇訓練結果，不等於未參與開發決策的最終
測試集。

## 資料準備

### PatchCore

PatchCore 以正常圖片建立特徵記憶庫，之後使用另外準備的正常／異常校準資料
設定門檻。正式驗收還需要未參與訓練與校準的保留測試資料；有像素遮罩需求時，
也應另外評估定位品質。

### 影像分類資料夾

一個子資料夾代表一個類別：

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

系統依根目錄的下一層資料夾辨識類別。預設切分為 80% train、20%
validation；為維持各類別覆蓋，實際張數可能略有調整。每類必須有足夠且不同的
圖片才能切分。

### Label 分類 CSV

分類 Label 匯出的 ZIP 包含 `labels.csv` 與類別資訊，不包含原圖片。CSV 記錄
原圖片相對路徑、類別編號與名稱。使用時在分類流程的訓練資料節點選擇
「Label 標註 CSV＋原圖片」，同時提供解壓後的 `labels.csv` 與原圖片資料夾。

CSV 至少需要 2 類、每類至少 2 張不同圖片。相對路徑必須能唯一對應原圖片；
缺圖、重複或有歧義的配對會被拒絕。

### YOLO 物件偵測資料

依序上傳圖片資料夾、對應的 YOLO `.txt` 標註資料夾及類別名稱；類別也可由
`classes.txt` 提供。

```text
images/                     labels/
├── part-001.jpg            ├── part-001.txt
├── part-002.jpg            ├── part-002.txt
└── batch-a/                └── batch-a/
    └── part-003.jpg            └── part-003.txt
```

例如一個物件的標註行可以是：

```text
0 0.512 0.438 0.250 0.300
```

五個欄位依序為 `class_id`、`center_x`、`center_y`、`width`、`height`。
座標相對圖片尺寸正規化至 0–1，類別編號從 0 開始；四捨五入造成的極小越界
（不超過 0.000001）會自動修正到圖片邊緣。沒有物件的負樣本需提供
空白標註檔；缺少標註檔不會被直接視為負樣本。匯入檢查會找出缺少或多餘標註、
重複檔案、損壞圖片、不支援格式及不合法座標。未切分資料可依設定拆成 train／
validation；既有 `train` 與 `val`／`valid`／`validation` 可保留，`test` 不會
匯入成訓練資料。

### JSON 與上傳限制

進階來源可使用既有 JSON 加上其中引用的圖片；伺服器絕對路徑只適合可信任
管理者。物件偵測資料夾匯入目前限制為圖片與標註各 10,000 個檔案、合計
256 MiB；單張圖片 12 MiB／1,600 萬像素；單個標註 TXT 1 MiB；JSON 2 MiB。
其他入口可能有不同限制，以介面與 API 的實際驗證為準。

預設資料根目錄是 `data/`。標註資料位於 `data/inspectflow.sqlite` 的
`label_datasets`、`label_images` 紀錄及
`data/labeling/<資料集 ID>/<圖片 ID>.png`；設定 `INSPECTFLOW_DATA` 後改用
該資料根目錄。
`data/` 下的 32 位英數資料夾名稱是專案與工作 ID，不是檔名亂碼。
若已在本機準備安全帽與水果 Demo，資料、權重和測試結果說明位於
`data/ppe-demo/README.md`；`data/` 不會提交到 Git。

## 前處理、ROI 與資料擴增

前處理節點包含 ROI 裁切、模板平移定位、亮度／對比、高斯降噪、灰階、CLAHE
與縮放。訓練、校準和推論必須維持相容條件。Application 的檢測 ROI 不裁切
送入偵測模型的影格；模型檢測整張影像後，只保留完整位於 ROI 內的框。

可用擴增包含翻轉、90°／180°／270° 旋轉、亮度／對比、HSV、Mosaic、MixUp
與 CutMix。每個擴增節點的預設隨機套用機率是 **15%**：這是各節點獨立機率，
不是保證資料集中剛好 15% 的圖片被選中，多個節點也可能作用於同一張圖片。
擴增只套用於訓練資料，不套用到 validation、校準或推論資料。

YOLO 原生擴增會同步調整框標註。擴增仍須保留標籤語意：方向、極性、色差、
細微刮傷、固定數量或布局等任務不應任意翻轉或混合。Agent 預設先建立不含
擴增的基準流程，只有條件足夠、變換不改變標籤且符合方法限制時才提出擴增。
是否改善準確率必須以獨立資料比較。

## 系統架構

```mermaid
flowchart LR
    Browser[瀏覽器<br/>流程建置 / Label / J.A.R.V.I.S. / Real-time]
    Proxy[Caddy<br/>選用 HTTPS]
    Frontend[React + TypeScript + Vinext]
    API[FastAPI<br/>契約、資料、工作與版本]
    Workers[背景工作 / 訓練子程序 / 隔離節點]
    Models[PatchCore / EfficientNet V2-M / YOLO]
    Store[(SQLite + 伺服器磁碟)]
    Agent[Google Gemini API]

    Browser --> Frontend
    Browser -. production HTTPS .-> Proxy
    Proxy -->|頁面| Frontend
    Proxy -->|/api/*| API
    Frontend -->|development /api proxy| API
    API --> Workers --> Models
    API --> Store
    Models --> Store
    API -. 使用 J.A.R.V.I.S. 時 .-> Agent
    API -->|Agent 任務事件| Frontend
```

開發模式由前端代理 `/api/*` 至固定監聽 `127.0.0.1:8000` 的 FastAPI。前端
預設監聽 `127.0.0.1:5173`。正式部署可使用 Caddy 提供 HTTPS，並把大型 API
上傳直接代理到 FastAPI。

監督式訓練在獨立子程序執行，並遵守 `CUDA_VISIBLE_DEVICES`。所有本機視覺
模型的訓練、驗證與推論，以及 PatchCore 特徵提取、Coreset 抽樣和最近鄰搜尋，
一律使用 CUDA。UI、API 與直接執行的訓練子程序都拒絕 CPU／MPS，不依賴
`INSPECTFLOW_REQUIRE_GPU` 開關；CUDA 不可用或顯存不足時明確報錯。
預設使用第一張可見卡 `cuda:0`，也可明確設定 `cuda:N`；允許桌面程式共用
顯示卡，這套工作管理不是跨程序 GPU 資源預約器。

PatchCore 的 Batch size 控制每批特徵提取張數；Coreset 與最近鄰搜尋使用
GPU 計算。檔案讀寫、OpenCV 影像前處理、資料擴增、結果序列化、應用追蹤與
計數邏輯仍使用 CPU，詳見 [GPU 執行稽核](docs/gpu-execution-audit.md)。

## 快速開始

### 環境需求

- Python 3.12；所有 Python 指令都在已啟用的虛擬環境中執行。
- Node.js 22.13.0 以上與 npm。
- 模型功能需要額外安裝 PyTorch／Torchvision；分類與偵測另需 Ultralytics。
- 模型運算需要可用的 NVIDIA GPU，CUDA 套件必須與主機驅動相容；不支援 CPU 模型執行。
- Linux 自訂 Python 節點另需 bubblewrap、系統 Python 3.12 與 libseccomp2。
- Windows 自訂 Python 節點使用原生 LPAC AppContainer／Job 隔離，不需 WSL 或 Linux；詳見[執行環境](docs/custom-node-runner.md)。

### 1. 基礎 UI 與 API

在 repository 根目錄執行：

```sh
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements.txt
npm ci
if [ ! -f .env ]; then cp .env.example .env; fi
```

基礎依賴可啟動介面與 API，但還不能執行需要模型的工作。

### 2. 選用模型依賴與權重

PatchCore 需要：

```sh
python -m pip install -r requirements-model.txt
python scripts/setup_models.py --patchcore
```

分類器與偵測器的初始權重由同一個選項準備；兩者目前均需安裝共用載入器使用的 Ultralytics：

```sh
python -m pip install -r requirements-model.txt
python -m pip install -r requirements-supervised.txt
python scripts/setup_models.py --supervised
```

一次準備三種方法：

```sh
python -m pip install -r requirements-model.txt
python -m pip install -r requirements-supervised.txt
python scripts/setup_models.py --all
```

`setup_models.py` 需要網路，將 WideResNet50-2、EfficientNet V2-M 與 YOLO26m
權重放入 `models/`，把來源與 SHA-256 寫入 `models/sources.json`，並在 `.env`
缺少或值為空白時補上模型路徑。它會保留既有非空設定。PyTorch 來源的兩份權重
另核對官方檔名中的 SHA-256 前綴；YOLO 權重會記錄下載後的完整 SHA-256，但
腳本目前沒有固定的預期雜湊可供比對。只應載入來源與完整性可確認的本機
`.pt`／`.pth` 權重；模型不會在推論時自動下載。

分類模型目前使用 EfficientNet V2-M。舊版 V2-S 權重與已訓練 checkpoint
不相容，需以 V2-M 初始權重重新訓練；若 `.env` 已有舊路徑，請手動將
`CLASSIFIER_MODEL_PATH` 改為 `models/efficientnet_v2_m-dc08266a.pth` 的本機路徑。

### 3. 啟動開發環境

Windows 請使用對應的啟用指令；提示字元已顯示 `(.venv312)` 時不需再次啟用：

```bat
REM Windows CMD
.venv312\Scripts\activate.bat
python scripts\launch.py --no-browser
```

```powershell
# Windows PowerShell
.\.venv312\Scripts\Activate.ps1
python scripts/launch.py --no-browser
```

Linux／macOS：

```sh
source .venv312/bin/activate
python scripts/launch.py --no-browser
```

開啟 <http://127.0.0.1:5173>。啟動器載入 `.env`、檢查 Python／Node 版本及
連接埠，並管理前後端程序；按 `Ctrl+C` 停止。省略 `--no-browser` 會嘗試自動
開啟瀏覽器。

若要分開啟動服務，開啟兩個終端，各自啟用虛擬環境並匯出所需環境變數。
第一個終端啟動後端：

```sh
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

第二個終端啟動前端：

```sh
npm run dev
```

#### 關閉與重啟開發環境

由 `python scripts/launch.py --no-browser` 啟動時，在該終端按 `Ctrl+C`，
啟動器會停止它建立的前後端程序；再執行相同指令即可重啟。
若分別執行 Uvicorn 與 `npm run dev`，在**兩個**終端各按一次 `Ctrl+C`，
確認 8000、5173 連接埠已釋放後，再執行 `python scripts/launch.py --no-browser`。

Windows 上若終端已關閉，但分開啟動的程序仍占用連接埠，可在 PowerShell 先查 PID
與命令列，確認它們確實是**本專案**的 Uvicorn 與 Vinext，再停止對應的程序樹：

```powershell
Get-NetTCPConnection -State Listen -LocalPort 8000,5173 |
  Select-Object LocalPort,OwningProcess
Get-CimInstance Win32_Process |
  Where-Object { $_.ProcessId -in (Get-NetTCPConnection -State Listen -LocalPort 8000,5173).OwningProcess } |
  Select-Object ProcessId,ParentProcessId,CommandLine

# 確認命令列後，輸入本專案後端（或其 Python 轉接父程序）與前端 PID。
$apiProcessId = [int](Read-Host '後端 PID')
$webProcessId = [int](Read-Host '前端 PID')
taskkill /PID $apiProcessId /T /F
taskkill /PID $webProcessId /T /F
python scripts/launch.py --no-browser
```

Windows 虛擬環境的 Python 可能由轉接程序啟動；若後端的連接埠 PID
不是 `.venv312\Scripts\python.exe`，先查其 `ParentProcessId` 並確認父程序
的命令列，再以父程序 PID 執行 `taskkill /T`。`scripts/service.py`
只管理它啟動的**正式模式**，不能用來關閉這些獨立的開發程序；
因此開發服務仍在運行時，`service.py status` 也可能顯示 `running: false`。

## 正式部署與服務管理

Linux 服務腳本固定使用 `.venv312`，並需要 `psutil`：

```sh
source .venv312/bin/activate
python -m pip install -r requirements-deploy.txt
./scripts/deploy.sh
./scripts/service.sh status
```

部署會先安全停止既有服務，接著執行 `npx tsc --noEmit`、`npm run lint` 與
`npm run build:local`，成功後以 `python scripts/launch.py --production
--no-browser` 啟動。舊的 `dist/` 會移到 `data/deployment-backups/`；建置失敗時
會還原，服務保持停止。加上 `--install-deps` 才會在部署前執行基礎 Python
安裝與 `npm ci`，而且不會安裝模型依賴：

```sh
./scripts/deploy.sh --install-deps
```

常用管理指令：

```sh
./scripts/start.sh
./scripts/stop.sh
./scripts/service.sh restart
./scripts/service.sh status
./scripts/service.sh logs
```

Windows 正式模式使用同一支 Python 管理腳本（先執行 `npm run build:local`）：

```bat
.venv312\Scripts\python.exe scripts\service.py start
.venv312\Scripts\python.exe scripts\service.py status
.venv312\Scripts\python.exe scripts\service.py stop
.venv312\Scripts\python.exe scripts\service.py restart
.venv312\Scripts\python.exe scripts\service.py logs
```

`stop`／`restart` 只適用於由 `service.py start` 啟動的正式服務；
從開發模式切換前，先依上節停止占用 8000 與 5173 的程序。

有 queued／running 工作或 starting／running／stopping 的 Real-time session 時，
`stop`、`restart` 與 `deploy` 會拒絕中斷。只有確定要終止工作時才加 `--force`。
服務控制檔、部署備份與日誌固定放在 repository 的 `data/`；執行資料則依
`INSPECTFLOW_DATA` 決定。正式 HTTPS 與網路設定請見
[部署與執行指南](部署與執行指南.md)。

## 環境設定

實際值放在不追蹤的 `.env`，可提交範本為 [.env.example](.env.example)。
`scripts/launch.py` 只從 `.env` 載入明列的變數；直接啟動 Uvicorn 時必須先自行
匯出變數。

| 變數                             | 用途與預設                                                             |
| -------------------------------- | ---------------------------------------------------------------------- |
| `INSPECTFLOW_DATA`               | 執行資料根目錄；預設 `data/`                                           |
| `PATCHCORE_MODEL_PATH`           | 可信任的 WideResNet50-2 ImageNet state dict                            |
| `CLASSIFIER_MODEL_PATH`          | 可信任的 EfficientNet V2-M `.pth` 初始權重                             |
| `DETECTOR_MODEL_PATH`            | 可信任的 YOLO26m `.pt` 初始權重                                        |
| `INSPECTFLOW_REQUIRE_GPU`        | 舊版相容設定；目前一律強制 CUDA，設為 `0` 也不允許 CPU                 |
| `INSPECTFLOW_INFERENCE_DEVICE`   | 模型執行裝置；預設 `cuda:0`，CUDA 不可用會報錯                         |
| `CUDA_VISIBLE_DEVICES`           | 限制可見 GPU；固定 GPU 模式的 `cuda:0` 指第一張可見卡                  |
| `CUDA_DEVICE_ORDER`              | 選用的 CUDA 裝置排序，例如 `PCI_BUS_ID`                                |
| `INSPECTFLOW_HOST`               | 前端監聽位址；預設 `127.0.0.1`                                         |
| `INSPECTFLOW_ALLOWED_ORIGINS`    | 允許呼叫 API 的瀏覽器 origin；供其他裝置或 HTTPS 入口使用              |
| `INSPECTFLOW_PUBLIC_URL`         | 對外顯示與健康檢查網址；預設為前端網址                                 |
| `VINEXT_TRUSTED_HOSTS`           | 反向代理後前端信任的 Host                                              |
| `INSPECTFLOW_CADDY_BINARY`       | Caddy 執行檔；啟用 Caddy 時預設 `data/bin/caddy`                       |
| `INSPECTFLOW_CADDY_CONFIG`       | Caddyfile 路徑；設定後才啟用 Caddy                                     |
| `GEMINI_API_KEY`                 | J.A.R.V.I.S. 呼叫 Gemini 的伺服器端憑證；不得放在前端或提交 repository |
| `INSPECTFLOW_AGENT_TOKEN_BUDGET` | 每個 Agent 任務的有效 token 上限；預設 `60000`                         |
| `INSPECTFLOW_AGENT_MAX_CALLS`    | 每個 Agent 任務的 Gemini 呼叫上限；預設 `14`                           |
| `OLLAMA_MODEL`、`OLLAMA_URL`     | 僅供舊版 `/plan`；URL 預設 `http://127.0.0.1:11434`                    |
| `INSPECTFLOW_CUSTOM_RUNNER`      | 預設 `auto`；Windows 原生 `windows-appcontainer`、Linux `bwrap`        |
| `INSPECTFLOW_CUSTOM_PYTHON`      | 僅 Linux 的系統 Python，例如 `/usr/bin/python3.12`                     |

讓區域網路上的其他裝置連線時，前端可監聽 `0.0.0.0:5173`，但 API 仍固定在
`127.0.0.1:8000`，並透過前端轉送：

```dotenv
INSPECTFLOW_HOST=0.0.0.0
INSPECTFLOW_ALLOWED_ORIGINS=http://192.168.1.100:5173
```

使用 Caddy 時必須搭配 production 模式、保持 `INSPECTFLOW_HOST=127.0.0.1`，
並設定以 `https://` 開頭的 `INSPECTFLOW_PUBLIC_URL`、允許的 origin、可信任 Host
及 Caddy 設定檔。啟動器同時需要可用的 80、443、5173、8000 連接埠。

## 資料與安全邊界

目前是共用工作站，沒有完整的使用者登入、角色權限或租戶資料隔離。多人連入
同一後端會操作同一份資料；Origin／Host 檢查不等於身分驗證。對外提供服務前，
應使用可信任網路或具身分驗證的入口。

圖片、標註、SQLite、模型與日誌都是部署資料。部分刪除採軟刪除，介面移除不
代表磁碟空間立即釋放；系統沒有完整的自動保留期限或每人容量配額，部署者需
自行安排磁碟監控、備份及清理。

一般訓練與檢測不會把圖片送到外部服務。使用 J.A.R.V.I.S. 時，需求文字、先前對話
摘要、專案狀態摘要（名稱、數量與短參照，不含 UUID 與模型路徑）、目前畫面與
未保存草稿的摘要、工具結果及附加參考圖片會送至後端管理的 Google Gemini 服務；
結果圖只有在你開啟「看圖」時才會縮小後送出，標註圖不會送出。應用規劃還會傳送
模型／類別、節點參數與畫布。自訂節點生成／修改可包含程式、測試、既有定義及
上游結構化輸出樣本。一般應用規劃不傳送權重檔、模型路徑或即時相機串流。
自訂 Python 只在 Windows 原生 LPAC／Job 或 Linux
bubblewrap／seccomp 隔離可用時執行；隔離失敗會回報錯誤，不會退回 API
程序執行。

## 2026-09-22 系統驗證摘要

下列數字摘自 [2026-09-22 系統流程驗證](docs/system-validation-2026-09-22.md)，
是該次使用指定公開小型資料、合成影片與當時環境得到的歷史結果。本 README
改寫沒有重新執行測試；這些數字不代表任意資料、產線或目前外部服務的保證。

| 驗證項目    | 2026-09-22 紀錄                                                                                      |
| ----------- | ---------------------------------------------------------------------------------------------------- |
| 自動化回歸  | `754 passed, 6 skipped`；另有 29 項 GPU 排程專項通過                                                 |
| 前端        | 15 支 Node 腳本、5 組互動瀏覽器、TypeScript、Oxlint、cloud 與 workstation build 通過                 |
| PatchCore   | 兩種流程各 19／20；正常 8／8、缺陷 11／12，各漏同一個缺陷；Image AUROC 分別 0.9896、1.0000           |
| 產品偵測器  | 18 張保留測試、54 個產品：54 命中、0 額外框、0 漏框；受控白底組合資料上的 precision／recall 皆為 1.0 |
| 配對分類器  | 使用該偵測器裁切後的保留測試 54／54 正確；最低信心 0.999758                                          |
| Application | 7 種受控情境通過；影片 108／108 觀測分類正確，分類後計數三類各 1                                     |
| Real-time   | 真實瀏覽器上傳並處理 36 幀，最後影像、分類與總數 3 一致                                              |
| 真實 Agent  | 第一次收到上游暫時性錯誤，重試確認 HTTP 503；本機回報 502，當次生成未通過                            |

這些結果的界線同樣重要：PatchCore 沒有評估像素遮罩定位準確率；18 張偵測圖
與 36 幀影片是受控展示資料；108 個觀測來自 3 個水果的連續影格，不是 108 個
獨立產品。第一次把新偵測器與原分類器串接時只有 96／108 分類正確，後來以新
偵測框重新建立配對分類資料才達到 108／108，說明單一模型測試不能代替整條
應用驗證。

最終組合是在使用測試結果診斷裁切差異後修正所得，不能視為完全未參與開發
決策的盲測。完整失敗紀錄與資料來源保留在驗證文件中。

仍未解決或未實測的項目包括：大量批次 trace 造成工作 JSON 成長與輪詢變慢；
實體 USB 相機、產線遮擋／反光／速度、追蹤
ID 切換與重複計數仍須用部署環境及代表性資料驗證。

## 流程儲存與重複資料

圖片、節點預覽與分數圖以內容雜湊共用儲存；各次工作的紀錄與預覽 URL 仍保留。
訓練來源快照、資料集圖片與已完成的選定權重也避免重複占用空間。
舊資料可在服務停止後離線合併，操作與備份注意事項見 [流程資料儲存](docs/storage.md)。

## 開發與驗證指令

標準 repository 檢查：

```sh
source .venv312/bin/activate
npx tsc --noEmit
npm run lint
npm run build
npm run build:local
```

`tests/` 與舊版獨立驗證腳本已移除。修改系統後請執行上述靜態檢查，並啟動
本機服務確認 API 與介面；實際產品資料的準確率及長時間運行仍須現場驗收。
[2026-09-22 系統流程驗證](docs/system-validation-2026-09-22.md)保留為歷史紀錄，
其中的重現命令需使用當時版本的 Git 歷史。

舊版獨立 smoke 腳本與規劃文件已移除，操作說明以目前文件為準；需要追溯舊版時查閱 Git 歷史。

## 常見問題

### 啟動器要求先執行 `npm ci`

啟動器需要 `node_modules/vinext/dist/cli.js`。回到 repository 根目錄執行
`npm ci`，並確認 Node.js 版本至少為 22.13.0。

### 5173 或 8000 連接埠被占用

不要同時執行開發啟動器與 production 服務。先用
`./scripts/service.sh status` 檢查，再停止舊服務或占用該連接埠的程序；重啟是
套用 GPU 與 `.env` 設定的必要步驟。

### 模型工作回報依賴或權重不可用

確認已安裝對應的模型依賴、`.env` 中的模型路徑指向可信任本機檔案，並在修改
後重啟服務。介面可啟動不代表模型功能已就緒；系統不會以模擬推論替代缺少的
權重。

### GPU 不可用或顯存不足

目前使用明確的可見 CUDA 裝置，不會因桌面程式或程序內模型快取而要求 GPU
完全空閒。用 `CUDA_VISIBLE_DEVICES` 指定可見卡，確認 CUDA 版 PyTorch 與驅動
可用；若顯存不足，降低 Batch size 或停止其他占用 GPU 的工作。程式不會
自動改用 CPU。環境變數修改後需重新啟動服務。

### J.A.R.V.I.S. 停在「等你操作」或「畫面連線中斷」

「等你操作」表示 J.A.R.V.I.S. 已把需要永久保存的操作交給你：按下被框出的按鈕，或按
「略過」讓它改用其他做法。瀏覽器步驟 45 秒（自訂節點助手 180 秒）沒有回應（例如分頁被關閉或切到背景）
時任務會暫停，回到頁面按操作列的「繼續」即可重新執行同一步。同一任務只由一個
分頁執行，其他分頁只同步顯示；在另一個分頁按「繼續」會把執行權移過去。
狀態顯示「未設定金鑰」時，請在 `.env` 設定 `GEMINI_API_KEY` 後重新啟動服務。

### Agent 回報 502 或上游 503

這表示外部服務未完成請求，不代表本機已生成節點。查看
`./scripts/service.sh logs`，確認伺服器端憑證與網路服務狀態，待外部服務恢復後
再重試；不要用 provider 測試替身結果替代真實服務驗證。

### 自訂 Python 節點無法執行

Windows 請使用 Python 3.12，將 `INSPECTFLOW_CUSTOM_RUNNER` 留空或設為 `auto`／
`windows-appcontainer`；不需 WSL。Linux 需安裝 bubblewrap、系統 Python 3.12
與 libseccomp2。`GET /api/custom-nodes/runner` 會實際檢查隔離啟動；環境或
runtime 完整性檢查失敗時會提供原因，詳見[自訂節點執行環境](docs/custom-node-runner.md)。

### 服務拒絕停止或部署

管理腳本會保護執行中／排隊中的工作與 Real-time session。先等待或正常取消
工作；只有確定可以中斷時，才對 `stop`、`restart` 或 `deploy` 加上 `--force`。
部署與服務日誌位於 `data/logs/`。

## 專案結構

```text
app/                 頁面、版面與全域樣式
components/          流程畫布、資料匯入、訓練、檢測與 UI 元件
lib/、hooks/         前端型別、規則與共用邏輯
backend/             FastAPI、資料契約、模型與背景工作
scripts/             啟動、部署與權重準備腳本
deploy/              選用的 HTTPS 代理設定
docs/                系統介紹、操作與驗證文件
models/              本機模型權重，不應提交
data/                執行資料、SQLite、輸出與日誌，不應提交
```

深入閱讀：[完整系統介紹](docs/system-introduction.md)、
[系統介紹圖像索引](docs/images/system-introduction/README.md)、
[自訂節點與即時檢測](docs/custom-nodes-and-realtime.md)及
[2026-09-22 系統流程驗證](docs/system-validation-2026-09-22.md)。
