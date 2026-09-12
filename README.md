# InspectFlow AI · 本機 Train／Inference 工作站

InspectFlow AI 使用同一個流程建置頁面，切換 **PatchCore 異常檢測、影像分類、物件偵測**三種方法，以及 **Train 訓練／Inference 檢測**兩種模式。Train 建立並驗證模型產物、校準品質規則、保存檢測版本；Inference 載入已完成版本檢查新圖片。

目前為 V0.4。本文件與現行程式說明已實作功能；歷次設計文件保留在 `docs/planning/`。完整設計依據為 [PatchCore 與三方法雙模式規劃](docs/planning/InspectFlow_AI_PatchCore流程重規劃.md)。

## 安裝與啟動

使用 Python 3.12 與 Node.js 22.13 以上，先進入專案目錄。Python 指令在已啟用的虛擬環境執行。

Windows 命令提示字元：

```bat
py -3.12 -m venv .venv312
.venv312\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m pip install -r requirements-model.txt -r requirements-supervised.txt
npm ci
python scripts/setup_models.py --all
python scripts/launch.py
```

macOS／Linux：

```sh
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-model.txt -r requirements-supervised.txt
npm ci
python scripts/setup_models.py --all
python scripts/launch.py
```

安裝完成後，Windows 可雙擊 `start-inspectflow.cmd`；macOS 可使用 `啟動InspectFlow.command`。開啟 `http://127.0.0.1:5173/`，保留啟動器終端機。啟動器讀取 `.env`，僅啟動 localhost 服務。

模型下載是明確的安裝動作：

```sh
python scripts/setup_models.py --patchcore
python scripts/setup_models.py --supervised
```

`--patchcore` 下載官方 **WideResNet50-2 IMAGENET1K_V1** 權重並校驗官方 SHA-256 前綴；`--supervised` 下載 YOLO11n classify／detect 起始模型；`--all` 安裝兩者。檔案存入忽略的 `models/`，來源與完整 SHA-256 記錄於 `models/sources.json`。工具只填入 `.env` 尚未設定的項目，保留既有設定與下載檔案。YOLO 通用模型的 ImageNet／COCO 類別不是工件瑕疵類別，需另外訓練或匯入符合工件的模型。

手動準備權重時，依 [.env.example](.env.example) 設定可信任的本機檔案：

```dotenv
PATCHCORE_MODEL_PATH=C:/完整路徑/models/wide_resnet50_2-95faca4d.pth
CLASSIFIER_MODEL_PATH=C:/完整路徑/models/yolo11n-cls.pt
DETECTOR_MODEL_PATH=C:/完整路徑/models/yolo11n.pt
OLLAMA_MODEL=
OLLAMA_URL=http://127.0.0.1:11434
```

修改 `.env` 後重新啟動服務。訓練與檢測不會自動下載模型；缺少權重、相依套件或模型類型不符時會明確報錯。PatchCore 權重必須為 WideResNet50-2 state_dict，以 `weights_only=True` 載入；分類／偵測只接受可信任的本機 Ultralytics `.pt` 模型。

也可分別啟動服務；這時須先自行匯出 `.env` 的環境變數：

```sh
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
npm run dev
```

## 操作順序

1. 建立專案，點上方「異常檢測／影像分類／物件偵測」載入對應的預建 Train 流程，再從輸入節點匯入圖片。再次點選會重載預建流程，保留圖片與訓練設定；可用復原恢復原草稿。
2. 左側節點庫完整分組列出所有現行節點；點選已有節點可開啟其操作，點選可加入的節點會自動銜接流程。PatchCore 選取無瑕疵訓練圖片；分類／偵測指定外部訓練資料集 JSON 路徑。設定 ROI、前處理及必要的模板定位。
3. 按「PatchCore 建庫」節點的「建庫」或側欄的「開始建立 Memory Bank」，查看訓練進度條與目前階段。單一節點會依序完成特徵提取、Coreset 抽樣與記憶庫保存。
4. 在「品質規則與校準」按「上傳校準圖片」或「上傳校準資料夾」。圖片會自動加入校準清單，不加入訓練集；已用於所選產物建庫的圖片不可拿來校準。執行校準、查看分數與熱圖，再確認門檻／品質規則，最後按「保存校準與品質規則」。
5. 輸入版本名稱並保存檢測版本。
6. 切換 Inference，選取版本與待測圖片，執行單張或批次檢測。

PatchCore 校準可按「檢視圖片與調整門檻」，開啟放大的校準視窗；每張圖片對應分數散點圖上的一個圓點，點圓點可切換圖片。可切換原圖、熱圖或判定疊圖，也可收回節點旁。完成校準後可左右拖動垂直門檻線、滑桿或輸入數值：整圖門檻決定 OK／NG，區域門檻與最小面積控制定位顯示；原始分數可超過 1。調整沿用已計算的分數，不需重新建庫，確認後按「保存校準與品質規則」再保存新版本；已保存的檢測版本不會跟著改動。

系統已移除圖片標註頁面、編輯 API 及標註匯出功能。圖片用途由流程的選圖設定決定；不要求品質標籤、審核、標註分組或標註草稿。既有圖片、模型與歷史工作保留，舊資料庫中的標註欄位僅為儲存相容而保留，流程不讀取。

切換模式不會開始工作或重新訓練。Inference 使用保存版本的模型、ROI 與品質規則，待測圖片由目前工作區選取。

影像處理可加入「亮度／對比」、「影像降噪」、「灰階轉換」和「局部對比增強」，依連線順序在 ROI 後、尺寸前處理前執行。設定僅顯示於所選節點的右側操作區，執行預覽顯示在節點旁。處理順序與參數會隨訓練產物及版本固定，校準與檢測沿用相同處理；修改後須重新訓練才會套用至新產物。

## 三種流程

### PatchCore：多張正常圖建立 Memory Bank

```text
Train
正常訓練圖片 → [模板定位] → ROI → 前處理 → PatchCore 建庫
    → 校準 → 保存檢測版本

Inference
待測圖片 → [版本固定的定位／ROI／前處理] → PatchCore 最近鄰評分
    → 整圖判定與區域定位 → 結果
                                      ↑
                              版本綁定的 Memory Bank
```

- Train 使用流程明確選取的正常圖片，不讀取舊標註。Golden 只在需要模板定位時使用，不是正常特徵集合的替代品。
- 舊版三節點建庫流程載入／匯入時會自動合併，保留原有上游設定與接線。Inference 的 Memory Bank 仍是獨立的已訓練資源。
- Train 上傳圖片或資料夾後會自動加入正常訓練清單，不需逐張勾選。輸入節點提供「全部刪除」，一次移除目前清單中的圖片。校準結果可在重開頁面或切換產物後恢復；校準使用所選產物建庫時的 ROI 與前處理設定。
- 骨幹固定為 WideResNet50-2，擷取 `layer2`／`layer3` 的 3×3 局部 patch，依官方方法對齊網格並聚合成 1024 維特徵；骨幹權重不更新。
- 完整 ROI 雙線性縮放至預設 256×256，轉 RGB 並採 ImageNet 正規化，不做中心裁切。可比較 512×512，單次版本內設定固定；長條 ROI 與細小瑕疵需驗證縮放影響。
- 固定 seed 的 approximate greedy coreset 預設保留 10%。以 128 維投影選樣，保存的是原始 1024 維向量。記憶庫上限 50,000 個向量；超過上限或預設 4 GiB 暫存預算時報錯，不暗中減少資料或更改比例。
- 原始特徵與抽樣投影使用磁碟暫存，最近鄰採分塊、窮舉的 **1-NN 平方 L2 距離**。Memory Bank 使用安全 NumPy 檔案與 JSON manifest 保存，包含完整模型／向量 SHA-256 及抽樣來源索引。
- 整圖分數 `image_score = max(patch_score)`，**分數大於整圖門檻即 NG**；分數可能超過 1，也不是瑕疵機率。
- 局部分數先上採樣至模型尺寸、Gaussian sigma=4 平滑，再還原原 ROI 尺寸。區域門檻使用 `>`，最小連通區面積使用 `>=`，面積單位為原 ROI 像素。區域篩選只影響定位顯示，不會將整圖 NG 改判 OK。
- 校準固定熱圖色階；待測圖片不會加入記憶庫。全域最近鄰可能接受在其他位置出現過的正常結構，缺件、錯位與微小缺陷仍需工件實測。

### 影像分類：訓練整張 ROI 的類別

```text
Train
外部分類資料集 train／validation → [定位] → ROI／前處理
    → 分類模型訓練 → 驗證 → 品質規則／校準 → 保存檢測版本

Inference
待測圖片 → 版本固定的 ROI／前處理 → 分類模型
    → 分類品質判定 → 類別、信心與結果
```

分類使用外部資料集提供圖片類別及 train／validation 分組；至少兩個類別，每個類別均需有訓練與驗證樣本。流程介面不編輯類別資料。

分類使用 Ultralytics 本機訓練，設定 epochs、batch、學習率、early stopping、seed 與裝置，以 validation 選擇 checkpoint。訓練、驗證、推論皆使用完整 ROI 縮放，避免隱藏中心裁切造成檢查範圍不同。

啟用品質判定時，最高信心低於最低要求為 `UNKNOWN`；達標且類別在合格清單內為 `OK`，其餘為 `NG`。關閉品質判定的辨識版本輸出 `UNSCORED`。分類不輸出瑕疵位置框。

### 物件偵測：訓練框、類別與位置

```text
Train
外部物件框資料集 train／validation → [定位] → ROI／框座標轉換
    → 偵測模型訓練 → 驗證 → 類別／信心／數量規則 → 保存檢測版本

Inference
待測圖片 → 版本固定的 ROI／前處理 → 物件偵測
    → 信心／類別篩選 → 瑕疵／數量判定 → 結果
```

偵測使用外部資料集提供類別、物件框及 train／validation 分組；沒有物件時明確提供空的 boxes 陣列。框座標採原始圖片的 0～1 比例。系統依 ROI 轉換座標，完全位於 ROI 外的框不參與訓練，跨越 ROI 邊界的框會報錯。至少一個物件類別，每個類別均需在訓練及驗證資料出現。

Ultralytics 實際訓練與驗證後保存 checkpoint。Inference 使用版本固定模型，經 NMS、類別與信心篩選後判定：

| 預期數量 | 判定規則 |
|---|---|
| `-1` | 有任何保留的瑕疵框即 NG，沒有則 OK |
| `0` 或正整數 | 保留框總數恰好等於預期數量才 OK |

目前數量規則計算篩選後框總數，不是每類別各自計數，也不判定裝配位置是否正確。關閉品質判定時為 `UNSCORED`；偵測結果保留原圖座標供預覽與追查。

## 流程圖片、版本與輸出

- 訓練資料、驗證校準與檢測輸入各自管理圖片；上傳只加入該節點，圖片列表與「全部刪除」只作用於該節點。訓練圖片全部視為正常圖片並參與建庫，沒有勾選或全選步驟。
- 每個工作區的 `image_collections` 保存各節點的上傳圖片，`image_sets` 保存執行選取；校準與檢測上傳後自動加入選取，取消批次勾選不會移除圖片。舊專案沿用既有的訓練／校準／檢測清單作為圖片歸屬。
- 建庫及校準來源不作為獨立待測圖片；Inference 選單依版本來源的圖片 ID、內容與群組排除重複資料。歷史標註不控制選圖或模型有效性。
- 模型／校準來源圖片遺失、原圖內容或模型權重變更時，受影響版本不能用於正式檢測。修改流程草稿不覆寫已保存版本。
- 校準為人工確認門檻與品質規則，不需要 OK／NG 真值；介面顯示分數、熱圖與判定統計，不宣稱人工真值的準確率、誤報率或漏檢率。
- 完整檢測與校準逐張保存輸入、定位、ROI、前處理、熱圖及判定圖片。訓練保存影像準備節點預覽；特徵、Coreset 與 Memory Bank 顯示向量／產物資訊，沒有獨立訓練圖片。
- 訓練僅顯示依後端更新的進度條、階段與百分比。節點、連線與側欄維持靜態。
- 「顯示」讀取已產生的節點輸出，不重新執行模型。變更設定後需重新執行才能取得新輸出。
- `data/inspectflow.sqlite` 保存專案與工作；`data/<project_id>/` 保存圖片、資料快照、模型及結果。移除圖片採軟刪除，保留原檔和歷史紀錄。

## 分類／偵測外部訓練資料集

在訓練設定填入 JSON 路徑。相對圖片路徑以 JSON 所在目錄為基準，train／validation 是外部資料集的訓練用途。系統複製圖片與訓練目標形成工作快照，套用流程 ROI 與前處理後交給模型訓練。

分類範例：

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

偵測每筆的 `target` 使用下列格式；空框圖片使用 `{"boxes": []}`：

```json
{"boxes": [{"label": "scratch", "x": 0.2, "y": 0.3, "w": 0.1, "h": 0.2}]}
```

分類／偵測仍需模型學習用的類別或框資料，從外部檔案提供；系統內沒有標註工具。外部資料集可選填 `group_id` 防止同工件跨訓練／驗證集，相同圖片內容不可重複。

## 可選的本機流程助手

`.env` 設定 `OLLAMA_MODEL` 後可使用本機 Ollama 產生方法與定位建議；未設定時採離線規則式模板。助手處理文字與資料統計，不傳送工件圖片。流程仍須通過相同節點契約，並由使用者套用與執行。此功能不等同自動多輪調參或自主訓練 Agent。

## 驗證與限制

在已啟用虛擬環境的終端機執行：

```sh
python -m pytest -q
npx tsc --noEmit
npm run lint
npm run build
python scripts/smoke_patchcore.py --model-path models/wide_resnet50_2-95faca4d.pth --size 256
python -m scripts.smoke_models
```

測試使用暫存資料。PatchCore 演算法測試覆蓋可手算平方 L2、分塊一致性、coreset 來源與確定性、檔案完整性、預算與取消；模型相依套件缺少時，相關架構測試會跳過。`smoke_patchcore.py` 使用真實本機權重建立小型記憶庫、保存／重載並產生原 ROI 分數圖；`smoke_models` 驗證三種已安裝模型的實際推論，缺少模型會回報未完成。這些檢查不代表工業瑕疵準確率。

本機已以官方 WideResNet50-2 V1、PyTorch CPU、256×256 輸入完成兩張合成正常圖建庫及推論整合檢查。此檢查確認資料流與產物可用，實際召回率、誤報率、分類混淆與偵測 mAP 仍需依工件資料的獨立測試集驗證。

三種方法另有使用真實本機權重的完整 API 測試，包含建立產物、校準、保存／啟用版本與獨立測試推論。安裝模型後，先設定環境變數 `INSPECTFLOW_RUN_TRAINING_SMOKE=1`，再執行 `python -m pytest -q tests/test_patchcore_api_smoke.py tests/test_lifecycle.py tests/test_supervised_training.py`。分類／偵測會實際訓練一個 epoch，測試圖片及輸出放在暫存目錄。這些較重的測試預設跳過。

此輪改造完成型別、Lint、正式建置、後端與前端邏輯測試，以及 localhost 首頁／API 啟動檢查。自動化工作階段沒有可控制的瀏覽器，畫面點選、拖曳及版面驗收仍需在本機操作確認。

目前沒有相機／PLC 串接、旋轉／縮放／透視定位、SAM、任意流程分支、多人權限及正式對外部署。服務保持 localhost；前端為 React／TypeScript／Vinext，後端為 FastAPI／SQLite／OpenCV，模型使用 PyTorch／Torchvision／Ultralytics。

## 參考

- [PatchCore 官方實作](https://github.com/amazon-science/patchcore-inspection)：局部特徵聚合、coreset 與最近鄰評分方法。
- [Torchvision WideResNet50-2](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.wide_resnet50_2.html)：骨幹架構及 ImageNet 權重。
- [Ultralytics Train](https://docs.ultralytics.com/modes/train/)、[Classify](https://docs.ultralytics.com/tasks/classify/)、[Detect](https://docs.ultralytics.com/tasks/detect/)：本機訓練、驗證與推論介面。

套件與模型各自保有其授權；預訓練權重不納入版本控制。任何工業效能聲明應附上資料切分、版本、品質規則與獨立測試結果。
