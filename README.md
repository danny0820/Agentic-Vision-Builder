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

1. 建立專案，到「資料與標註」上傳 PNG／JPEG／WebP，完成標註及資料切分。
2. 到「流程建置」選擇方法及 **Train**。設定檢查 ROI、必要的模板平移定位、模型與訓練參數；三種方法各自保留 Train／Inference 草稿。
3. 執行建庫或訓練，查看工作階段、進度與驗證結果。工作可取消；取消或失敗的產物不能作為完成版本使用。
4. 使用 **calibration** 資料確認品質規則。PatchCore 分別設定整圖門檻、區域門檻與最小顯示面積；分類／偵測設定類別、信心及品質規則。
5. 保存檢測版本，再切換 **Inference** 並選取版本。版本固定模型／Memory Bank、ROI、前處理與判定設定。
6. 上傳新的待測圖片或使用獨立 **test** 資料，執行檢測並查看分數、結果影像、耗時與版本紀錄。測試集不參與訓練、模型選擇或門檻校準。

切換模式不會開始工作或重新訓練。Inference 尚無可用版本時需先完成 Train；修改訓練草稿不會覆寫已保存的檢測版本。要改變已完成版本的 ROI、模型或品質規則，請建立新的 Train 草稿，完成後另存版本。

## 三種流程

### PatchCore：多張正常圖建立 Memory Bank

```text
Train
正常訓練圖片 → [模板定位] → ROI → 前處理 → WideResNet50-2 特徵提取
    → Coreset 抽樣 → Memory Bank → 校準 → 保存檢測版本

Inference
待測圖片 → [版本固定的定位／ROI／前處理] → PatchCore 最近鄰評分
    → 整圖判定與區域定位 → 結果
                                      ↑
                              版本綁定的 Memory Bank
```

- Train 僅使用 `train` 且人工品質標為 `OK` 的圖片。Golden 只在需要模板定位時使用，不是正常特徵集合的替代品。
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
分類標註 train／validation → [定位] → ROI／前處理
    → 分類模型訓練 → 驗證 → 品質規則／校準 → 保存檢測版本

Inference
待測圖片 → 版本固定的 ROI／前處理 → 分類模型
    → 分類品質判定 → 類別、信心與結果
```

每張 train／validation 圖片需有獨立的 `classification_label`；至少兩個類別，且每個類別都需有訓練與驗證樣本。`label: OK/NG/unknown` 是品質真值，不會自動當成分類類別。分類資料以固定 class_id 映射輸出，避免類別名稱形成檔案路徑。

分類使用 Ultralytics 本機訓練，設定 epochs、batch、學習率、early stopping、seed 與裝置，以 validation 選擇 checkpoint。訓練、驗證、推論皆使用完整 ROI 縮放，避免隱藏中心裁切造成檢查範圍不同。

啟用品質判定時，最高信心低於最低要求為 `UNKNOWN`；達標且類別在合格清單內為 `OK`，其餘為 `NG`。關閉品質判定的辨識版本輸出 `UNSCORED`。分類不輸出瑕疵位置框。

### 物件偵測：訓練框、類別與位置

```text
Train
已審核物件框 train／validation → [定位] → ROI／框座標轉換
    → 偵測模型訓練 → 驗證 → 類別／信心／數量規則 → 保存檢測版本

Inference
待測圖片 → 版本固定的 ROI／前處理 → 物件偵測
    → 信心／類別篩選 → 瑕疵／數量判定 → 結果
```

train／validation 圖片需設為 `detection_reviewed=true`；明確審核過的空框圖片才是負樣本。未審核空框不會被自動當成「沒有物件」。至少一個有框類別，且每個類別都需同時出現在訓練與驗證資料。框座標會依 ROI 同步轉換，完全位於 ROI 外的物件不列入訓練／評估；跨越 ROI 邊界的框會報錯，需調整 ROI 或標註後再執行。偵測指標限定於固定 ROI 及選定類別內，原始人工框仍完整保留。

Ultralytics 實際訓練與驗證後保存 checkpoint。Inference 使用版本固定模型，經 NMS、類別與信心篩選後判定：

| 預期數量 | 判定規則 |
|---|---|
| `-1` | 有任何保留的瑕疵框即 NG，沒有則 OK |
| `0` 或正整數 | 保留框總數恰好等於預期數量才 OK |

目前數量規則計算篩選後框總數，不是每類別各自計數，也不判定裝配位置是否正確。關閉品質判定時為 `UNSCORED`；偵測結果保留原圖座標供預覽與追查。

## 資料、版本與工作規則

| 切分 | 用途 |
|---|---|
| `reference` | 已審核正常的可選定位基準 |
| `train` | PatchCore 正常建庫，或分類／偵測更新模型 |
| `validation` | 分類／偵測選擇 checkpoint；不挪用 test |
| `calibration` | 確認整圖／區域門檻及品質規則 |
| `test` | 完成版本的獨立最終評估 |

- 同一內容圖片不可重複上傳至同一專案；同一非空群組不得跨切分。群組可代表同一實體工件或相近連拍，避免資料洩漏。
- 工作持有自己的資料／流程快照及產物 ID；每次檢測記錄實際版本。背景工作共用一個重型工作名額，避免同時競爭模型資源。
- 已保存版本固定 ROI、定位設定、權重、前處理、類別與品質規則。來源標註被更正、來源移除或產物／模型完整性檢查失敗時，受影響版本不能繼續作正式檢測。
- PatchCore 建庫設定、已選正常來源或模型改變需重建及重校準；只改門檻可以重用同一產物的校準分數。測試集只讀已保存規則。
- 分類／偵測需完成驗證，品質判定啟用時另需確認品質規則；僅辨識版本維持 `UNSCORED`，不表示已驗證 OK／NG。
- `UNKNOWN` 表示模型信心不足或本張執行失敗，與未做品質判定的 `UNSCORED` 不同；失敗項目保留原因，不混入 OK／NG 指標分母。
- `data/inspectflow.sqlite` 保存專案、標註與工作；`data/<project_id>/` 保存影像、訓練資料快照、模型產物與結果。UI 移除圖片採軟刪除，保留本機原檔和歷史紀錄。
- 舊 DINOv3 專案轉為待建庫的 PatchCore Train 草稿，保留圖片、標註及可用 ROI／定位設定；舊門檻不沿用。已下載的舊模型檔案不會自動刪除。

## 節點與標註操作

流程畫布支援拖曳、增刪節點、連線、復原及 JSON 匯入／匯出。執行順序依方法與模式檢查，支援一條影像路徑及 PatchCore 的記憶庫來源分支，尚不支援任意 DAG。上游影像、ROI 等節點可用於預覽；訓練節點執行建庫／訓練工作。

「顯示」切換已產生的節點預覽，不會重新推論。節點試跑結果為執行快照，設定改變後需重新執行；模型結果不會自動寫成人工真值，也不會因為保存標註就自動重新訓練。

「資料與標註」提供整圖品質審核、分類類別、物件框與偵測審核。物件框可新增、選取、移動、縮放、修改類別、刪除與復原／重做；快捷鍵 B 畫框、V 選取、Delete 刪除、Ctrl+Z 復原、Ctrl+S 保存。ROI 與定位模板在流程中設定，與瑕疵框分開。

ZIP 匯出保留圖片、dataset.json、COCO 與 YOLO。`validation` 對應 YOLO `val`，`calibration` 保持獨立，reference 不作為偵測訓練資料；偵測匯出以明確完成人工物件審核為準。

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

目前沒有相機／PLC 串接、旋轉／縮放／透視定位、SAM、多邊形或像素遮罩標註、任意流程分支、多人權限及正式對外部署。服務保持 localhost；前端為 React／TypeScript／Vinext，後端為 FastAPI／SQLite／OpenCV，模型使用 PyTorch／Torchvision／Ultralytics。

## 參考

- [PatchCore 官方實作](https://github.com/amazon-science/patchcore-inspection)：局部特徵聚合、coreset 與最近鄰評分方法。
- [Torchvision WideResNet50-2](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.wide_resnet50_2.html)：骨幹架構及 ImageNet 權重。
- [Ultralytics Train](https://docs.ultralytics.com/modes/train/)、[Classify](https://docs.ultralytics.com/tasks/classify/)、[Detect](https://docs.ultralytics.com/tasks/detect/)：本機訓練、驗證與推論介面。

套件與模型各自保有其授權；預訓練權重不納入版本控制。任何工業效能聲明應附上資料切分、版本、品質規則與獨立測試結果。
