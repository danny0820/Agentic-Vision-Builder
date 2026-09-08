# InspectFlow AI 完整瑕疵檢測流程規劃

> 本文件專注規劃可由非程式使用者直接拖拉建立的瑕疵檢測流程。每條流程都分成「建立基準／模型」及「正式檢測」兩部分，避免把資料準備與即時推論混在同一條線上流程中。

---

## 1. 先釐清三種不同用途的影像

### 1.1 Golden Image

Golden Image 是一張外觀、角度及位置都理想的正常品影像，主要用於：

- 選擇產品模板。
- 定義搜尋區域。
- 定義實際檢查 ROI。
- 對齊新進影像。
- 顯示標準品與目前產品的視覺差異。

Golden Image 適合做定位基準，但不應單獨取代 PatchCore 所需的正常品資料集。

### 1.2 Normal Dataset

Normal Dataset 是多張正常品影像，應包含現場可接受的合理變化，例如：

- 不同生產批次。
- 輕微亮度差異。
- 正常材質紋路。
- 小幅位置或角度差異。
- 不影響品質的表面變化。

PatchCore 會從這批正常影像建立正常 Patch 特徵記憶庫。若只有一張 Golden，模型很容易把正常變化誤判成瑕疵。

### 1.3 Validation Images

Validation Images 用於調整門檻，建議同時準備：

- 未參與建立特徵庫的正常品。
- 少量已知瑕疵品。
- 容易誤判的邊界案例。

瑕疵影像不是建立 PatchCore 正常記憶庫的必要條件，但有少量瑕疵驗證影像，會更容易選擇合理的判定門檻。

---

## 2. ROI 與 Template Matching 的正確順序

使用者提出的概念為：

```text
Input → 選取 Golden → 選擇 ROI → Crop → Template Matching
      → DINOv3 取特徵 → PatchCore
```

這個方向正確，但要依工件是否會移動，提供兩種版本。

### 2.1 工件位置固定

若相機、治具與工件位置都固定，可以直接：

```text
Input → 固定 ROI → Crop → DINOv3 Feature → PatchCore
```

Template Matching 可作為「工件是否放到正確位置」的額外檢查，不一定需要用來對齊。

### 2.2 工件位置會偏移或旋轉

若工件會移動，建議區分兩個 ROI：

- **Search ROI**：限定 Template Matching 尋找工件的範圍。
- **Inspection ROI**：對齊完成後，真正送入模型的瑕疵檢查區域。

正式檢測順序應為：

```text
Input
  → Search ROI Crop
  → Template Matching 或 SIFT 定位
  → Align／Warp
  → Inspection ROI Crop
  → DINOv3 Feature
  → PatchCore
```

這樣 Inspection ROI 才會跟著工件移動，不會因工件偏移而裁錯位置。

---

## 3. 主流程 A：Golden 對齊＋DINOv3＋PatchCore

### 3.1 適用情況

- 瑕疵種類很多或無法事先列完。
- 瑕疵樣本少，但正常品相對容易收集。
- 希望輸出整張圖片的 OK／NG，也希望顯示異常熱圖。
- 產品有固定外觀，但在畫面中可能有少量位移。

### 3.2 建立基準流程

```mermaid
flowchart LR
    A[正常品資料夾] --> B[選取 Golden]
    B --> C[設定 Search ROI]
    C --> D[建立 Template]
    B --> E[設定 Inspection ROI]
    A --> F[Search ROI Crop]
    D --> G[Template Matching]
    F --> G
    G --> H[Align Image]
    H --> I[Inspection ROI Crop]
    I --> J[Resize + Normalize]
    J --> K[DINOv3 Patch Features]
    K --> L[PatchCore Memory Bank]
    L --> M[Coreset Sampling]
    M --> N[正常特徵庫]
    O[驗證圖片] --> P[門檻校準]
    N --> P
    P --> Q[完成的檢測流程]
```

### 3.3 方塊設定

| 順序 | 方塊 | 使用者操作 | 輸出 |
|---|---|---|---|
| 1 | Normal Images | 選擇正常品資料夾 | 正常影像批次 |
| 2 | Select Golden | 從正常品中挑一張最清楚、位置標準的圖片 | Golden Image |
| 3 | Search ROI | 框出工件可能出現的範圍 | 搜尋區域 |
| 4 | Select Template | 在 Golden 上框出容易定位且穩定的特徵 | Template |
| 5 | Inspection ROI | 在 Golden 上框出真正需要檢查的表面 | 檢查區域 |
| 6 | Template Matching | 設定最低相似度與允許位移 | 工件位置與相似度 |
| 7 | Align Image | 將每張正常品對齊 Golden | 對齊影像 |
| 8 | Inspection Crop | 依對齊後座標裁切檢查區 | 統一 ROI 影像 |
| 9 | Resize／Normalize | 自動套用 DINOv3 所需輸入設定 | 標準化影像 |
| 10 | DINOv3 Feature | 選擇速度優先或平衡模式 | Dense Patch Features |
| 11 | PatchCore Memory Bank | 收集正常 Patch 特徵 | 完整記憶庫 |
| 12 | Coreset | 保留有代表性的正常特徵 | 精簡特徵庫 |
| 13 | Threshold Calibration | 用驗證圖片調整異常門檻 | 影像與像素門檻 |

### 3.4 正式檢測流程

```mermaid
flowchart LR
    A[Camera / Input] --> B[Image Quality Check]
    B --> C[Search ROI Crop]
    C --> D[Template Matching]
    D --> E{定位成功?}
    E -->|否| F[無法判定 / 重新取像]
    E -->|是| G[Align Image]
    G --> H[Inspection ROI Crop]
    H --> I[Resize + Normalize]
    I --> J[DINOv3 Patch Features]
    J --> K[PatchCore Nearest Neighbor]
    K --> L[Anomaly Map]
    L --> M[Gaussian Smoothing]
    M --> N[Threshold]
    N --> O[Connected Components]
    O --> P[Area Filter]
    P --> Q[OK / NG]
    Q --> R[Draw Heatmap + Save Result]
```

### 3.5 PatchCore 方塊內部功能

PatchCore 方塊在「建立基準」與「正式檢測」時有兩種模式。

#### 建立正常記憶庫

```text
DINOv3 Patch Features
  → 合併所有正常品的局部特徵
  → Coreset Sampling
  → 保存 Normal Memory Bank
```

#### 計算異常

```text
目前影像的 DINOv3 Patch Features
  → 對每個 Patch 尋找最近的正常特徵
  → 最近鄰距離形成異常分數
  → 還原成 Anomaly Map
```

PatchCore 原始概念是以正常影像的局部特徵建立代表性記憶庫，再以最近鄰距離進行異常偵測與定位。將 DINOv3 作為特徵抽取器屬於平台的自訂組合，實作時需要自行處理 DINOv3 dense patch features、層選擇、特徵維度及空間還原，而不是直接假設現有 PatchCore 套件已原生支援。

### 3.6 簡單模式參數

非技術使用者只看到：

- 定位靈敏度：寬鬆／平衡／嚴格。
- 瑕疵靈敏度：低／中／高。
- 最小瑕疵面積：用滑桿或在圖片上框選最小尺寸。
- 模型速度：快速／平衡／精細。
- 找不到工件時：重新取像／顯示無法判定。

進階參數才顯示：特徵層、Patch size、Coreset ratio、Nearest Neighbors、影像門檻、像素門檻與平滑參數。

### 3.7 重要防呆

- Golden 圖片必須來自正常品，且不能模糊或過曝。
- 如果正常品少於建議數量，顯示「可試跑，但結果可能不穩定」。
- 建立記憶庫前，檢查是否有多張近乎完全重複的圖片。
- Template Matching 信心太低時，不要直接判定為產品瑕疵；應輸出「定位失敗」。
- 對齊後若有效影像面積不足，應停止後續模型判斷。
- 記憶庫只能使用正常品；疑似 NG 圖片先移出並提示使用者確認。
- Anomaly Map 必須映射回原始影像，讓使用者看到瑕疵實際位置。

---

## 4. 流程 B：Template Matching＋影像差分

### 4.1 適用情況

- 工件外觀非常固定。
- 瑕疵是缺件、錯位、印刷缺失或明顯形狀差異。
- 希望完全不訓練 AI 模型。
- 需要快速在 CPU 上執行。

### 4.2 建立流程

```text
[Input]
  → [Search ROI]
  → [Template Matching]
  → [Align Image]
  → [Inspection ROI Crop]
  → [Grayscale]
  → [Abs Difference with Golden]
  → [Threshold]
  → [Morphology]
  → [Connected Components]
  → [Area／Count Rule]
  → [OK／NG]
```

### 4.3 方塊重點

| 方塊 | 功能 | 使用者設定 |
|---|---|---|
| Abs Difference | 將目前影像與 Golden 逐像素相減 | 差異敏感度 |
| Threshold | 把差異轉為疑似瑕疵區 | 自動／手動 |
| Morphology | 去除雜點並連接破碎區域 | 去雜點／連接區域 |
| Area Rule | 忽略過小差異 | 最小瑕疵大小 |

### 4.4 優缺點

- 優點：簡單、快速、可解釋、無需標記大量資料。
- 缺點：對光照、反光、表面紋路與對齊誤差敏感。
- 建議：競賽中把它當作傳統方法 Baseline，再與 DINOv3＋PatchCore 比較。

---

## 5. 流程 C：SIFT 對齊＋DINOv3＋PatchCore

### 5.1 適用情況

- 產品會旋轉、縮放或產生透視變形。
- 產品表面具有足夠紋理、文字、孔洞或明顯角點。
- 單純 Template Matching 定位不穩定。

### 5.2 正式檢測流程

```text
[Input]
  ├─────────────────────────────┐
  │                             │
  ↓                             ↓
[SIFT Feature]          [Golden SIFT Feature]
  │                             │
  └────────→ [Feature Match] ←──┘
                 ↓
          [Ratio Test Filter]
                 ↓
             [RANSAC]
                 ↓
           [Homography]
                 ↓
          [Perspective Warp]
                 ↓
       [Inspection ROI Crop]
                 ↓
       [DINOv3 Patch Feature]
                 ↓
            [PatchCore]
                 ↓
     [Anomaly Map + Threshold]
                 ↓
             [OK／NG]
```

### 5.3 定位品質方塊

在 Homography 後加入「Alignment Quality」方塊，檢查：

- 有效匹配點數。
- RANSAC inlier 比例。
- 轉換矩陣是否異常。
- 對齊後影像是否超出合理範圍。
- Golden 邊緣與目前影像邊緣的重疊程度。

定位品質不合格時，流程輸出「定位失敗」，不送入 PatchCore。

### 5.4 SIFT 與 Template Matching 的選擇

| 條件 | 建議 |
|---|---|
| 只會小幅平移 | Template Matching |
| 有明顯旋轉或縮放 | SIFT＋Homography |
| 表面沒有紋理 | 不適合 SIFT，改用輪廓、治具固定或 Object Detection |
| CPU 速度要求高 | 先試 ORB，再比較定位成功率 |

---

## 6. 流程 D：標記分類＋Classifier

### 6.1 適用情況

- 瑕疵類別已知。
- 只需要判斷整張 ROI 是 OK、刮痕、凹痕或髒污。
- 不需要精準顯示瑕疵位置。
- 每一類有一定數量的圖片。

### 6.2 資料與訓練流程

```text
[Image Folder]
  → [Golden／Template Alignment]
  → [Inspection ROI Crop]
  → [Classification Labeling]
  → [Train／Validation／Test Split]
  → [Augmentation]
  → [Classifier Training]
  → [Confusion Matrix]
  → [Error Image Browser]
  → [Selected Classifier]
```

### 6.3 正式檢測流程

```text
[Input]
  → [定位與對齊]
  → [Inspection ROI Crop]
  → [Resize／Normalize]
  → [Classifier]
  → [Confidence Threshold]
  → [Class to OK／NG Rule]
  → [Result Panel]
```

### 6.4 必要方塊

| 方塊 | 功能 |
|---|---|
| Classification Labeling | 用按鈕或快捷鍵為整張圖片選類別 |
| Class Balance Check | 顯示每類圖片數及不平衡提醒 |
| Classifier Training | 用快速／平衡／精細預設訓練 |
| Confusion Matrix | 顯示哪些類別最容易互相混淆 |
| Error Browser | 直接查看分類錯誤圖片 |

### 6.5 限制

Classifier 只知道整張 ROI 的類別，不一定能準確指出瑕疵位置。若評審或現場需要看到瑕疵所在位置，應改用 Object Detection、Segmentation 或 Anomaly Map。

---

## 7. 流程 E：方框標記＋Object Detection

### 7.1 適用情況

- 瑕疵類型已知。
- 一張圖片可能同時有多個瑕疵。
- 需要輸出瑕疵位置、數量與類別。
- 方框範圍足以表達瑕疵，不需要像素級輪廓。

### 7.2 資料與訓練流程

```text
[Image Folder]
  → [Image Quality Check]
  → [Bounding Box Labeling]
  → [Auto Pre-label]
  → [Train／Validation／Test Split]
  → [Detection Augmentation]
  → [Object Detection Training]
  → [mAP／Recall／Error Browser]
  → [Selected Detector]
```

### 7.3 正式檢測流程

```text
[Input]
  → [Crop 或 Object Location]
  → [Resize／Normalize]
  → [Object Detection]
  → [Confidence Filter]
  → [NMS]
  → [Class Filter]
  → [Size Filter]
  → [Count／Area Rule]
  → [OK／NG]
  → [Draw Boxes]
```

### 7.4 可組合判定範例

```text
IF 刮痕數量 >= 1 AND 刮痕長邊 > 20 px → NG
IF 異物數量 >= 2 → NG
IF 模型信心 < 0.4 → 無法判定
ELSE → OK
```

---

## 8. 流程 F：智慧遮罩標記＋Segmentation

### 8.1 適用情況

- 需要知道刮痕、裂痕或髒污的精準輪廓。
- 需要計算面積、長度、寬度或佔比。
- 瑕疵形狀不規則，方框包含太多正常區域。

### 8.2 資料與訓練流程

```text
[Image Folder]
  → [Crop／Align]
  → [Smart Mask Suggestion]
  → [Polygon／Brush Correction]
  → [Mask Quality Check]
  → [Train／Validation／Test Split]
  → [Segmentation Training]
  → [IoU／Recall／Error Browser]
  → [Selected Segmentor]
```

### 8.3 正式檢測流程

```text
[Input]
  → [定位與對齊]
  → [Inspection ROI Crop]
  → [Segmentation]
  → [Mask Cleanup]
  → [Connected Components]
  → [Area／Length／Width Measurement]
  → [Defect Rule]
  → [OK／NG]
  → [Draw Mask]
```

### 8.4 量測前的校正

如果需要輸出毫米而不是像素，需增加：

```text
[Calibration Image]
  → [Select Two Points or Checkerboard]
  → [Pixel-to-mm Scale]
  → [Measure Length／Area]
```

---

## 9. 流程 G：DINOv3 少樣本分類

### 9.1 適用情況

- 每個類別只有少量範例。
- 想先快速驗證不同瑕疵是否能在特徵空間分開。
- 暫時不想完整訓練大型分類模型。

### 9.2 建立流程

```text
[Labeled Image Folder]
  → [Crop／Align]
  → [DINOv3 Global Feature]
  → [Feature Visualization]
  → [KNN Classifier 或 Linear Classifier]
  → [Cross Validation]
  → [Selected Feature Classifier]
```

### 9.3 正式檢測流程

```text
[Input]
  → [Crop／Align]
  → [DINOv3 Global Feature]
  → [KNN／Linear Classifier]
  → [Confidence Threshold]
  → [OK／NG 或類別]
```

### 9.4 與 DINOv3＋PatchCore 的差異

| 組合 | 目的 | 使用資料 | 輸出 |
|---|---|---|---|
| DINOv3＋KNN Classifier | 分辨已知類別 | 每類少量已標記圖片 | 類別與相似度 |
| DINOv3＋PatchCore | 找出偏離正常分布的區域 | 多張正常品 | 異常分數與熱圖 |

---

## 10. 流程 H：規則＋AI 雙路徑混合檢測

### 10.1 適用情況

- 有些缺陷可用規則清楚判定，有些需要 AI。
- 希望先確認產品位置與完整性，再做細微表面檢測。
- 希望展示平台能自由組合傳統電腦視覺與 AI。

### 10.2 正式檢測流程

```mermaid
flowchart LR
    A[Input] --> B[Template Matching]
    B --> C{工件存在且位置正確?}
    C -->|否| D[無法判定／重新取像]
    C -->|是| E[Align + ROI Crop]
    E --> F[Contour／Count Rule]
    E --> G[DINOv3 + PatchCore]
    E --> H[Object Detection]
    F --> I[Merge Results]
    G --> I
    H --> I
    I --> J[Decision Rule]
    J --> K[OK／NG + Overlay]
```

### 10.3 範例判定

- Template Matching 找不到工件：無法判定，要求重新放置。
- 輪廓數量不符：直接 NG。
- PatchCore 異常面積超過門檻：NG。
- Object Detection 找到特定已知瑕疵：NG。
- 三條檢查都通過：OK。

---

## 11. 建議先實作的三條競賽流程

### 第一優先：Golden＋Template Matching＋DINOv3＋PatchCore

理由：最能呈現流程平台的完整性，也能展示傳統定位、Foundation Model 特徵及工業異常檢測的組合。

必做畫面：

- 選取 Golden。
- 畫 Search ROI 與 Inspection ROI。
- 顯示 Template Matching 位置。
- 顯示對齊前後疊圖。
- 顯示 DINOv3 特徵或 Patch 相似圖。
- 顯示 PatchCore Anomaly Map。
- 調整門檻時即時改變 NG 區域。

### 第二優先：資料標記＋Object Detection

理由：能直接證明「系統內標記」不是附加頁面，而是能連到訓練與推論的實際方塊。

必做畫面：

- Bounding Box 標記。
- 模型預標記後人工修正。
- Detection 訓練。
- 信心與 Size Filter。
- 即時 Draw Boxes 與數量規則。

### 第三優先：分類標記＋Classifier

理由：這是最容易讓非技術使用者理解與完成的監督式學習流程。使用者只需把圖片分成 OK、刮痕、凹痕、髒污等類別，就能訓練模型；也可與第一優先的未知異常檢測、第二優先的瑕疵定位形成清楚的三路比較。

必做畫面：

- 用按鈕或快捷鍵完成 OK／NG 與瑕疵類別標記。
- 顯示各類別圖片數量及資料不平衡提醒。
- 將標記資料直接連接 Classifier Training 方塊。
- 提供快速、平衡、較準確三種訓練模式。
- 顯示 Confusion Matrix 與分類錯誤圖片。
- 調整 Confidence Threshold，直接查看漏檢與誤判如何變化。
- 在即時畫面顯示預測類別、信心及 OK／NG 結果。

---

## 12. 方塊開發優先順序

### P0：先完成端到端流程

- Input Image／Folder／Camera。
- Select Golden。
- Search ROI、Inspection ROI、Crop。
- Template Matching。
- Align Image。
- Resize、Normalize、Grayscale。
- DINOv3 Patch Feature。
- PatchCore Memory Bank、Coreset、Anomaly Score。
- Anomaly Map、Threshold、Area Filter。
- OK／NG、Draw Result、Save NG。
- Classification Labeling、Bounding Box Labeling、Mask Labeling。
- Classifier、Object Detection。

### P1：提升定位及標記效果

- SIFT、Feature Match、RANSAC、Homography。
- ORB 快速定位。
- Smart Mask Suggestion。
- Auto Pre-label。
- Segmentation。
- Connected Components、Morphology、Length／Area Measurement。

### P2：增加進階組合

- DINOv3 KNN／Linear Classifier。
- Feature Visualization。
- 多模型 Merge、AND／OR、Voting。
- Calibration 與像素轉毫米。
- ONNX 匯入及自訂模型方塊。

---

## 13. 每條流程的共同驗收方式

| 驗收項目 | 驗收方式 |
|---|---|
| 可建立 | 不寫程式，僅靠拖拉及表單完成流程 |
| 可理解 | 每個方塊都能查看輸入與輸出預覽 |
| 可試跑 | 能選單張圖片從任一方塊開始執行 |
| 可批次測試 | 能對資料夾執行並分類 OK、NG、無法判定 |
| 可找錯 | 可直接查看漏檢、誤判及定位失敗圖片 |
| 可調整 | 修改 ROI、Template 或門檻後立即看到影響 |
| 可標記 | 分類、方框與遮罩資料可在系統內產生 |
| 可訓練 | 標記資料可直接連到模型方塊，不手動轉格式 |
| 可重用 | 完成的流程可保存並更換輸入資料再次使用 |
| 可即時執行 | 相機模式顯示結果、FPS 及各方塊耗時 |

---

## 14. 技術實作提醒

1. **不要把 Golden 與 Normal Dataset 合併成同一概念。** Golden 解決定位與 ROI 定義；Normal Dataset 解決正常變化的建模。
2. **DINOv3＋PatchCore 是自訂組合。** 建議先以標準 PatchCore backbone 建立可工作的 Baseline，再替換為 DINOv3 dense features，比較效果與速度。
3. **Patch 特徵要保留空間位置。** 若只使用全圖 pooled embedding，只能做整張圖相似度，不容易產生精細異常熱圖。
4. **影像對齊品質必須先檢查。** 定位失敗若直接進入 PatchCore，整張圖可能都被判成異常。
5. **所有建立基準與正式檢測的前處理必須完全一致。** 包含 Crop、Resize、色彩通道及 Normalize。
6. **小瑕疵需要足夠解析度。** Inspection ROI 不宜縮得太小；必要時可切成多個 Tile 分別取特徵。
7. **門檻不能只看訓練正常品。** 應使用獨立正常驗證集，並盡量加入少量真實瑕疵檢查漏檢情況。
8. **定位失敗與品質 NG 應分開。** 系統至少輸出 OK、NG、無法判定三種狀態。

---

## 15. 參考資料

- [DINOv3 官方 PyTorch 實作與模型](https://github.com/facebookresearch/dinov3)
- [PatchCore 論文：Towards Total Recall in Industrial Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)
