# 系統介紹圖片資料夾

本資料夾對應[詳細系統介紹](../../system-introduction.md)，用於保存 Agentic Vision Builder 的操作截圖。圖片依展示主題編號；本文目前附上兩張真實驗證畫面，其餘檔名已在介紹文件預留。

```text
docs/
├── system-introduction.md
└── images/
    └── system-introduction/
        ├── README.md
        ├── 12-application-flow.png
        └── 16-realtime-result.png
```

## 圖片清單與拍攝重點

「待補」表示尚未放入截圖，不代表功能尚未實作。既有文件中的待補圖語法放在 HTML 註解內，不會顯示破圖。

| 編號 | 檔名                                | 對應章節           | 建議畫面                                 | 狀態         |
| ---- | ----------------------------------- | ------------------ | ---------------------------------------- | ------------ |
| 01   | `01-workstation-overview.png`       | 2.1 主畫面         | 專案選單、四個工作區、連線狀態及品牌名稱 | 待補         |
| 02   | `02-project-method.png`             | 2.2 專案           | 專案／方法選擇與訓練、檢測、應用切換     | 待補         |
| 03   | `03-classification-import.png`      | 3.3 分類資料       | 分類資料來源、類別名稱、樣本數、切分比例 | 待補         |
| 04   | `04-detection-import-review.png`    | 3.4 偵測資料       | 圖片／標註配對、問題原因與修正操作       | 待補         |
| 05   | `05-label-detection.png`            | 4.1 偵測標註       | 標註框、類別選擇、圖片清單與保存         | 待補         |
| 06   | `06-label-classification.png`       | 4.2 分類標註       | 自訂類別按鈕、當前圖片與標註進度         | 待補         |
| 07   | `07-label-quality.png`              | 4.3 品質標註       | 正常／異常按鈕與完成標籤                 | 待補         |
| 08   | `08-preprocessing-roi.png`          | 5.1 前處理         | 原圖、ROI 及處理後預覽，保留設定值       | 待補         |
| 09   | `09-training-progress.png`          | 5.4 訓練           | 方法、裝置、工作進度與模型產物           | 待補         |
| 10   | `10-calibration-version.png`        | 6.2 校準／版本     | 校準結果、門檻及檢測版本清單             | 待補         |
| 11   | `11-inference-results.png`          | 6.3 檢測           | 模型輸出、判定狀態、熱圖或物件框         | 待補         |
| 12   | `12-application-flow.png`           | 8.1 應用流程       | 保存的偵測、追蹤、裁切、分類與規則節點   | 已附真實截圖 |
| 13   | `13-roi-line-settings.png`          | 8.2 ROI／計數線    | 非全圖 ROI、有限線段、端點與參數         | 待補         |
| 14   | `14-custom-node-editor.png`         | 8.4 自訂功能       | 一般參數表單、測試入口及折疊進階區       | 待補         |
| 15   | `15-agent-workflow-proposal.png`    | 7.2 Agent 流程     | 真實需求問答、理由、節點提案與套用入口   | 待補         |
| 16   | `16-realtime-result.png`            | 9.2 即時結果       | 36 幀影片完成、三類各 1、總數 3          | 已附真實截圖 |
| 17   | `17-agent-application-proposal.png` | 7.3 Agent 應用     | 應用需求、提案預覽、缺項與載入畫布       | 待補         |
| 18   | `18-agent-node-tests.png`           | 7.4 Agent 自訂功能 | 需求、生成結果、測試結果及保存入口       | 待補         |

## 如何補入圖片

1. 在真實系統中操作到對應畫面並截圖，使用表格中的檔名存入此資料夾。
2. 在 `docs/system-introduction.md` 搜尋該檔名。
3. 移除包住圖片語法的 `<!-- 補圖後移除本註解：` 與 `-->`，保留 `![圖說](圖片路徑)`。
4. 將本表狀態改為已補，記錄拍攝日期及資料來源；若畫面或實測條件不同，同步調整正文圖說。

在 `docs/system-introduction.md` 中，圖片路徑應寫成：

```markdown
![系統主畫面與四個工作區](images/system-introduction/01-workstation-overview.png)
```

若同一功能需要多張圖片，可加 `-a`、`-b` 後綴，例如 `10-calibration-version-a.png`、`10-calibration-version-b.png`，並在原段落加入第二個圖片連結。分類、偵測、PatchCore 各自的結果也可用這個方式補充。

## 截圖原則

- 以真實操作結果為主，保持文字與數值可讀。建議使用一致的視窗寬度、主題與縮放比例；較長畫面可以分圖。
- 每張圖聚焦一項功能，保留必要的標題、參數、結果及狀態；不要只截模型圖而無法辨識所在工作區。
- 使用可公開的展示專案與圖片；發佈前確認沒有 API Key、私人主機網址、私人資料或敏感路徑。
- Agent 成功提案需要由真實服務取得。測試替身、示意畫面或手動組成的流程要如實註明，不能當成生成成功的證據。
- 停止／完成後保留的影格應標示為最後畫面；影片回放不要標為相機或產線實拍。
- 圖片若經裁切、模糊或標註，記錄修改方式；不要改動結果數字或狀態來製造成功畫面。

## 已附圖片來源

兩張圖片均於本次文件整理時，從 2026-09-22 最終模型組合的瀏覽器驗證輸出**原樣複製**，未改動影像內容。

| 文件圖片                                           | 原始檔案（專案根目錄相對路徑）                                                 | 尺寸        |
| -------------------------------------------------- | ------------------------------------------------------------------------------ | ----------- |
| [12-application-flow.png](12-application-flow.png) | `data/system-validation-20260922/applications-cascade/browser-application.png` | 1600 × 1308 |
| [16-realtime-result.png](16-realtime-result.png)   | `data/system-validation-20260922/applications-cascade/browser-realtime.png`    | 1636 × 1829 |

對應 `browser-report.json` 記錄 `passed: true`、36 個處理影格、計數總數 3、apple／banana／orange 各 1。原始 `data/` 不納入 Git；這裡保留截圖以便文件閱讀，完整解讀與重現入口見[系統驗證紀錄](../../system-validation-2026-09-22.md)。畫布由測試腳本使用一般節點 API 組成，不能作為該輪 Agent 生成成功的證據。

### 水果影像來源與授權

`16-realtime-result.png` 中的水果照片來自 Mihai Oltean 的 **Fruits-360**，使用 [Fruits-360 100×100 固定版本](https://github.com/fruits-360/fruits-360-100x100/tree/911836bb2351860687a0f6a45f0e7f39295fa4d0)，依 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 使用。

原照片由專案腳本選取後組合成移動測試影片，再由模型推論並疊加物件框、類別、追蹤 ID 與計數線。這是衍生的測試影像，並非攝影機實拍。水果照片及衍生影像沿用 CC BY-SA 4.0；轉載含這些影像的圖片時請保留來源、作者、授權連結與修改說明。此說明不替整個專案指定軟體授權。

## 放到 HackMD 時

本地／Git 倉庫閱讀時，保留介紹 Markdown 與圖片資料夾的相對位置即可。只把 Markdown 文字貼進 HackMD，不會一併帶入本機圖片。

將需要的圖片上傳到 HackMD，或放到讀者可存取的圖片網址，再把 `images/system-introduction/...` 替換為對應圖片 URL。保留圖說、來源與授權；若其他文件連結仍使用相對路徑，也需改成公開倉庫或對應文件的實際網址。

主文件採標準 Markdown、表格與 Mermaid，便於本地、Git 倉庫與 HackMD 維護；不依賴範例中的專用提示區塊語法。
