# 自訂 Python 節點與 Real-time

「流程建置」使用同一列 **Train／Inference／Application**：Train 準備資料與模型；Inference 驗證單一模型的檢測版本；Application 從空白畫布加入各種模型與判斷節點並自行拉線。模型沿用目前專案訓練出的產物；自訂判斷由你手寫，或由 Agent 依需求產生 Python 原始碼。沒有計數／分類應用模板需要套用。

## 建立節點與流程

1. 先在既有 Train 畫布準備資料並訓練所需的物件偵測／分類模型。
2. 開啟 Application，加入影像輸入、模型、必要的追蹤／逐件裁切、結果輸出節點。從節點右側接點拖到下一節點左側，依需求連成單一路徑。切換到 Train／Inference 再回來時，Application 未保存的畫布仍會保留。
3. 選取模型節點，指定它自己的模型產物。偵測器與分類器可以同時存在，各自使用自己的模型。
4. 在自訂節點庫按「新增自訂節點」。編輯 `run(payload, state, params)`，或輸入需求請 Agent 產生程式。Agent 與既有聊天使用同一個後端 provider 設定，執行每張影格不會再呼叫 Agent。
5. 查看原始碼、參數 schema、初始狀態和連續測試資料，執行測試；保存後將節點加入画布並拉線。同一定義能加入多次，各實例獨立持有 state。
6. 設定節點參數，選專案圖片作為參考影像。線段型參數可在影像上指定兩端點。保存檢測流程後可試跑圖片；更改流程或程式後另存新版本。
7. 開啟「Real-time 檢測」，載入保存的流程、選後端 USB 相機索引，按開始。也可上傳影片逐格回放。停止再開始會建立新的 run_epoch 與計數狀態。

保存的流程固定當時的模型、自訂原始碼版本及參數。編輯節點定義不會偷偷改變正在使用的舊流程；載入舊流程可以繼續編輯副本並保存。

## 計數應用：自己拉線

需要的內建能力為「影像輸入 → 物件偵測 → 物件追蹤」。在後面加入兩個自訂邏輯實例：跨線判斷、事件去重與累積計數，再連結果輸出。這兩段判斷程式由你或 Agent 撰寫。

可向 Agent 描述：「請產生兩個可編輯的 Python 節點：第一個判斷可靠追蹤物件是否真正穿過我畫的有限線段，支援方向與抖動容許帶；第二個對 crossed 事件按 run_epoch、track_id、line_id 去重計數。請給連續影格測試。」生成後逐一查看、保存並加入畫布。

`track_id` 用來關聯連續影格；畫面內的物件數與累積通過數是不同指標。第一版追蹤以 IoU／中心距離配對，短暫遺失會保留身分，ID 在同次執行不重用；遮擋或物件交錯仍可能換 ID，競賽前應用實際影片逐筆核對漏計與重複。

## 產品分類應用：自己拉線

多件產品使用「影像輸入 → 物件偵測 → 逐件裁切 → 選用模型前處理 → 分類模型」，後接你寫的分類判斷節點及結果輸出。每個裁切物件保留原圖框、object_id 與可選 track_id。單件固定工位可以直接對整張影像分類。

可向 Agent 描述：「讀取逐件 classification，依每類可調信心門檻分配通道；低信心或未配置類別標記 UNKNOWN／REVIEW。在 outputs.objects 加入 decision_label、route、reason，保留原始資料。」使用模型實際類別填入參數；文字需求本身不會訓練新的產品種類。

也可以自行將追蹤、裁切、分類與兩個計數節點接在同一條鏈，按通過時的分類結果累計。品質／分流標籤的規則仍由自訂程式決定。

## Python 介面

```python
def run(payload, state, params):
    # 寫入自己的條件、迴圈、函式及資料轉換。
    return {
        "outputs": {},
        "state": state,
        "events": [],
        "metrics": {},
    }
```

- `payload.frame`：session_id、run_epoch、frame_id、timestamp、原圖 width／height、source。
- `payload.objects`：object_id、bbox（原圖像素 xyxy）、observed、label、confidence，可有 track_id 與 classification。
- `payload.outputs`／`payload.metrics`：以節點實例 ID 命名的上游結果。`payload.events` 只帶當前影格的新事件。
- `state`：該實例上一影格的 JSON 狀態；重開 Session 會重設。不依賴全域變數。
- `params`：schema 預設值與畫布設定。`format: "line"` 的線段在設定中為 0–1 座標，執行時已轉為原圖像素，程式不要再次乘寬高。
- `outputs.objects`：選用欄位，供篩選物件或附加 decision_label／route 等資料。物件必須保留原有 object_id，平台保護原始框、追蹤身分與模型分類結果。
- `metrics`：當前統計快照，UI 不會把每影格快照重新相加。

測試為 `[{"payload": {...}, "expected": {"metrics": {...}}}, ...]`；同一測試序列延續 state，重新測試重設 state。expected 可驗證 outputs、events、metrics、state；指定欄位採完整相等比较。Agent 自動執行自己的案例及平台獨立案例，失敗最多修正兩次，仍未通過會明示。

產生前可另外勾選跨線、去重計數、分類分流的獨立驗證要求。它們指定程式必須通過的行為測試，並不插入現成節點或連接流程。一般邏輯可不選；一旦指定，Agent 不能藉由將節點標成 generic 省略這項檢查。Agent 同時收到實際可用模型類別、輸入欄位、座標單位、狀態限制、測試格式及禁止使用的能力；輸出仍須經隔離執行驗證。

每影格成功後才整體提交 state、events、metrics。逾時、模型失敗或非法回傳會停止 Session，保留最後成功結果並標示過期；同 frame_id 的重送不重複執行節點。

## 執行環境與限制

自訂程式目前使用 Linux bubblewrap 隔離 worker，需要系統 Python 3.12、bubblewrap、libseccomp2，以及主機允許建立必要的 namespaces。Debian／Ubuntu 環境可由管理者安裝對應套件；節點編輯器會顯示實際 runner 檢查結果。

Worker 長駐，唯讀掛載必要 Python runtime；不掛載專案、資料、家目錄、`.env`，使用非 root UID，隔離網路並透過 seccomp 禁止 socket 與建立程序。預設每次呼叫 2 秒、worker 記憶體 256 MiB、state／metrics 各 64 KiB、訊息 1 MiB；超限會明示失敗。只提供標準 Python 函式庫，不在節點內安裝套件。隔離環境不可用時不在後端主程序執行程式。

模型與相機仍由後端操作。相機指「後端工作站連接的相機」；遠端瀏覽器自己的鏡頭不會自動接入。一次只執行一個即時 Session，與原本訓練／檢測互斥。相機只保留最新等待影格，會顯示掉幀數；影片回放逐格处理。畫面與結果按 frame_id 配對。

第一版新畫布支援線性偵測／分類鏈與可自由撰寫的 Python 判斷，不提供分支 DAG、PLC 控制或跨重啟追蹤恢復。原本 PatchCore 訓練與 Inference 保持可用；新即時畫布目前提供 detector／classifier。辨識準確率、相機 FPS 與漏計必須使用你的模型、硬體及保留影片實測。
