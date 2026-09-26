# 自訂 Python 節點執行環境

自訂節點使用獨立的隔離 worker：Windows 使用原生 LPAC AppContainer 與 Job Object，Linux 使用 bubblewrap 與 seccomp。Agent 與手寫程式都經過同一個執行器；程式不會在 FastAPI 或模型程序中 `exec`。Worker 在一個流程 session 內持續運作，各節點透過明確的 `state` 傳遞資料。

## Windows 原生執行

Windows 11 與 Python 3.12 可直接執行，不需 WSL、Linux、Docker、系統管理員權限或重開機。`INSPECTFLOW_CUSTOM_RUNNER` 留空或設為 `auto` 即選用原生執行器，也可明確設為 `windows-appcontainer`。`INSPECTFLOW_CUSTOM_PYTHON` 僅用於 Linux；Windows 會從目前 Python 3.12 的基礎安裝複製標準函式庫與必要 DLL 到 `data/custom-python/`，不複製第三方套件。每次啟動都校驗完整檔案清單與雜湊，拒絕 junction、symlink、hard link 或遭修改的快取；完整性失敗時停止執行，不會使用未知程式。

Worker 使用 LPAC 權杖，僅允許 Windows DLL 初始化所需的 `registryRead` capability；不授予網路、COM、相機或使用者資料 capability。獨立的 InspectFlow AppContainer profile 與 runtime 授予唯讀存取，profile 檔案與專屬 registry store 禁止寫入，不修改專案或家目錄的權限。父程序只傳入必要的系統環境變數與 stdin／stdout／stderr handles，不傳入 API key 或其他開啟中的檔案 handles。

Worker 在暫停狀態加入 Job，設定單一程序、256 MiB committed memory、禁止子程序，以及關閉 Job handle 時終止程序。程序與執行緒的存取控制在建立時即阻止其他 worker 讀寫記憶體、變更執行緒或終止程序，後續 kernel objects 也有受限預設 ACL。父程序及 worker 都驗證 LPAC、capability 與 Job 限制；任何一步失敗即回報不可用。呼叫結束後，若仍有超出 Windows 啟動時基準的新背景執行緒，結果會被丟棄並終止 worker。這項檢查不等同 Linux seccomp 的核心層級 thread-creation 禁令。

Windows 系統 DLL 與必要的系統 registry 讀取仍由作業系統提供；隔離目標是保護工作站專案、使用者檔案、憑證、其他程序與網路，並限制資源，不是隱藏所有作業系統資訊。實際測試涵蓋私人檔案與 HKCU canary、profile／runtime 寫入、可連線的 loopback listener、程序與執行緒隔離、記憶體、通訊逾時、輸出洪水及中文／emoji 的 UTF-8 傳輸。

## Linux 執行

執行工作站需要 Linux、系統 Python 3.12、`bubblewrap` 與 `libseccomp2`。在提供這些套件的 Debian／Ubuntu 工作站可安裝：

```sh
sudo apt-get install bubblewrap python3.12 libseccomp2
```

服務啟動後，`GET /api/custom-nodes/runner` 會實際啟動隔離程序驗證，不只檢查執行檔是否存在。若主機政策禁止建立 user/network/PID namespace，回覆的 `ready` 為 `false` 並附原因；需要由主機管理者調整隔離環境。系統不會改成在主機直接執行程式。

預設系統 Python 路徑是 `/usr/bin/python3.12`。`INSPECTFLOW_CUSTOM_PYTHON` 可指定另一個系統 Python 3.12 執行檔，但仍須搭配 `/usr/lib/python3.12` 標準函式庫。設定 `INSPECTFLOW_CUSTOM_RUNNER=disabled` 可停用執行。

Worker 使用非 root UID 65534，僅掛載唯讀的 Python 標準函式庫、動態連結程式庫及 worker 程式；不掛載專案、使用者家目錄、資料集、憑證或 `/etc`。`/proc` 為空目錄，網路與程序 namespace 獨立，seccomp 禁止建立程序、網路 socket、切換 namespace 和掛載檔案系統。第三方套件不在 worker 內；模型、相機與裁切由既有內建節點處理，程式透過 JSON 取得結果。

每次呼叫預設最多 2 秒，包含通訊等待；逾時會終止整個 worker。記憶體上限 256 MiB、程式上限 64 KiB、單次請求／回覆上限 4 MiB、`state` 與 `metrics` 各 1 MiB、每次最多 512 個事件。計數節點同時受 `max_keys` 與 JSON 位元組上限約束；超限會明示失敗，不移除舊身份以繼續計數。寫入檔案與建立子程序不被允許。發生錯誤時不提交狀態，流程需重新啟動；重新啟動後使用新的 session 狀態。

程式介面如下，可自由使用條件、迴圈與輔助函式：

```python
def run(payload, state, params):
    return {
        'outputs': {},
        'state': state,
        'events': [],
        'metrics': {},
    }
```

所有欄位必須是有限 JSON；不接受 NaN、Infinity 或任意 Python 物件。`params_schema` 和 `output_schema` 支援物件、陣列、字串、數字、整數、布林、required、enum、default 與基本範圍限制。線段使用 `type: "line"` 或 `type: "object", format: "line"`，保存的 `{x1,y1,x2,y2}` 均為 0–1 正規化座標；測試與實際流程會根據影格寬高轉成像素後傳入 `run`。

儲存後的節點版本保持不可變。編輯程式須另存新版本，已有流程綁定的版本不受影響。測試資料 `tests` 是依序執行的 `{payload, expected}` 清單，從 `initial_state` 開始；`expected` 可檢查 outputs、events、metrics 或 state，任何一筆失敗就停止該次測試。計數、跨線與分類規則由使用者或 Agent 撰寫，平台不提供固定應用模板。
