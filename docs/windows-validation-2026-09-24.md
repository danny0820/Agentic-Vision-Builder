# Windows 本機驗證紀錄：2026-09-24

本次使用 Windows 原生環境，不使用 WSL、Linux VM 或 Docker。安裝及日常
操作見 [Windows 本機 GPU 工作站](windows-local.md)。

## 環境與設定

| 項目 | 實測環境 |
| --- | --- |
| Python | 3.12.12，專用 `.venv312` |
| Node.js | 22.14.0 |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU，12 GB VRAM |
| PyTorch／Torchvision | 2.14.0+cu130／0.29.0+cu130 |
| 本機模型政策 | `INSPECTFLOW_REQUIRE_GPU=1`、`INSPECTFLOW_INFERENCE_DEVICE=cuda:0` |
| 模型權重 | WideResNet50-2、EfficientNet V2-M、YOLO26n，來源與 SHA-256 記錄於忽略的 `models/sources.json` |
| 服務 | 正式建置，由 `scripts/service.py` 在背景管理；前後端只監聽 localhost |

分類器已切換 V2-M。CUDA 不可用或送入 CPU 設定時會明確失敗，不會回退。
圖片解碼、資料整理與自訂 Python 邏輯仍使用 CPU；此政策針對本機視覺模型計算。
Agent 使用外部 Gemini API，憑證保存於忽略的本機設定，不寫入此文件。

## 驗證結果

| 驗證 | 結果 |
| --- | --- |
| `python -m pytest -q -ra` | **805 passed、8 skipped**，189.74 秒 |
| 真實 PatchCore API 建庫、校準、保存、推論；V2-M／YOLO 子程序訓練與 checkpoint 推論 | **3 passed**，19.68 秒，CUDA |
| 真實 V2-M／YOLO API 訓練、校準、保存版本、推論、品質門檻與版本固定 | **2 passed**，31.51 秒，CUDA |
| TypeScript、Oxlint、`npm run build:local` | 通過 |
| `python -m pip check` | 無依賴衝突 |
| 三種正式模型載入 API | HTTP 200，loaded=true |
| Windows 自訂節點正式狀態 API | ready=true，windows-appcontainer |
| 真實相機 CaptureReader | 3 張 640×480 影格；停止後子程序結束，沒有保存影像 |
| 正式 API 的 GPU 偵測＋追蹤＋自訂節點合成影片流程 | 6 幀完成、0 幀丟棄，節點 frames=6，預覽 HTTP 200 |
| 瀏覽器上傳影片並啟動同一流程 | 顯示影片播放完畢、6 幀、0 幀丟棄、節點 frames=6 |
| Windows 服務重啟及狀態 | running=true、healthy=true |

完整回歸中的 8 項跳過：5 項 opt-in 真實模型測試已另行啟用並通過；
2 項需要選用 Caddy 二進位檔的 HTTPS 代理測試；1 項 POSIX TIME_WAIT 語意。
Windows 原生自訂節點測試沒有跳過。唯一警告為既有的 Starlette/httpx 棄用提示。

隔離測試涵蓋私人檔案與 HKCU canary、密鑰環境變數不繼承、寫入與子程序禁止、
可連線的 loopback listener 存取拒絕、記憶體上限、通訊與計算逾時、輸出洪水、
中文／emoji、快取修改與 junction 拒絕、程序／執行緒互相存取拒絕及例外清理。
另以兩個可丟棄 worker 獨立複查記憶體、終止、handle 複製、ACL、thread 及
token 存取路徑，目標 worker 保持運作。隔離邊界詳見
[自訂節點執行環境](custom-node-runner.md)。

## 外部 Agent 與驗證範圍

Agent 簡短真實連線測試成功。但在 UI 兩次請求產生簡單的影格資訊節點時，
外部服務均回覆暫時無法完成請求。因此**尚未驗證真實 Agent 完整生成成功**；
不能把使用測試替身的 Agent 契約測試或原生節點執行成功當成外部生成成功。
本次沒有為繞過上游錯誤更換應用程式指定的 Agent 模型。

已保留「Windows GPU 功能驗證」專案、合成影片與示範流程。本紀錄驗證的是
功能與本機相容性，合成資料與通用 YOLO 權重不能證明產品檢測準確率。
相機短時間取像成功不等於長時間穩定性、斷線重連或生產環境 FPS 驗收。

本機詳細紀錄位於被 Git 忽略的 `data/windows-pytest-final.log`、
`data/windows-gpu-smoke-final.log`、`data/windows-gpu-lifecycle-final.log`、
`data/windows-realtime-gpu-result.json` 及 `data/local-setup.md`。
