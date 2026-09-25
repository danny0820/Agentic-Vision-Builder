# Windows 本機 GPU 工作站

本專案可直接在 Windows 執行，不需要 WSL 或 Linux 虛擬機。前端與 API 預設
只監聽本機；模型使用本機 NVIDIA GPU，Agent 問答與程式生成則呼叫已配置的
外部服務。自訂 Python 節點使用 Windows 原生隔離執行器，詳細限制見
[自訂節點執行器](custom-node-runner.md)。

## 本機啟停

在專案根目錄開啟 PowerShell：

```powershell
. .\.venv312\Scripts\Activate.ps1
python scripts/service.py start
```

開啟 <http://127.0.0.1:5173>。服務在背景執行，關閉 PowerShell 不會停止。
Windows 的入口是 Python 腳本；`.sh` 包裝腳本供 Linux 使用。

```powershell
python scripts/service.py status
python scripts/service.py restart
python scripts/service.py stop
python scripts/service.py logs
```

`logs` 顯示並持續追蹤 `data/logs/inspectflow.log`，按 Ctrl+C 離開。
服務有進行中的訓練或即時取像時，停止／重啟會拒絕中斷工作。
重新開機後執行 `start` 即可；沒有安裝開機自動啟動工作。
更新原始碼後，執行 `python scripts/service.py deploy` 重新檢查、建置並啟動。

若需要開發模式，在停止背景服務後執行：

```powershell
python scripts/launch.py --no-browser
```

## 首次安裝

需要 Python 3.12、Node.js 22.13 以上與支援所選 CUDA wheel 的 NVIDIA 驅動。
下列 CUDA 13.0 套件已在此工作站驗證；其他主機應先確認驅動相容性。

```powershell
py -3.12 -m venv .venv312
. .\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-deploy.txt
python -m pip install -r requirements-model.txt --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-supervised.txt
npm ci
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python scripts/setup_models.py --all
npm run build:local
```

`setup_models.py` 下載官方 WideResNet50-2、EfficientNet V2-M 與 YOLO26m
初始權重，記錄來源及 SHA-256，並補上 `.env` 中空白的模型路徑。
若已有 V2-S 路徑，需改為 V2-M 並重新訓練分類器；兩種架構的 checkpoint
不能互用。

## FLIR Blackfly 相機

Real-time 的「FLIR Blackfly（Spinnaker）」選項使用與螺紋檢測系統相同的
PySpin 取像方式及相機設定：連續取像、手動曝光 16675 µs、增益 4 dB、
Gamma 0.4、紅色白平衡比 1.9、飽和度 0.53、1920×1200 及
OffsetX 1040／OffsetY 900、BGR8、43 MB/s 傳輸上限與最新影格緩衝。
選單中的索引是 **PySpin 的 FLIR 相機順序**，不是一般 USB 攝影機的
OpenCV 索引。若要用普通 USB 相機，改選「一般 USB 相機（OpenCV）」。

PySpin 不在通用 `requirements.txt` 中。目前這台工作站安裝 Spinnaker SDK
**4.2.0.88**，相機是 **Blackfly S BFS-U3-120S4C**（PySpin 索引 0）。
既有螺紋檢測系統的 Python 3.10 `prb` 環境已安裝相同版本的 PySpin，
並已確認能以本專案的相機設定取得 1920×1200 BGR 影像。InspectFlow 主後端
仍使用 Python 3.12；在本機 `.env` 加入下列設定，讓它呼叫已驗證的取像環境：

```dotenv
INSPECTFLOW_FLIR_PYTHON=C:\Users\user\miniconda3\envs\prb\python.exe
```

`scripts/launch.py` 會把此設定傳給後端；直接啟動 uvicorn 時，請先在該終端機
執行 `$env:INSPECTFLOW_FLIR_PYTHON = 'C:\Users\user\miniconda3\envs\prb\python.exe'`。
修改 `.env` 後需重新啟動正在執行的服務，後端才會載入新設定。
檢查相機是否可由取像環境列舉：

```powershell
& 'C:\Users\user\miniconda3\envs\prb\python.exe' -c "import PySpin; s=PySpin.System.GetInstance(); c=s.GetCameras(); print(c.GetSize()); c.Clear(); s.ReleaseInstance()"
```

請勿把 Python 3.10 的 PySpin wheel 安裝到 InspectFlow 的 Python 3.12
虛擬環境。[Teledyne 的版本紀錄](https://www.teledynevisionsolutions.com/en-au/support/support-center/technical-guidance/iis/spinnaker-sdk-release-notes/)
指出 Windows Python 3.12 支援從 Spinnaker 4.4 才加入；若未來改為主後端直接
取像，需同時更新 SDK 與相同版本的 PySpin wheel，並依
[官方安裝說明](https://softwareservices.flir.com/Spinnaker/4.4/getting-started/python.html)
驗證。相機未接上時仍可使用一般 USB 相機及影片。

## 固定使用 GPU

本機 `.env` 設定：

```dotenv
INSPECTFLOW_REQUIRE_GPU=1
INSPECTFLOW_INFERENCE_DEVICE=cuda:0
```

目前本機視覺模型訓練、校準、批次與 Real-time 推論一律要求 CUDA，
不再依賴 `INSPECTFLOW_REQUIRE_GPU` 開關。UI 只提供 GPU，API 和訓練子程序
也會拒絕 CPU 設定；CUDA 不可用會報錯，不會自動改用 CPU。
固定 GPU 模式允許桌面程式共用顯示卡，不要求 GPU 使用率恰好為 0%。
可用 `CUDA_VISIBLE_DEVICES` 限制裝置；`cuda:0` 是程序可見的第一張卡。

GPU 限定包含模型計算，以及 PatchCore 特徵提取、Coreset 抽樣與最近鄰搜尋。
圖片解碼、OpenCV 前處理、資料擴增、追蹤／計數、自訂節點邏輯與網頁服務
仍由 CPU 執行。完整邊界見 [GPU 執行稽核](gpu-execution-audit.md)。若顯存不足，
降低 batch size 或輸入尺寸後重試；修改尺寸需重新建庫與校準。

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

API key 放在被 Git 忽略的 `.env`；啟動器會載入設定。不把密鑰、影像資料、
模型權重、訓練產物或本機虛擬環境加入版本控制。

## 功能驗證

```powershell
npx tsc --noEmit
npm run lint
npm run build:local
```

啟動本機服務後，再確認 API 與介面可用。舊版 `tests/` 已移除；歷史驗證結果
保留在驗證紀錄，不能替代實際產品資料的準確率、延遲與長時間運行驗收。
