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

`setup_models.py` 下載官方 WideResNet50-2、EfficientNet V2-M 與 YOLO26n
初始權重，記錄來源及 SHA-256，並補上 `.env` 中空白的模型路徑。
若已有 V2-S 路徑，需改為 V2-M 並重新訓練分類器；兩種架構的 checkpoint
不能互用。

## 固定使用 GPU

本機 `.env` 設定：

```dotenv
INSPECTFLOW_REQUIRE_GPU=1
INSPECTFLOW_INFERENCE_DEVICE=cuda:0
```

這項設定涵蓋本機視覺模型訓練、校準、批次與 Real-time 推論。UI 只提供 GPU，
API 和訓練子程序也會拒絕 CPU 設定；CUDA 不可用會報錯，不會自動改用 CPU。
固定 GPU 模式允許桌面程式共用顯示卡，不要求 GPU 使用率恰好為 0%。
可用 `CUDA_VISIBLE_DEVICES` 限制裝置；`cuda:0` 是程序可見的第一張卡。

圖片解碼、資料整理、自訂節點邏輯與網頁服務仍由 CPU 執行；GPU 限定適用於
視覺神經網路的模型計算。若顯存不足，降低 batch size 或輸入尺寸後重試。

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

API key 放在被 Git 忽略的 `.env`；啟動器會載入設定。不把密鑰、影像資料、
模型權重、訓練產物或本機虛擬環境加入版本控制。

## 功能驗證

```powershell
python -m pytest -q
npx tsc --noEmit
npm run lint
npm run build:local
```

需要執行真實模型訓練測試時，另啟用下列選項；測試使用暫存資料與合成圖片：

```powershell
$env:INSPECTFLOW_RUN_TRAINING_SMOKE='1'
$env:INSPECTFLOW_SMOKE_DEVICE='cuda:0'
$env:INSPECTFLOW_REQUIRE_GPU='1'
$env:INSPECTFLOW_INFERENCE_DEVICE='cuda:0'
python -m pytest -q tests/test_patchcore_api_smoke.py tests/test_supervised_training.py tests/test_lifecycle.py -k real
```

功能測試確認流程可運作，不能替代實際產品資料的準確率、延遲與長時間運行驗收。
