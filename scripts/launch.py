"""Start only this workstation's services; never kill unrelated port owners."""
from pathlib import Path
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser

project=Path(__file__).resolve().parents[1]
os.chdir(project)
if sys.version_info<(3,12):
    raise SystemExit('請使用 Python 3.12 或以上版本啟動。')
env=os.environ.copy()
if (project/'.env').exists():
    for line in (project/'.env').read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#') or '=' not in line:continue
        key,value=line.split('=',1)
        if key.strip() in ('PATCHCORE_MODEL_PATH','DETECTOR_MODEL_PATH','CLASSIFIER_MODEL_PATH','OLLAMA_MODEL','OLLAMA_URL','INSPECTFLOW_DATA',
                          'OPENAI_API_KEY','OPENAI_MODEL','GEMINI_API_KEY','GEMINI_MODEL'):
            env[key.strip()]=value.strip().strip('"').strip("'")
node=shutil.which('node')
if not node:
    bundled=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node'
    if bundled.exists():node=str(bundled)
if not node:raise SystemExit('找不到 Node.js，請先安裝 Node.js 22.13 以上版本。')
env['PATH']=str(Path(node).parent)+os.pathsep+env.get('PATH','')
cli=project/'node_modules/vinext/dist/cli.js'
if not cli.exists():raise SystemExit('請先在專案目錄執行 npm ci。')

def alive(url,api=False):
    try:
        with urllib.request.urlopen(url,timeout=2) as r:
            return json.load(r).get('status')=='ok' if api else r.status==200
    except Exception:return False

children=[]
def stop(*args):
    for child in children:
        if child.poll() is None:child.terminate()
    for child in children:
        try:child.wait(timeout=8)
        except subprocess.TimeoutExpired:child.kill()

signal.signal(signal.SIGINT,lambda *args:sys.exit(0))
signal.signal(signal.SIGTERM,lambda *args:sys.exit(0))
try:
    if not alive('http://127.0.0.1:8000/api/health',True):
        children.append(subprocess.Popen([sys.executable,'-m','uvicorn','backend.main:app','--host','127.0.0.1','--port','8000'],env=env))
    if not alive('http://127.0.0.1:5173/'):
        children.append(subprocess.Popen([node,str(cli),'dev'],env=env))
    for _ in range(90):
        if any(child.poll() is not None for child in children):raise SystemExit('服務啟動失敗。請查看上方訊息；若連接埠已被占用，請手動處理。')
        if alive('http://127.0.0.1:5173/api/health',True) and alive('http://127.0.0.1:5173/'):
            print('\nInspectFlow 已就緒：http://127.0.0.1:5173/\n關閉此終端機會停止這次啟動的服務。',flush=True)
            if '--no-browser' not in sys.argv:
                webbrowser.open('http://127.0.0.1:5173/')
            break
        time.sleep(1)
    else:raise SystemExit('等待服務逾時，請查看上方錯誤訊息。')
    while children and all(child.poll() is None for child in children):time.sleep(1)
finally:stop()
