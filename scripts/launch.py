"""Launch the local workstation, including its optional production Node server."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

PROJECT = Path(__file__).resolve().parents[1]
ENV_KEYS = {
    'PATCHCORE_MODEL_PATH', 'DETECTOR_MODEL_PATH', 'CLASSIFIER_MODEL_PATH',
    'OLLAMA_MODEL', 'OLLAMA_URL', 'INSPECTFLOW_DATA',
    'GEMINI_API_KEY',
    'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
    'INSPECTFLOW_HOST', 'INSPECTFLOW_ALLOWED_ORIGINS',
    'INSPECTFLOW_CADDY_CONFIG', 'INSPECTFLOW_CADDY_BINARY',
    'INSPECTFLOW_PUBLIC_URL', 'VINEXT_TRUSTED_HOSTS',
    'INSPECTFLOW_CUSTOM_RUNNER', 'INSPECTFLOW_CUSTOM_PYTHON',
    'INSPECTFLOW_INFERENCE_DEVICE', 'INSPECTFLOW_REQUIRE_GPU',
    'INSPECTFLOW_FLIR_PYTHON',
}


def load_environment(project, inherited=None):
    env = dict(os.environ if inherited is None else inherited)
    dotenv = project / '.env'
    if dotenv.exists():
        for line in dotenv.read_text(encoding='utf-8').splitlines():
            if not line.strip() or line.lstrip().startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            if key.strip() in ENV_KEYS:
                env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def require_free_ports(ports, host='127.0.0.1'):
    for port in ports:
        with socket.socket() as listener:
            if os.name != 'nt':
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener.bind((host, port))
            except OSError as exc:
                raise SystemExit(
                    f'連接埠 {port} 已被占用。請先停止原服務，再重新啟動以套用 GPU 與環境設定。'
                ) from exc


def frontend_url(host):
    return f'http://{"127.0.0.1" if host == "0.0.0.0" else host}:5173'


def alive(url, api=False):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=2) as response:
            return json.load(response).get('status') == 'ok' if api else response.status == 200
    except Exception:
        return False


def stop(children):
    descendants = []
    if os.name == 'nt':
        import psutil
        for child in children:
            if child.poll() is None:
                try:
                    descendants.extend(psutil.Process(child.pid).children(recursive=True))
                except psutil.NoSuchProcess:
                    pass
    for child in children:
        if child.poll() is None:
            child.terminate()
    if os.name == 'nt':
        # Windows venv redirectors and frontend helpers are separate processes.
        # Captured psutil identities protect against PID reuse during shutdown.
        for process in reversed(descendants):
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(descendants, timeout=3)
        for process in alive:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(alive, timeout=3)
    for child in children:
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--production', action='store_true',
                        help='使用 npm run build:local 產生的正式 Node 建置')
    args = parser.parse_args()
    os.chdir(PROJECT)
    if sys.version_info < (3, 12):
        raise SystemExit('請使用 Python 3.12 或以上版本啟動。')
    env = load_environment(PROJECT)
    node = shutil.which('node')
    if not node:
        bundled = Path.home() / '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node'
        if bundled.exists():
            node = str(bundled)
    if not node:
        raise SystemExit('找不到 Node.js，請先安裝 Node.js 22.13 以上版本。')
    version = subprocess.check_output([node, '--version'], text=True).strip().lstrip('v')
    if tuple(int(part) for part in version.split('.')[:3]) < (22, 13, 0):
        raise SystemExit('請使用 Node.js 22.13 以上版本。')
    env['PATH'] = str(Path(node).parent) + os.pathsep + env.get('PATH', '')
    cli = PROJECT / 'node_modules/vinext/dist/cli.js'
    if not cli.exists():
        raise SystemExit('請先在專案目錄執行 npm ci。')
    if args.production:
        if not (PROJECT / 'dist/server/index.js').exists() or (PROJECT / 'dist/server/wrangler.json').exists():
            raise SystemExit('請先執行 npm run build:local，產生本機 Node 正式建置。')
        env['NODE_ENV'] = 'production'
    frontend_host = env.get('INSPECTFLOW_HOST', '127.0.0.1').strip() or '127.0.0.1'
    url = frontend_url(frontend_host)
    public_url = env.get('INSPECTFLOW_PUBLIC_URL', url).rstrip('/')
    caddy = None
    if env.get('INSPECTFLOW_CADDY_CONFIG'):
        if not args.production or frontend_host != '127.0.0.1':
            raise SystemExit('HTTPS 代理請搭配 --production 與 INSPECTFLOW_HOST=127.0.0.1。')
        if not public_url.startswith('https://'):
            raise SystemExit('HTTPS 代理需要 INSPECTFLOW_PUBLIC_URL=https://主機IP 或網域。')
        binary = Path(env.get('INSPECTFLOW_CADDY_BINARY', 'data/bin/caddy')).resolve()
        config = Path(env['INSPECTFLOW_CADDY_CONFIG']).resolve()
        if not binary.is_file() or not config.is_file():
            raise SystemExit('找不到 Caddy 執行檔或設定檔，請依部署指南安裝。')
        caddy = [str(binary), 'run', '--config', str(config), '--adapter', 'caddyfile']
        require_free_ports([80, 443], host='0.0.0.0')
    require_free_ports([8000])
    require_free_ports([5173], host=frontend_host)
    print('CUDA_VISIBLE_DEVICES=' + env.get('CUDA_VISIBLE_DEVICES', '(未限制)'), flush=True)
    children = []
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    frontend = [node, str(cli), 'start' if args.production else 'dev',
                '--hostname', frontend_host, '--port', '5173']
    try:
        children.append(subprocess.Popen(
            [sys.executable, '-m', 'uvicorn', 'backend.main:app',
             '--host', '127.0.0.1', '--port', '8000'], env=env))
        children.append(subprocess.Popen(frontend, env=env))
        if caddy:
            children.append(subprocess.Popen(caddy, env=env))
        for _ in range(90):
            if any(child.poll() is not None for child in children):
                raise SystemExit('服務啟動失敗。請查看上方訊息。')
            if (alive(f'{url}/api/health', True) and alive(f'{url}/')
                    and (not caddy or alive(f'{public_url}/api/health', True))):
                mode = '正式模式' if args.production else '開發模式'
                if env.get('INSPECTFLOW_READY_FILE'):
                    Path(env['INSPECTFLOW_READY_FILE']).write_text(json.dumps({'pid': os.getpid()}))
                print(f'\nAgentic Vision Builder 已就緒（{mode}）：{public_url}/\n'
                      '按 Ctrl+C 停止服務。', flush=True)
                if frontend_host != '127.0.0.1':
                    print(f'前端監聽：{frontend_host}:5173', flush=True)
                    for origin in env.get('INSPECTFLOW_ALLOWED_ORIGINS', '').split(','):
                        if origin.strip():
                            print(f'其他設備連線網址：{origin.strip()}/', flush=True)
                if not args.no_browser:
                    webbrowser.open(f'{public_url}/')
                break
            time.sleep(1)
        else:
            raise SystemExit('等待服務逾時，請查看上方錯誤訊息。')
        while all(child.poll() is None for child in children):
            time.sleep(1)
        raise SystemExit('服務意外結束，已停止其餘服務。請查看錯誤紀錄後重新啟動。')
    finally:
        stop(children)


if __name__ == '__main__':
    main()
