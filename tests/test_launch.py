import os
import socket
import subprocess
import sys
import time

import pytest

from scripts import launch


def test_gpu_only_policy_reaches_launched_services(tmp_path):
    (tmp_path / '.env').write_text(
        'INSPECTFLOW_REQUIRE_GPU=1\nINSPECTFLOW_INFERENCE_DEVICE=cuda:0\n',
        encoding='utf-8')
    env = launch.load_environment(tmp_path, {})
    assert env['INSPECTFLOW_REQUIRE_GPU'] == '1'
    assert env['INSPECTFLOW_INFERENCE_DEVICE'] == 'cuda:0'


@pytest.mark.skipif(os.name != 'nt', reason='Windows venv redirector descendants')
def test_stop_reaps_descendants_of_windows_launcher_children(tmp_path):
    psutil = pytest.importorskip('psutil')
    script = tmp_path / 'parent.py'
    pidfile = tmp_path / 'child.pid'
    script.write_text(
        'import subprocess, sys, time\n'
        'from pathlib import Path\n'
        'p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])\n'
        'Path(sys.argv[1]).write_text(str(p.pid))\n'
        'time.sleep(120)\n', encoding='utf-8')
    parent = subprocess.Popen([sys.executable, str(script), str(pidfile)])
    owned = []
    try:
        deadline = time.monotonic() + 10
        while not pidfile.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert pidfile.exists()
        owned = psutil.Process(parent.pid).children(recursive=True)
        assert owned
        launch.stop([parent])
        _, alive = psutil.wait_procs(owned, timeout=3)
        assert not alive, 'Windows child processes survived launcher shutdown'
    finally:
        for process in owned:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        if parent.poll() is None:
            parent.kill()
        parent.wait(timeout=5)


def test_gpu_mask_from_dotenv_reaches_child_process(tmp_path):
    (tmp_path / '.env').write_text(
        'CUDA_VISIBLE_DEVICES=GPU-test-third-card\n'
        'CUDA_DEVICE_ORDER=PCI_BUS_ID\n'
        'UNRELATED_SECRET=do-not-load\n', encoding='utf-8')
    assert hasattr(launch, 'load_environment')
    env = launch.load_environment(tmp_path, {'PATH': os.environ['PATH']})
    result = subprocess.check_output(
        [sys.executable, '-c',
         'import os; print(os.environ["CUDA_VISIBLE_DEVICES"]); '
         'print(os.environ["CUDA_DEVICE_ORDER"]); '
         'print("UNRELATED_SECRET" in os.environ)'],
        env=env, text=True)
    assert result.splitlines() == ['GPU-test-third-card', 'PCI_BUS_ID', 'False']


def test_dotenv_gpu_mask_overrides_inherited_selection(tmp_path):
    (tmp_path / '.env').write_text('CUDA_VISIBLE_DEVICES=2\n', encoding='utf-8')
    assert hasattr(launch, 'load_environment')
    env = launch.load_environment(tmp_path, {'CUDA_VISIBLE_DEVICES': '0,1'})
    assert env['CUDA_VISIBLE_DEVICES'] == '2'


def test_network_settings_are_loaded_for_frontend_and_api(tmp_path):
    (tmp_path / '.env').write_text(
        'INSPECTFLOW_HOST=0.0.0.0\n'
        'INSPECTFLOW_ALLOWED_ORIGINS=http://192.0.2.10:5173\n', encoding='utf-8')
    env = launch.load_environment(tmp_path, {})
    assert env.get('INSPECTFLOW_HOST') == '0.0.0.0'
    assert env.get('INSPECTFLOW_ALLOWED_ORIGINS') == 'http://192.0.2.10:5173'


def test_https_proxy_configuration_reaches_launched_services(tmp_path):
    (tmp_path / '.env').write_text(
        'INSPECTFLOW_CADDY_CONFIG=deploy/Caddyfile\n'
        'INSPECTFLOW_CADDY_BINARY=data/bin/caddy\n'
        'INSPECTFLOW_PUBLIC_URL=https://192.0.2.10\n'
        'VINEXT_TRUSTED_HOSTS=192.0.2.10\n', encoding='utf-8')
    env = launch.load_environment(tmp_path, {})
    assert env.get('INSPECTFLOW_CADDY_CONFIG') == 'deploy/Caddyfile'
    assert env.get('INSPECTFLOW_CADDY_BINARY') == 'data/bin/caddy'
    assert env.get('INSPECTFLOW_PUBLIC_URL') == 'https://192.0.2.10'
    assert env.get('VINEXT_TRUSTED_HOSTS') == '192.0.2.10'


@pytest.mark.parametrize(('host', 'expected'), [
    ('0.0.0.0', 'http://127.0.0.1:5173'),
    ('127.0.0.1', 'http://127.0.0.1:5173'),
    ('192.0.2.10', 'http://192.0.2.10:5173'),
])
def test_readiness_url_uses_the_bound_interface(host, expected):
    assert hasattr(launch, 'frontend_url')
    assert launch.frontend_url(host) == expected


def test_existing_service_is_rejected_instead_of_reused():
    assert hasattr(launch, 'require_free_ports')
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(SystemExit, match=str(port)):
            launch.require_free_ports([port])


@pytest.mark.skipif(os.name == 'nt', reason='POSIX TIME_WAIT reuse semantics')
def test_restart_allows_port_with_only_closed_connections():
    with socket.socket() as listener, socket.socket() as client:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        port = listener.getsockname()[1]
        client.connect(('127.0.0.1', port))
        connection, _ = listener.accept()
        connection.close()
        assert client.recv(1) == b''
    launch.require_free_ports([port])
