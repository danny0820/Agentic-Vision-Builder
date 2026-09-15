"""Exercise the deployed Caddy routes with isolated local upstreams."""
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time

import pytest


PROJECT = Path(__file__).resolve().parents[1]
CADDY = PROJECT / 'data/bin/caddy'
pytestmark = pytest.mark.skipif(not CADDY.is_file(), reason='Local Caddy binary required')


@contextmanager
def upstream(name):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.respond(b'')

        def do_POST(self):
            self.respond(self.rfile.read(int(self.headers['Content-Length'])))

        def respond(self, body):
            data = json.dumps({'upstream': name, 'path': self.path,
                               'host': self.headers['Host'],
                               'origin': self.headers.get('Origin'),
                               'body': body.decode()}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def proxy(tmp_path):
    config = json.loads(subprocess.check_output(
        [str(CADDY), 'adapt', '--config', 'deploy/Caddyfile', '--adapter', 'caddyfile'],
        cwd=PROJECT, text=True,
        env={**os.environ, 'INSPECTFLOW_PUBLIC_URL': 'https://inspection.example'}))
    host = config['apps']['http']['servers']['srv0']['routes'][0]['match'][0]['host'][0]
    with upstream('api') as api_port, upstream('frontend') as frontend_port:
        def remap(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key == 'dial':
                        value[key] = item.replace(':8000', f':{api_port}').replace(':5173', f':{frontend_port}')
                    else:
                        remap(item)
            elif isinstance(value, list):
                for item in value:
                    remap(item)

        remap(config)
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        server = config['apps']['http']['servers']['srv0']
        server['listen'] = [f'127.0.0.1:{port}']
        server['automatic_https'] = {'disable': True}
        config['apps'].pop('tls', None)
        config['storage']['root'] = str(tmp_path / 'storage')
        path = tmp_path / 'caddy.json'
        path.write_text(json.dumps(config))
        with (tmp_path / 'caddy.log').open('w') as log:
            process = subprocess.Popen([str(CADDY), 'run', '--config', str(path)],
                                       stdout=log, stderr=log)
            try:
                for _ in range(100):
                    assert process.poll() is None, (tmp_path / 'caddy.log').read_text()
                    try:
                        with socket.create_connection(('127.0.0.1', port), timeout=.1):
                            break
                    except OSError:
                        time.sleep(.05)
                else:
                    pytest.fail('Caddy did not start')
                yield port, host, api_port
            finally:
                process.terminate()
                process.wait(timeout=10)


def test_api_bypasses_frontend_and_preserves_path_origin_and_body(proxy):
    port, host, api_port = proxy
    connection = HTTPConnection('127.0.0.1', port, timeout=5)
    try:
        connection.request('POST', '/api/projects/test/training-datasets/detector?check=1',
                           body='upload-data', headers={'Host': host, 'Origin': f'https://{host}'})
        response = connection.getresponse()
        assert response.status == 200
        assert json.load(response) == {
            'upstream': 'api', 'path': '/api/projects/test/training-datasets/detector?check=1',
            'host': f'127.0.0.1:{api_port}', 'origin': f'https://{host}', 'body': 'upload-data'}
        connection.request('GET', '/', headers={'Host': host})
        assert json.load(connection.getresponse())['upstream'] == 'frontend'
    finally:
        connection.close()


def test_upload_continues_past_thirty_seconds(proxy):
    port, host, _ = proxy
    connection = HTTPConnection('127.0.0.1', port, timeout=40)
    try:
        connection.putrequest('POST', '/api/projects/test/training-datasets/detector', skip_host=True)
        connection.putheader('Host', host)
        connection.putheader('Content-Length', '2')
        connection.endheaders()
        connection.send(b'a')
        time.sleep(31)
        connection.send(b'b')
        response = connection.getresponse()
        assert response.status == 200
        result = json.load(response)
        assert result['upstream'] == 'api'
        assert result['body'] == 'ab'
    finally:
        connection.close()
