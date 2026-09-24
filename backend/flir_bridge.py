"""Binary frame bridge for a FLIR camera owned by another Python runtime.

The backend process may use Python 3.12 while Spinnaker/PySpin is installed in
Python 3.10. The helper owns PySpin and emits one BGR frame per read command.
Only this module's stdout protocol crosses the runtime boundary.
"""

import queue
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np


MAGIC = b'IFB1'
HEADER = struct.Struct('<4sBIII')
MAX_PIXELS = 16_000_000
MAX_FRAME_BYTES = MAX_PIXELS * 3
MAX_ERROR_BYTES = 8192
OPEN_TIMEOUT = 15.0
FRAME_TIMEOUT = 5.0


def _helper_command(camera):
    return [camera.python_executable, '-u', '-m', 'backend.flir_bridge',
            str(camera.cam_index)]


def _read_exact(stream, length):
    parts = []
    while length:
        part = stream.read(length)
        if not part:
            raise RuntimeError('FLIR 橋接程序意外結束，未收到完整封包')
        parts.append(part)
        length -= len(part)
    return b''.join(parts)


def _read_packet(stream):
    magic, kind, width, height, length = HEADER.unpack(
        _read_exact(stream, HEADER.size))
    if magic != MAGIC:
        raise RuntimeError('FLIR 橋接封包識別碼錯誤')
    if kind == ord('F'):
        if (width == 0 or height == 0 or width * height > MAX_PIXELS
                or length != width * height * 3 or length > MAX_FRAME_BYTES):
            raise RuntimeError('FLIR 橋接影格尺寸或長度無效')
    elif kind == ord('E'):
        if width or height or length > MAX_ERROR_BYTES:
            raise RuntimeError('FLIR 橋接錯誤封包無效')
    elif kind in (ord('R'), ord('N')):
        if width or height or length:
            raise RuntimeError('FLIR 橋接控制封包無效')
    else:
        raise RuntimeError('FLIR 橋接封包類型無效')
    return kind, width, height, _read_exact(stream, length)


def _write_packet(stream, kind, width=0, height=0, payload=b''):
    stream.write(HEADER.pack(MAGIC, ord(kind), width, height, len(payload)))
    if payload:
        stream.write(payload)
    stream.flush()


def _write_error(stream, exc):
    message = str(exc).encode('utf-8', errors='replace')[:MAX_ERROR_BYTES]
    try:
        _write_packet(stream, 'E', payload=message)
    except (BrokenPipeError, OSError, ValueError):
        # The parent may have exited while PySpin was returning an error.
        pass


class BridgeCamera:
    """A BlackflyCamera-compatible capture client backed by a child process."""

    def __init__(self, cam_index: int, python_executable: str):
        self.cam_index = cam_index
        self.python_executable = python_executable
        self.process = None
        self.initialized = False
        self._responses = queue.Queue()
        self._reader = None

    def _receive(self, process, responses):
        try:
            while True:
                responses.put(_read_packet(process.stdout))
        except Exception as exc:
            responses.put(exc)

    def _await(self, timeout, operation):
        try:
            result = self._responses.get(timeout=timeout)
        except queue.Empty as exc:
            raise RuntimeError(f'FLIR 橋接程序{operation}逾時') from exc
        if isinstance(result, Exception):
            raise result
        kind, width, height, payload = result
        if kind == ord('E'):
            raise RuntimeError(payload.decode('utf-8', errors='replace')
                               or 'FLIR 橋接程序發生未知錯誤')
        return kind, width, height, payload

    def open(self):
        if self.initialized:
            return
        if not self.python_executable:
            raise RuntimeError('未設定 FLIR 橋接 Python 執行檔')
        try:
            self._responses = queue.Queue()
            self.process = subprocess.Popen(
                _helper_command(self),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                cwd=str(Path(__file__).resolve().parent.parent),
            )
            self._reader = threading.Thread(target=self._receive,
                                            args=(self.process, self._responses),
                                            daemon=True,
                                            name='flir-bridge-reader')
            self._reader.start()
            kind, _, _, _ = self._await(OPEN_TIMEOUT, '啟動')
            if kind != ord('R'):
                raise RuntimeError('FLIR 橋接程序未回報相機就緒')
            self.initialized = True
        except OSError as exc:
            self.release()
            raise RuntimeError(f'無法啟動 FLIR 橋接 Python：{exc}') from exc
        except Exception:
            self.release()
            raise

    def read(self):
        if not self.initialized:
            return False, None
        try:
            self.process.stdin.write(b'G')
            self.process.stdin.flush()
            kind, width, height, payload = self._await(FRAME_TIMEOUT, '影格')
            if kind == ord('N'):
                return False, None
            if kind != ord('F'):
                raise RuntimeError('FLIR 橋接程序未回傳影格封包')
            # Copy into writable memory like a direct OpenCV/PySpin frame.
            frame = np.frombuffer(payload, dtype=np.uint8).reshape(
                (height, width, 3)).copy()
            return True, frame
        except Exception as exc:
            self.release()
            if isinstance(exc, (BrokenPipeError, OSError)):
                raise RuntimeError(f'FLIR 橋接程序無法傳送取像要求：{exc}') from exc
            raise

    def release(self):
        self.initialized = False
        process = self.process
        self.process = None
        if process is None:
            return
        if process.stdin is not None:
            try:
                if process.poll() is None:
                    process.stdin.write(b'Q')
                    process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            try:
                process.wait(timeout=.75)
            except subprocess.TimeoutExpired:
                try:
                    process.terminate()
                except OSError:
                    pass  # It may have exited between wait and terminate.
                try:
                    process.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    try:
                        process.kill()
                    except OSError:
                        pass
                    try:
                        process.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        pass
        except OSError:
            pass
        finally:
            try:
                if process.stdout is not None:
                    process.stdout.close()
            except (OSError, ValueError):
                pass
            finally:
                reader = self._reader
                self._reader = None
                if reader is not None:
                    reader.join(timeout=.25)


def _serve(index, input_stream, output_stream):
    """Run in Python 3.10; stdin EOF means the parent has gone away."""
    camera = None
    try:
        from .flir_camera import BlackflyCamera

        camera = BlackflyCamera(index)
        camera.open()
        _write_packet(output_stream, 'R')
        while True:
            command = input_stream.read(1)
            if command in (b'', b'Q'):
                return
            if command != b'G':
                raise RuntimeError('FLIR 橋接程序收到未知指令')
            success, frame = camera.read()
            if not success or frame is None:
                _write_packet(output_stream, 'N')
                continue
            if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                    or frame.ndim != 3 or frame.shape[2] != 3
                    or frame.shape[0] == 0 or frame.shape[1] == 0
                    or frame.shape[0] * frame.shape[1] > MAX_PIXELS):
                raise RuntimeError('FLIR 橋接影格格式無效，預期 uint8 BGR')
            height, width = frame.shape[:2]
            _write_packet(output_stream, 'F', width, height, frame.tobytes())
    except Exception as exc:
        _write_error(output_stream, exc)
    finally:
        if camera is not None:
            camera.release()


def main():
    if len(sys.argv) != 2:
        return 2
    try:
        index = int(sys.argv[1])
    except ValueError:
        return 2
    _serve(index, sys.stdin.buffer, sys.stdout.buffer)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
