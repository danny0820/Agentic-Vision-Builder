"""Atomic worker JSON snapshots that cooperate with Windows file sharing."""

import contextlib
import json
import os
from pathlib import Path
import tempfile
import time

if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    _kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
        wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
        wintypes.HANDLE]
    _kernel.CreateFileW.restype = wintypes.HANDLE
    _kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel.ReplaceFileW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR,
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
    _kernel.ReplaceFileW.restype = wintypes.BOOL


def _replace(source, target):
    if os.name == 'nt':
        # MoveFileEx (os.replace) may reject an open destination even with
        # delete sharing. ReplaceFile cooperates with shared readers and also
        # preserves the destination ACL. Do not ignore ACL or merge errors.
        if _kernel.ReplaceFileW(str(target), str(source), None, 0, None, None):
            return
        error = ctypes.get_last_error()
        if error != 2:  # ERROR_FILE_NOT_FOUND: initial publication has no target.
            raise ctypes.WinError(error)
    os.replace(source, target)


def transient_sharing_error(error):
    # Windows may report ACCESS_DENIED instead of SHARING_VIOLATION when
    # replacing a destination opened by a reader without FILE_SHARE_DELETE.
    # ReplaceFileW may instead report that it could not remove the old file;
    # both original names remain intact, so the replacement can be retried.
    return os.name == 'nt' and getattr(error, 'winerror', None) in (5, 32, 33, 1175)


def atomic_json(path, value):
    """Publish complete JSON, retry briefly for readers, and propagate failure."""
    path = Path(path)
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(6):
            try:
                _replace(temporary, path)
                return
            except OSError as exc:
                if not transient_sharing_error(exc) or attempt == 5:
                    raise
                time.sleep(.01 * 2 ** attempt)
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)


def read_json(path):
    """Read one snapshot while allowing the writer to replace its path."""
    if os.name != 'nt':
        with open(path, encoding='utf-8') as stream:
            return json.load(stream)

    # GENERIC_READ, FILE_SHARE_READ | WRITE | DELETE, OPEN_EXISTING.
    handle = _kernel.CreateFileW(str(Path(path)), 0x80000000, 7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _kernel.CloseHandle(handle)
        raise
    with os.fdopen(descriptor, 'r', encoding='utf-8') as stream:
        return json.load(stream)
