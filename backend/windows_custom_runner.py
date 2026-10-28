"""Native Windows LPAC worker with a bounded, kill-on-close job and pipe I/O.

The AppContainer profile is registered and made read-only. A dedicated copy of Python's
standard library and trusted worker files receives the package SID's read/execute
ACE. No project, home, dataset, or parent directory permissions are changed.
"""

import ctypes
import contextlib
from ctypes import wintypes
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import winreg

from .custom_runner import CustomRunner, MAX_MESSAGE
from .windows_custom_worker import (ExtendedLimits, SidAndAttributes,
                                    registry_capability, verify_isolation)


_stage_lock = threading.Lock()
_profile_lock = threading.Lock()
_manifests = {}
_kernel = ctypes.WinDLL('kernel32', use_last_error=True)
_security = ctypes.WinDLL('advapi32', use_last_error=True)
_userenv = ctypes.WinDLL('userenv', use_last_error=True)


class SecurityAttributes(ctypes.Structure):
    _fields_ = [('length', wintypes.DWORD), ('descriptor', ctypes.c_void_p),
                ('inherit', wintypes.BOOL)]


class StartupInfo(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('reserved', wintypes.LPWSTR),
                ('desktop', wintypes.LPWSTR), ('title', wintypes.LPWSTR),
                ('x', wintypes.DWORD), ('y', wintypes.DWORD),
                ('width', wintypes.DWORD), ('height', wintypes.DWORD),
                ('chars_x', wintypes.DWORD), ('chars_y', wintypes.DWORD),
                ('fill', wintypes.DWORD), ('flags', wintypes.DWORD),
                ('show', wintypes.WORD), ('reserved_count', wintypes.WORD),
                ('reserved_ptr', ctypes.c_void_p), ('stdin', wintypes.HANDLE),
                ('stdout', wintypes.HANDLE), ('stderr', wintypes.HANDLE)]


class StartupInfoEx(ctypes.Structure):
    _fields_ = [('startup', StartupInfo), ('attributes', ctypes.c_void_p)]


class ProcessInformation(ctypes.Structure):
    _fields_ = [('process', wintypes.HANDLE), ('thread', wintypes.HANDLE),
                ('pid', wintypes.DWORD), ('tid', wintypes.DWORD)]


class SecurityCapabilities(ctypes.Structure):
    _fields_ = [('sid', ctypes.c_void_p), ('capabilities', ctypes.c_void_p),
                ('count', wintypes.DWORD), ('reserved', wintypes.DWORD)]


class Trustee(ctypes.Structure):
    _fields_ = [('multiple', ctypes.c_void_p), ('operation', ctypes.c_int),
                ('form', ctypes.c_int), ('kind', ctypes.c_int), ('sid', ctypes.c_void_p)]


class ExplicitAccess(ctypes.Structure):
    _fields_ = [('permissions', wintypes.DWORD), ('mode', ctypes.c_int),
                ('inheritance', wintypes.DWORD), ('trustee', Trustee)]


class AccessControlList(ctypes.Structure):
    _fields_ = [('revision', ctypes.c_ubyte), ('reserved', ctypes.c_ubyte),
                ('size', wintypes.WORD), ('ace_count', wintypes.WORD),
                ('reserved2', wintypes.WORD)]


class AccessDeniedAce(ctypes.Structure):
    _fields_ = [('type', ctypes.c_ubyte), ('flags', ctypes.c_ubyte),
                ('size', wintypes.WORD), ('mask', wintypes.DWORD)]


class ThreadEntry(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('usage', wintypes.DWORD),
                ('tid', wintypes.DWORD), ('pid', wintypes.DWORD),
                ('base_priority', wintypes.LONG), ('delta_priority', wintypes.LONG),
                ('flags', wintypes.DWORD)]


def _declare():
    signatures = {
        'CloseHandle': ([wintypes.HANDLE], wintypes.BOOL),
        'CreatePipe': ([ctypes.POINTER(wintypes.HANDLE), ctypes.POINTER(wintypes.HANDLE),
                        ctypes.POINTER(SecurityAttributes), wintypes.DWORD], wintypes.BOOL),
        'SetHandleInformation': ([wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD], wintypes.BOOL),
        'CreateJobObjectW': ([ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
        'SetInformationJobObject': ([wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                     wintypes.DWORD], wintypes.BOOL),
        'AssignProcessToJobObject': ([wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
        'TerminateJobObject': ([wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
        'TerminateProcess': ([wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
        'ResumeThread': ([wintypes.HANDLE], wintypes.DWORD),
        'WaitForSingleObject': ([wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
        'GetExitCodeProcess': ([wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
        'InitializeProcThreadAttributeList': ([ctypes.c_void_p, wintypes.DWORD,
                                               wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t)], wintypes.BOOL),
        'UpdateProcThreadAttribute': ([ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t,
                                       ctypes.c_void_p, ctypes.c_size_t,
                                       ctypes.c_void_p, ctypes.c_void_p], wintypes.BOOL),
        'DeleteProcThreadAttributeList': ([ctypes.c_void_p], None),
        'CreateProcessW': ([wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p,
                            ctypes.c_void_p, wintypes.BOOL, wintypes.DWORD,
                            ctypes.c_void_p, wintypes.LPCWSTR,
                            ctypes.POINTER(StartupInfoEx), ctypes.POINTER(ProcessInformation)], wintypes.BOOL),
        'LocalFree': ([ctypes.c_void_p], ctypes.c_void_p),
        'GetCurrentProcess': ([], wintypes.HANDLE),
        'CreateToolhelp32Snapshot': ([wintypes.DWORD, wintypes.DWORD], wintypes.HANDLE),
        'Thread32First': ([wintypes.HANDLE, ctypes.POINTER(ThreadEntry)], wintypes.BOOL),
        'Thread32Next': ([wintypes.HANDLE, ctypes.POINTER(ThreadEntry)], wintypes.BOOL),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(_kernel, name)
        function.argtypes, function.restype = arguments, result
    _userenv.DeriveAppContainerSidFromAppContainerName.argtypes = [wintypes.LPCWSTR,
                                                                 ctypes.POINTER(ctypes.c_void_p)]
    _userenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_long
    _security.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    _security.ConvertSidToStringSidW.restype = wintypes.BOOL
    _security.FreeSid.argtypes = [ctypes.c_void_p]
    _security.FreeSid.restype = ctypes.c_void_p
    _userenv.CreateAppContainerProfile.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR,
        wintypes.LPCWSTR, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
    _userenv.CreateAppContainerProfile.restype = ctypes.c_long
    _userenv.GetAppContainerFolderPath.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.LPWSTR)]
    _userenv.GetAppContainerFolderPath.restype = ctypes.c_long


_declare()


def _check(value):
    if not value:
        raise ctypes.WinError(ctypes.get_last_error())
    return value


def _object_security(sid_text):
    """Deny sibling workers sensitive rights, including at process creation."""
    _security.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    _security.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                              wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    _security.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [wintypes.LPCWSTR,
        wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    token, size = wintypes.HANDLE(), wintypes.DWORD()
    _check(_security.OpenProcessToken(_kernel.GetCurrentProcess(), 8, ctypes.byref(token)))
    owner_text = wintypes.LPWSTR()
    descriptors = []
    try:
        buffer = ctypes.create_string_buffer(1024)
        _check(_security.GetTokenInformation(token, 1, buffer, len(buffer), ctypes.byref(size)))
        owner = ctypes.c_void_p.from_buffer(buffer)
        _check(_security.ConvertSidToStringSidW(owner, ctypes.byref(owner_text)))
        # Keep QUERY_INFORMATION, QUERY_LIMITED_INFORMATION, READ_CONTROL and
        # SYNCHRONIZE. Existing broker handles retain full control.
        process_deny = (0x1 | 0x2 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 |
                        0x100 | 0x200 | 0x800 | 0x10000 | 0x40000 | 0x80000)
        thread_deny = (0x1 | 0x2 | 0x8 | 0x10 | 0x20 | 0x80 | 0x100 |
                       0x200 | 0x400 | 0x1000 | 0x10000 | 0x40000 | 0x80000)
        for mask in (process_deny, thread_deny, 0x10000000):
            descriptor = ctypes.c_void_p()
            sddl = (f'D:P(D;;0x{mask:x};;;{sid_text})'
                    f'(A;;GA;;;{owner_text.value})(A;;GA;;;SY)')
            _check(_security.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1,
                                                                                  ctypes.byref(descriptor), None))
            descriptors.append(descriptor)
        return descriptors
    except BaseException:
        for descriptor in descriptors:
            _kernel.LocalFree(descriptor)
        raise
    finally:
        if owner_text:
            _kernel.LocalFree(owner_text)
        _kernel.CloseHandle(token)


def _default_object_security(process, descriptor):
    _security.GetSecurityDescriptorDacl.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.BOOL),
                                                    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.BOOL)]
    _security.SetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    present, defaulted, acl = wintypes.BOOL(), wintypes.BOOL(), ctypes.c_void_p()
    _check(_security.GetSecurityDescriptorDacl(descriptor, ctypes.byref(present), ctypes.byref(acl),
                                               ctypes.byref(defaulted)))
    token = wintypes.HANDLE()
    _check(_security.OpenProcessToken(process, 0x80, ctypes.byref(token)))
    try:
        _check(_security.SetTokenInformation(token, 6, ctypes.byref(acl), ctypes.sizeof(acl)))
    finally:
        _kernel.CloseHandle(token)


_ntdll = ctypes.WinDLL('ntdll')
_ntdll.NtQuerySystemInformation.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
                                            ctypes.POINTER(ctypes.c_ulong)]
_ntdll.NtQuerySystemInformation.restype = ctypes.c_long
# x64 SYSTEM_PROCESS_INFORMATION / SYSTEM_THREAD_INFORMATION layouts (winternl.h).
_PROCESS_INFO_SIZE, _PROCESS_THREADS, _PROCESS_ID = 0x100, 0x4, 0x50
_THREAD_INFO_SIZE, _THREAD_ID = 0x50, 0x30
_process_buffer = [ctypes.create_string_buffer(1 << 20)]
_process_lock = threading.Lock()


def _thread_ids(pid):
    """Thread IDs of one process from a single SystemProcessInformation query.

    Same result as the Toolhelp snapshot below, which walks every thread on the
    machine through per-entry ctypes calls (about 30 ms per custom-node frame).
    """
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return _thread_ids_toolhelp(pid)
    with _process_lock:
        return _query_thread_ids(pid)


def _query_thread_ids(pid):
    needed = ctypes.c_ulong()
    while True:
        buffer = _process_buffer[0]
        status = _ntdll.NtQuerySystemInformation(5, buffer, len(buffer), ctypes.byref(needed)) & 0xffffffff
        if status != 0xc0000004:  # STATUS_INFO_LENGTH_MISMATCH
            break
        _process_buffer[0] = ctypes.create_string_buffer(max(needed.value, len(buffer)) + (1 << 18))
    if status != 0:
        raise OSError(f'NtQuerySystemInformation failed: 0x{status:08x}')
    view, offset = memoryview(buffer).cast('B'), 0
    while True:
        if int.from_bytes(view[offset + _PROCESS_ID:offset + _PROCESS_ID + 8], 'little') == pid:
            count = int.from_bytes(view[offset + _PROCESS_THREADS:offset + _PROCESS_THREADS + 4], 'little')
            base = offset + _PROCESS_INFO_SIZE + _THREAD_ID
            return {int.from_bytes(view[base + i * _THREAD_INFO_SIZE:base + i * _THREAD_INFO_SIZE + 8], 'little')
                    for i in range(count)}
        step = int.from_bytes(view[offset:offset + 4], 'little')
        if not step:
            return set()
        offset += step


def _thread_ids_toolhelp(pid):
    snapshot = _kernel.CreateToolhelp32Snapshot(4, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = ThreadEntry()
        entry.size = ctypes.sizeof(entry)
        identities = set()
        result = _kernel.Thread32First(snapshot, ctypes.byref(entry))
        while result:
            if entry.pid == pid:
                identities.add(entry.tid)
            result = _kernel.Thread32Next(snapshot, ctypes.byref(entry))
        if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ctypes.WinError(ctypes.get_last_error())
        return identities
    finally:
        _kernel.CloseHandle(snapshot)


def _sid():
    sid = ctypes.c_void_p()
    # A distinct package identity per checkout; its storage is denied writes below.
    identity = hashlib.sha256(str(Path(__file__).resolve()).encode()).hexdigest()[:24]
    moniker = 'InspectFlow.CustomPython.' + identity
    result = _userenv.CreateAppContainerProfile(moniker, moniker,
        'Isolated standard-library Python custom nodes', None, 0, ctypes.byref(sid))
    if result & 0xffffffff == 0x800700b7:
        result = _userenv.DeriveAppContainerSidFromAppContainerName(moniker, ctypes.byref(sid))
    if result:
        raise OSError(f'Cannot derive AppContainer identity: 0x{result & 0xffffffff:08x}')
    text = wintypes.LPWSTR()
    try:
        _check(_security.ConvertSidToStringSidW(sid, ctypes.byref(text)))
        _restrict_profile(text.value, sid, moniker)
        return sid, text.value
    finally:
        if text:
            _kernel.LocalFree(text)


def _restrict_profile(sid_text, sid, moniker):
    location = wintypes.LPWSTR()
    result = _userenv.GetAppContainerFolderPath(sid_text, ctypes.byref(location))
    if result:
        raise OSError('Cannot locate isolated AppContainer profile')
    try:
        # Repeated /deny /T calls append duplicate ACEs to every profile
        # directory. Eventually Windows refuses to create another ACL. Check
        # each existing entry and add a direct deny only where it is missing.
        with _profile_lock:
            pending = [Path(location.value)]
            while pending:
                path = pending.pop()
                metadata = path.lstat()
                if metadata.st_file_attributes & 0x400:
                    raise ValueError('AppContainer profile 不可含 reparse point')
                directory = path.is_dir()
                if not _has_access_ace(path, sid, directory, 1, 0x1d0156):
                    rights = '(OI)(CI)(W,D,DC,WDAC,WO)' if directory else '(W,D,DC,WDAC,WO)'
                    completed = subprocess.run([
                        str(Path(os.environ['SystemRoot']) / 'System32' / 'icacls.exe'),
                        str(path), '/deny', f'*{sid_text}:{rights}', '/Q'],
                        capture_output=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
                    if completed.returncode or not _has_access_ace(path, sid, directory, 1, 0x1d0156):
                        raise OSError('Cannot deny AppContainer profile writes: ' + str(path) +
                                      ': ' + completed.stderr.decode(errors='replace')[:1000])
                if directory:
                    with os.scandir(path) as entries:
                        pending.extend(Path(entry.path) for entry in entries)
    finally:
        ole = ctypes.WinDLL('ole32')
        ole.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        ole.CoTaskMemFree(location)
    # Register and deny writes to the profile's own registry store too. Otherwise
    # GetAppContainerRegistryLocation can lazily create a writable private hive.
    key_path = ('Software\\Classes\\Local Settings\\Software\\Microsoft\\Windows\\'
                'CurrentVersion\\AppContainer\\Storage\\' + moniker)
    _security.GetSecurityInfo.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.DWORD,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p)]
    _security.SetEntriesInAclW.argtypes = [wintypes.ULONG, ctypes.POINTER(ExplicitAccess),
                                          ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    _security.SetSecurityInfo.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.DWORD,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    _security.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
    descriptor, old_acl, new_acl, world = (ctypes.c_void_p() for _ in range(4))
    _check(_security.ConvertStringSidToSidW('S-1-1-0', ctypes.byref(world)))
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_READ | 0x40000)
    except FileNotFoundError:
        key = winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_ALL_ACCESS)
    with key:
        try:
            error = _security.GetSecurityInfo(int(key), 4, 4, None, None, ctypes.byref(old_acl),
                                               None, ctypes.byref(descriptor))
            if error:
                raise ctypes.WinError(error)
            deny = ExplicitAccess(0xd0006, 3, 2, Trustee(None, 0, 0, 0, world))
            error = _security.SetEntriesInAclW(1, ctypes.byref(deny), old_acl, ctypes.byref(new_acl))
            if error:
                raise ctypes.WinError(error)
            error = _security.SetSecurityInfo(int(key), 4, 4, None, None, new_acl, None)
            if error:
                raise ctypes.WinError(error)
        finally:
            if new_acl:
                _kernel.LocalFree(new_acl)
            if descriptor:
                _kernel.LocalFree(descriptor)
            _kernel.LocalFree(world)


def _has_access_ace(path, sid, directory, ace_type, required_mask):
    _security.GetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, ctypes.c_int,
        wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p)]
    _security.GetNamedSecurityInfoW.restype = wintypes.DWORD
    _security.GetAce.argtypes = [ctypes.c_void_p, wintypes.DWORD,
                                ctypes.POINTER(ctypes.c_void_p)]
    _security.GetAce.restype = wintypes.BOOL
    _security.EqualSid.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _security.EqualSid.restype = wintypes.BOOL
    acl, descriptor = ctypes.c_void_p(), ctypes.c_void_p()
    error = _security.GetNamedSecurityInfoW(str(path), 1, 4, None, None,
                                            ctypes.byref(acl), None,
                                            ctypes.byref(descriptor))
    if error:
        raise ctypes.WinError(error)
    try:
        if not acl:
            return False
        count = ctypes.cast(acl, ctypes.POINTER(AccessControlList)).contents.ace_count
        for index in range(count):
            entry = ctypes.c_void_p()
            _check(_security.GetAce(acl, index, ctypes.byref(entry)))
            ace = ctypes.cast(entry, ctypes.POINTER(AccessDeniedAce)).contents
            if (ace.type == ace_type and
                    (not directory or not ace.flags & 0x10) and
                    ace.mask & required_mask == required_mask and
                    (not directory or ace.flags & 0x3 == 0x3) and
                    _security.EqualSid(ctypes.c_void_p(entry.value + 8), sid)):
                return True
        return False
    finally:
        if descriptor:
            _kernel.LocalFree(descriptor)


def _runtime(sid_text, sid):
    if sys.version_info[:2] != (3, 12):
        raise ValueError('Windows 自訂節點需要 Python 3.12')
    base = Path(sys.base_prefix).resolve()
    sources = [Path(__file__).with_name(name) for name in
               ('custom_worker.py', 'windows_custom_worker.py')]
    fingerprint = hashlib.sha256(('windows-lpac-v3' + str(base) + sys.version + sid_text).encode())
    for source in sources:
        fingerprint.update(source.read_bytes())
    directory = Path(os.getenv('INSPECTFLOW_DATA', Path(__file__).resolve().parents[1] / 'data')).absolute()
    _plain_path(directory)
    directory = directory / 'custom-python'
    _plain_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with _stage_lock:
        identity = fingerprint.hexdigest()
        if identity not in _manifests:
            entries = {'python.exe': base / 'python.exe'}
            entries.update({path.name: path for path in base.glob('*.dll')})
            for folder in ('Lib', 'DLLs'):
                for root, dirs, files in os.walk(base / folder):
                    dirs[:] = [name for name in dirs if name not in ('site-packages', '__pycache__', 'test', 'tests')]
                    for name in files:
                        if name.endswith('.pyc'):
                            continue
                        source = Path(root) / name
                        entries[source.relative_to(base).as_posix()] = source
            entries.update({source.name: source for source in sources})
            manifest = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in entries.items()}
            manifest['python312._pth'] = hashlib.sha256(b'Lib\nDLLs\n.\n').hexdigest()
            _manifests[identity] = json.dumps(manifest, sort_keys=True, separators=(',', ':'))
        encoded_manifest = _manifests[identity]
        fingerprint.update(encoded_manifest.encode())
        prefix = 'windows-' + fingerprint.hexdigest()[:20]
        # Include the former deterministic cache name for existing installations.
        # Each new builder owns a unique directory, including across processes.
        # Only a published marker makes a directory eligible for reuse.
        candidates = [directory / prefix, *sorted(directory.glob(prefix + '-*'))]
        for stage in candidates:
            _plain_path(stage)
            if (stage / '.ready').is_file():
                _verify_runtime(stage, encoded_manifest)
                _runtime_acl(stage, sid_text, sid)
                return stage
        temporary = Path(tempfile.mkdtemp(prefix=prefix + '-', dir=directory))
        published = False
        try:
            shutil.copy2(base / 'python.exe', temporary / 'python.exe')
            for dll in base.glob('*.dll'):
                shutil.copy2(dll, temporary / dll.name)
            for folder in ('Lib', 'DLLs'):
                shutil.copytree(base / folder, temporary / folder,
                                ignore=shutil.ignore_patterns('site-packages', '__pycache__', '*.pyc', 'test', 'tests'))
            for source in sources:
                shutil.copy2(source, temporary / source.name)
            (temporary / 'python312._pth').write_bytes(b'Lib\nDLLs\n.\n')
            # Only this newly-created runtime tree gets read/execute access.
            _verify_runtime(temporary, encoded_manifest)
            _runtime_acl(temporary, sid_text, sid, fresh=True)
            # Windows refuses to rename a populated directory while a watcher
            # holds one of its children open. Publish only a small marker after
            # hashing and ACL enforcement, without moving the runtime tree.
            marker = temporary / '.ready.tmp'
            marker.write_text(encoded_manifest, encoding='ascii')
            marker.replace(temporary / '.ready')
            _runtime_acl(temporary, sid_text, sid)
            published = True
            return temporary
        finally:
            if not published and temporary.exists() and temporary.resolve().parent == directory.resolve():
                shutil.rmtree(temporary)


def _plain_path(path):
    """Never follow a configured/staged junction or symlink for reads or ACL edits."""
    for candidate in (path, *path.parents):
        try:
            metadata = candidate.lstat()
        except FileNotFoundError:
            continue
        if metadata.st_file_attributes & 0x400:
            raise ValueError('Windows runner runtime 路徑不可含 junction / symlink / reparse point')


def _verify_runtime(stage, encoded_manifest):
    _plain_path(stage)
    manifest = json.loads(encoded_manifest)
    found = set()
    pending = [stage]
    while pending:
        directory = pending.pop()
        for path in directory.iterdir():
            metadata = path.lstat()
            if metadata.st_file_attributes & 0x400:
                raise ValueError('Windows runner runtime 不可含 reparse point')
            if path.is_dir():
                pending.append(path)
                continue
            if metadata.st_nlink != 1:
                raise ValueError('Windows runner runtime 不可含 hard link')
            name = path.relative_to(stage).as_posix()
            if name == '.ready':
                if path.read_text(encoding='ascii') != encoded_manifest:
                    raise ValueError('Windows runner runtime manifest 不符')
                continue
            if name not in manifest or hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
                raise ValueError('Windows runner runtime 完整性檢查失敗: ' + name)
            found.add(name)
    if found != set(manifest):
        raise ValueError('Windows runner runtime 缺少必要檔案')


def _runtime_acl(stage, sid_text, sid, fresh=False):
    tool = str(Path(os.environ['SystemRoot']) / 'System32' / 'icacls.exe')
    if fresh:
        # This tree was just copied and will be discarded if ACL setup fails.
        completed = subprocess.run([tool, str(stage), '/grant:r',
            f'*{sid_text}:(OI)(CI)(RX)', '/deny',
            f'*{sid_text}:(OI)(CI)(W,D,DC,WDAC,WO)', '/T', '/Q'],
            capture_output=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        if completed.returncode:
            raise OSError('Cannot enforce read-only AppContainer runtime access: ' +
                          completed.stderr.decode(errors='replace')[:1000])
    # A cached stage can be used by many health checks and workflow sessions.
    # Verify each ACE and repair only a missing one; /deny /T is not idempotent.
    pending = [stage]
    while pending:
        path = pending.pop()
        metadata = path.lstat()
        if metadata.st_file_attributes & 0x400:
            raise ValueError('Windows runner runtime 不可含 reparse point')
        directory = path.is_dir()
        grant = _has_access_ace(path, sid, directory, 0, 0x1200a9)
        deny = _has_access_ace(path, sid, directory, 1, 0x1d0156)
        if not grant or not deny:
            command = [tool, str(path)]
            suffix = '(OI)(CI)' if directory else ''
            if not grant:
                command.extend(['/grant:r', f'*{sid_text}:{suffix}(RX)'])
            if not deny:
                command.extend(['/deny', f'*{sid_text}:{suffix}(W,D,DC,WDAC,WO)'])
            completed = subprocess.run(command + ['/Q'], capture_output=True,
                timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
            if (completed.returncode or
                    not _has_access_ace(path, sid, directory, 0, 0x1200a9) or
                    not _has_access_ace(path, sid, directory, 1, 0x1d0156)):
                raise OSError('Cannot enforce read-only AppContainer runtime access: ' +
                              str(path) + ': ' + completed.stderr.decode(errors='replace')[:1000])
        if directory:
            with os.scandir(path) as entries:
                pending.extend(Path(entry.path) for entry in entries)


class WindowsProcess:
    def __init__(self, handle, job, pid, tid, streams):
        self.handle, self.job, self.pid, self.tid = handle, job, pid, tid
        self.stdin, self.stdout, self.stderr = streams
        self.returncode = None

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        code = wintypes.DWORD()
        _check(_kernel.GetExitCodeProcess(self.handle, ctypes.byref(code)))
        if code.value != 259:
            self.returncode = code.value
        return self.returncode

    def stop(self):
        if self.job:
            _check(_kernel.TerminateJobObject(self.job, 1))
        if self.handle:
            if _kernel.WaitForSingleObject(self.handle, 2000) != 0:
                raise OSError('Isolated Windows worker did not terminate')
            self.poll()

    def release(self):
        for name in ('handle', 'job'):
            handle = getattr(self, name)
            if handle:
                _kernel.CloseHandle(handle)
                setattr(self, name, None)


def _launch(stage, sid, sid_text):
    inherited, parents, streams = [], [], []
    job, attributes, initialized = None, None, False
    info = ProcessInformation()
    descriptors = _object_security(sid_text)
    attributes_size = ctypes.c_size_t()
    try:
        for index in range(3):
            read, write = wintypes.HANDLE(), wintypes.HANDLE()
            security = SecurityAttributes(ctypes.sizeof(SecurityAttributes), None, True)
            _check(_kernel.CreatePipe(ctypes.byref(read), ctypes.byref(write), ctypes.byref(security), 0))
            child, parent = (read.value, write.value) if index == 0 else (write.value, read.value)
            inherited.append(child)
            parents.append(parent)
            _check(_kernel.SetHandleInformation(parent, 1, 0))
        job = _check(_kernel.CreateJobObjectW(None, None))
        limits = ExtendedLimits()
        limits.basic.flags = 0x8 | 0x100 | 0x2000 | 0x400
        limits.basic.active_processes = 1
        limits.process_memory = 256 * 1024 * 1024
        _check(_kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
        ui = wintypes.DWORD(0xff)
        _check(_kernel.SetInformationJobObject(job, 4, ctypes.byref(ui), ctypes.sizeof(ui)))
        capability = registry_capability()
        capabilities = (SidAndAttributes * 1)(SidAndAttributes(ctypes.addressof(capability), 4))
        values = [(0x20009, SecurityCapabilities(sid, ctypes.addressof(capabilities), 1, 0)),
                  (0x2000f, wintypes.DWORD(1)),  # LPAC opt out of ALL APPLICATION PACKAGES
                  (0x20002, (wintypes.HANDLE * 3)(*inherited)),
                  (0x2000e, wintypes.DWORD(1))]  # prohibit child creation
        _kernel.InitializeProcThreadAttributeList(None, len(values), 0, ctypes.byref(attributes_size))
        attributes = ctypes.create_string_buffer(attributes_size.value)
        _check(_kernel.InitializeProcThreadAttributeList(attributes, len(values), 0, ctypes.byref(attributes_size)))
        initialized = True
        for kind, value in values:
            _check(_kernel.UpdateProcThreadAttribute(attributes, 0, kind, ctypes.byref(value),
                                                      ctypes.sizeof(value), None, None))
        startup = StartupInfoEx()
        startup.startup.cb = ctypes.sizeof(startup)
        startup.startup.flags = 0x100  # STARTF_USESTDHANDLES
        startup.startup.stdin, startup.startup.stdout, startup.startup.stderr = inherited
        startup.attributes = ctypes.addressof(attributes)
        executable = str(stage / 'python.exe')
        command = ctypes.create_unicode_buffer(subprocess.list2cmdline(
            [executable, '-I', '-S', '-B', '-u', '-X', 'utf8', str(stage / 'custom_worker.py')]))
        # No API keys, PATH, PYTHONPATH, home, or project variables are inherited.
        variables = {'SystemRoot': os.environ['SystemRoot'], 'windir': os.environ['SystemRoot'],
                     'APPDATA': str(stage), 'LOCALAPPDATA': str(stage), 'USERPROFILE': str(stage),
                     'TEMP': str(stage), 'TMP': str(stage), 'PYTHONIOENCODING': 'utf-8'}
        environment = ctypes.create_unicode_buffer('\0'.join(
            key + '=' + value for key, value in sorted(variables.items(), key=lambda item: item[0].upper())) + '\0\0')
        flags = 0x80000 | 0x4 | 0x400 | 0x8  # extended, suspended, unicode, detached
        process_security = SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptors[0], False)
        thread_security = SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptors[1], False)
        _check(_kernel.CreateProcessW(executable, command, ctypes.byref(process_security),
                                      ctypes.byref(thread_security), True, flags,
                                      environment, str(stage), ctypes.byref(startup), ctypes.byref(info)))
        _check(_kernel.AssignProcessToJobObject(job, info.process))
        _default_object_security(info.process, descriptors[2])
        verify_isolation(info.process, job)
        if _kernel.ResumeThread(info.thread) == 0xffffffff:
            raise ctypes.WinError(ctypes.get_last_error())
        for index, handle in enumerate(parents):
            descriptor = msvcrt.open_osfhandle(handle, os.O_BINARY | (os.O_WRONLY if index == 0 else os.O_RDONLY))
            parents[index] = None
            streams.append(os.fdopen(descriptor, 'wb' if index == 0 else 'rb', buffering=0))
        result = WindowsProcess(info.process, job, info.pid, info.tid, streams)
        info.process, job, streams = None, None, []
        return result
    finally:
        if info.process:
            _kernel.TerminateProcess(info.process, 1)
            _kernel.WaitForSingleObject(info.process, 2000)
            _kernel.CloseHandle(info.process)
        if info.thread:
            _kernel.CloseHandle(info.thread)
        if job:
            _kernel.CloseHandle(job)
        if initialized:
            _kernel.DeleteProcThreadAttributeList(attributes)
        for handle in inherited + parents:
            if handle:
                _kernel.CloseHandle(handle)
        for stream in streams:
            stream.close()
        for descriptor in descriptors:
            _kernel.LocalFree(descriptor)


class WindowsCustomRunner(CustomRunner):
    def __init__(self, timeout=2.0):
        self.timeout = min(max(float(timeout), .05), 10.0)
        self.process = None
        self._lock = threading.RLock()
        self._condition = threading.Condition()
        self._buffer, self._stderr = bytearray(), bytearray()
        self._error = None
        self._threads = []
        self._writes = queue.Queue(maxsize=1)
        self._closed = threading.Event()
        if os.getenv('INSPECTFLOW_CUSTOM_RUNNER', 'auto') not in ('auto', 'windows-appcontainer'):
            raise ValueError('Windows 自訂節點隔離已停用；runner 必須為 auto 或 windows-appcontainer')
        sid = None
        try:
            sid, sid_text = _sid()
            self.process = _launch(_runtime(sid_text, sid), sid, sid_text)
            for stream, kind in ((self.process.stdout, 'stdout'), (self.process.stderr, 'stderr')):
                thread = threading.Thread(target=self._reader, args=(stream, kind), daemon=True,
                                          name='custom-node-' + kind)
                self._threads.append(thread)
                thread.start()
            thread = threading.Thread(target=self._writer, daemon=True, name='custom-node-stdin')
            self._threads.append(thread)
            thread.start()
            hello = self._read(5.0)
            if hello.get('ready') is not True or hello.get('isolation') != 'windows-appcontainer':
                raise ValueError('Windows 隔離 runner 未完成初始化')
            # Windows' DLL loader starts several OS worker threads even before
            # Python executes. Their IDs form the trusted startup baseline;
            # they may exit later, but custom code may not leave new threads.
            self._startup_threads = _thread_ids(self.process.pid)
            if self.process.tid not in self._startup_threads:
                raise ValueError('Windows runner 主執行緒未就緒')
        except Exception as exc:
            self.close()
            raise ValueError(f'Windows 隔離 runner 無法啟動: {exc}') from exc
        finally:
            if sid:
                _security.FreeSid(sid)

    def run(self, definition, payload, state, params):
        # Keep the boundary check inside the same serialization as the ABI
        # exchange, before another caller can submit work or commit state.
        with self._lock:
            result = super().run(definition, payload, state, params)
            try:
                current = _thread_ids(self.process.pid) if self.process else set()
                if not self.process or self.process.tid not in current or not current <= self._startup_threads:
                    raise ValueError('Windows 自訂節點不可保留背景執行緒 (threads)')
            except Exception:
                self.close()
                raise
            return result

    def _reader(self, stream, kind):
        try:
            while not self._closed.is_set():
                chunk = stream.read(65536)
                with self._condition:
                    if not chunk:
                        if kind == 'stdout':
                            self._error = '隔離 runner 已停止'
                        self._condition.notify_all()
                        return
                    target = self._buffer if kind == 'stdout' else self._stderr
                    limit = MAX_MESSAGE if kind == 'stdout' else 16384
                    if len(target) + len(chunk) > limit:
                        self._error = '隔離 runner 輸出超過大小上限'
                        self._condition.notify_all()
                        return
                    target.extend(chunk)
                    self._condition.notify_all()
        except (OSError, ValueError) as exc:
            with self._condition:
                if not self._closed.is_set():
                    self._error = f'隔離 runner 讀取失敗: {exc}'
                self._condition.notify_all()

    def _writer(self):
        while not self._closed.is_set():
            try:
                request = self._writes.get(timeout=.1)
            except queue.Empty:
                continue
            if request is None:
                return
            encoded, finished, errors = request
            try:
                view = memoryview(encoded)
                while view:
                    written = self.process.stdin.write(view[:65536])
                    if not written:
                        raise OSError('Isolated stdin closed')
                    view = view[written:]
            except (OSError, ValueError, AttributeError) as exc:
                errors.append(exc)
            finally:
                finished.set()

    def _read(self, timeout):
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                if self._error:
                    raise ValueError(self._error + ': ' + self._stderr.decode(errors='replace')[:2000])
                if b'\n' in self._buffer:
                    line, _, tail = self._buffer.partition(b'\n')
                    self._buffer = bytearray(tail)
                    try:
                        value = json.loads(line)
                    except (ValueError, UnicodeError) as exc:
                        raise ValueError('隔離 runner 回傳無效 JSON') from exc
                    if not isinstance(value, dict):
                        raise ValueError('隔離 runner 回傳無效訊息')
                    return value
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError(f'自訂節點執行逾時 (timeout {timeout:g}s)')
                self._condition.wait(remaining)

    def _write(self, encoded, deadline):
        finished, errors = threading.Event(), []
        self._writes.put_nowait((encoded, finished, errors))
        if not finished.wait(max(0, deadline - time.monotonic())):
            raise ValueError(f'自訂節點通訊逾時 (timeout {self.timeout:g}s)')
        if errors:
            raise ValueError(f'隔離 runner 寫入失敗: {errors[0]}')

    def close(self):
        process, self.process = self.process, None
        self._closed.set()
        try:
            if process:
                process.stop()
        finally:
            # Closing the non-inherited job handle is also the fail-safe if an
            # explicit termination/wait unexpectedly fails.
            if process:
                process.release()
            with contextlib.suppress(queue.Full):
                self._writes.put_nowait(None)
            for thread in self._threads:
                thread.join(timeout=1)
            if process:
                for stream in (process.stdin, process.stdout, process.stderr):
                    with contextlib.suppress(OSError, ValueError):
                        stream.close()
