"""Trusted JSON worker, launched ONLY inside the custom runner's Linux sandbox."""

import contextlib
import ctypes
import errno
import hashlib
import json
import os
import sys
import traceback


def restrict_process():
    if os.name == 'nt':
        from windows_custom_worker import verify_isolation
        verify_isolation()
        return
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
    # Kernel enforcement supplements the filesystem/network/user namespaces.
    # Applied after starting Python: user code cannot spawn or replace processes.
    seccomp = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                       ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    policy = seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not policy:
        raise RuntimeError('Cannot initialize seccomp')
    try:
        for name in ('clone', 'clone3', 'fork', 'vfork', 'execve', 'execveat',
                     'unshare', 'setns', 'mount', 'umount2', 'ptrace',
                     'socket', 'socketpair', 'bpf', 'keyctl', 'userfaultfd'):
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and seccomp.seccomp_rule_add(
                    policy, 0x00050000 | errno.EPERM, number, 0) != 0:
                raise RuntimeError('Cannot restrict syscall: ' + name)
        if seccomp.seccomp_load(policy) != 0:
            raise RuntimeError('Cannot load seccomp policy')
    finally:
        seccomp.seccomp_release(policy)


class CapturedLog:
    def __init__(self):
        self.value = ''

    def write(self, value):
        self.value += str(value)[:max(0, 8192 - len(self.value))]
        return len(value)

    def flush(self):
        pass


def main():
    restrict_process()
    output = sys.stdout
    output.write(json.dumps({'ready': True,
        'uid': os.getuid() if hasattr(os, 'getuid') else None,
        'isolation': 'windows-appcontainer' if os.name == 'nt' else 'bwrap'}) + '\n')
    output.flush()
    compiled = {}
    for line in sys.stdin:
        if len(line.encode('utf-8')) > 4 * 1024 * 1024:
            raise ValueError('Request exceeds limit')
        log = CapturedLog()
        try:
            request = json.loads(line)
            source = request['code']
            digest = hashlib.sha256(source.encode()).hexdigest()
            if digest != request['code_hash']:
                raise ValueError('Code hash mismatch')
            if digest not in compiled:
                if len(compiled) >= 64:
                    compiled.clear()
                compiled[digest] = compile(source, '<custom-node>', 'exec')
            # Explicit state is the sole supported persistence mechanism.
            namespace = {'__name__': '__custom_node__'}
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                exec(compiled[digest], namespace)
                result = namespace['run'](request['payload'], request['state'], request['params'])
            response = {'ok': True, 'result': result, 'log': log.value}
            encoded = json.dumps(response, ensure_ascii=False, allow_nan=False)
            if len(encoded.encode()) > 4 * 1024 * 1024:
                raise ValueError('Node result exceeds 4 MiB')
        except BaseException as exc:
            frames = traceback.extract_tb(exc.__traceback__)
            frame = next((item for item in reversed(frames) if item.filename == '<custom-node>'), None)
            response = {'ok': False, 'error': f'{type(exc).__name__}: {str(exc)[:2000]}',
                        'line': frame.lineno if frame else getattr(exc, 'lineno', None),
                        'log': log.value}
            encoded = json.dumps(response, ensure_ascii=False)
        output.write(encoded + '\n')
        output.flush()


if __name__ == '__main__':
    main()
