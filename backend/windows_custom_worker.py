"""Verify kernel restrictions before the shared worker accepts any custom code."""

import ctypes
from ctypes import wintypes


class BasicLimits(ctypes.Structure):
    _fields_ = [('process_time', ctypes.c_longlong), ('job_time', ctypes.c_longlong),
                ('flags', wintypes.DWORD), ('min_ws', ctypes.c_size_t),
                ('max_ws', ctypes.c_size_t), ('active_processes', wintypes.DWORD),
                ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD),
                ('scheduling', wintypes.DWORD)]


class IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in
                ('read_ops', 'write_ops', 'other_ops', 'read', 'write', 'other')]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [('basic', BasicLimits), ('io', IoCounters),
                ('process_memory', ctypes.c_size_t), ('job_memory', ctypes.c_size_t),
                ('peak_process_memory', ctypes.c_size_t), ('peak_job_memory', ctypes.c_size_t)]


class UnicodeString(ctypes.Structure):
    _fields_ = [('length', wintypes.USHORT), ('maximum', wintypes.USHORT),
                ('buffer', ctypes.c_void_p)]


class TokenAttribute(ctypes.Structure):
    _fields_ = [('name', UnicodeString), ('value_type', wintypes.USHORT),
                ('reserved', wintypes.USHORT), ('flags', wintypes.DWORD),
                ('count', wintypes.DWORD), ('values', ctypes.c_void_p)]


class TokenAttributes(ctypes.Structure):
    _fields_ = [('version', wintypes.USHORT), ('reserved', wintypes.USHORT),
                ('count', wintypes.DWORD), ('attributes', ctypes.POINTER(TokenAttribute))]


class SidAndAttributes(ctypes.Structure):
    _fields_ = [('sid', ctypes.c_void_p), ('attributes', wintypes.DWORD)]


class TokenGroups(ctypes.Structure):
    _fields_ = [('count', wintypes.DWORD), ('groups', SidAndAttributes * 1)]


def registry_capability():
    """Windows DLL initialization needs registryRead; no network or COM capability."""
    kernel = ctypes.WinDLL('kernelbase', use_last_error=True)
    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel.DeriveCapabilitySidsFromName.argtypes = [wintypes.LPCWSTR,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)), ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)), ctypes.POINTER(wintypes.DWORD)]
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    security.GetLengthSid.argtypes = [ctypes.c_void_p]
    security.GetLengthSid.restype = wintypes.DWORD
    groups, capabilities = ctypes.POINTER(ctypes.c_void_p)(), ctypes.POINTER(ctypes.c_void_p)()
    group_count, capability_count = wintypes.DWORD(), wintypes.DWORD()
    if not kernel.DeriveCapabilitySidsFromName('registryRead', ctypes.byref(groups),
        ctypes.byref(group_count), ctypes.byref(capabilities), ctypes.byref(capability_count)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if capability_count.value != 1:
            raise RuntimeError('Unexpected registryRead capability identity')
        return ctypes.create_string_buffer(ctypes.string_at(capabilities[0],
                                            security.GetLengthSid(capabilities[0])))
    finally:
        for pointer, count in ((groups, group_count.value), (capabilities, capability_count.value)):
            for index in range(count):
                kernel.LocalFree(pointer[index])
            kernel.LocalFree(pointer)


def verify_isolation(process=None, job=None):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    security.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                          ctypes.POINTER(wintypes.HANDLE)]
    security.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                             ctypes.c_void_p, wintypes.DWORD,
                                             ctypes.POINTER(wintypes.DWORD)]
    security.EqualSid.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                 ctypes.c_void_p, wintypes.DWORD,
                                                 ctypes.c_void_p]
    kernel.GetProcessMitigationPolicy.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                   ctypes.c_void_p, ctypes.c_size_t]
    process = process or kernel.GetCurrentProcess()
    token = wintypes.HANDLE()
    if not security.OpenProcessToken(process, 8, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        for kind in (29,):  # TokenIsAppContainer
            value, size = wintypes.DWORD(), wintypes.DWORD()
            if not security.GetTokenInformation(token, kind, ctypes.byref(value),
                                                 ctypes.sizeof(value), ctypes.byref(size)) or value.value != 1:
                raise RuntimeError(f'Worker requires a less-privileged AppContainer token (class {kind}, value {value.value}, error {ctypes.get_last_error()})')
        # The defining LPAC token attribute is supported even on Windows builds
        # that reject the newer TokenIsLessPrivilegedAppContainer query class.
        attributes, size = ctypes.create_string_buffer(8192), wintypes.DWORD()
        if not security.GetTokenInformation(token, 39, attributes, len(attributes), ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        information = TokenAttributes.from_buffer(attributes)
        lpac = False
        for index in range(information.count):
            attribute = information.attributes[index]
            name = ctypes.wstring_at(attribute.name.buffer, attribute.name.length // 2)
            if name == 'WIN://NOALLAPPPKG' and attribute.value_type == 2 and attribute.count == 1:
                lpac = ctypes.cast(attribute.values, ctypes.POINTER(ctypes.c_ulonglong))[0] == 1
        if not lpac:
            raise RuntimeError('Worker requires the LPAC token restriction')
        capabilities, size = ctypes.create_string_buffer(4096), wintypes.DWORD()
        if not security.GetTokenInformation(token, 30, capabilities,
                                             len(capabilities), ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        allowed = registry_capability()
        groups = TokenGroups.from_buffer(capabilities)
        if groups.count != 1 or not security.EqualSid(groups.groups[0].sid, allowed):
            raise RuntimeError('Worker may only have the registryRead runtime capability')
    finally:
        kernel.CloseHandle(token)
    limits = ExtendedLimits()
    if not kernel.QueryInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits), None):
        raise ctypes.WinError(ctypes.get_last_error())
    required = 0x8 | 0x100 | 0x2000  # active process, committed memory, kill on close
    if limits.basic.flags & required != required or limits.basic.active_processes != 1:
        raise RuntimeError('Worker requires a one-process kill-on-close job')
    if limits.basic.flags & (0x800 | 0x1000) or not 0 < limits.process_memory <= 256 * 1024 * 1024:
        raise RuntimeError('Worker job permits breakaway or excessive memory')
    policy = wintypes.DWORD()
    if not kernel.GetProcessMitigationPolicy(process, 13, ctypes.byref(policy), ctypes.sizeof(policy)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not policy.value & 1:
        raise RuntimeError('Worker must prohibit child-process creation')
