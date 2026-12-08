"""Read Intel Unified Runtime device metadata without submitting GPU work."""

import ctypes as ct
import sys
from contextlib import ExitStack

# Property IDs from the Unified Runtime's ur_api.h.
UR_PLATFORM_INFO_NAME = 1
UR_DEVICE_TYPE_GPU = 3
UR_DEVICE_INFO_UUID = 88
UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP = 0x2080


def _handles(stack, get, *args, release=None):
    count = ct.c_uint32()
    if get(*args, 0, None, ct.byref(count)) or not count.value:
        return ()
    handles = (ct.c_void_p * count.value)()
    if get(*args, count, handles, None):
        return ()
    result = tuple(ct.c_void_p(handle) for handle in handles if handle)
    if release is not None:
        for handle in result:
            stack.callback(release, handle)
    return result


def _read_info(get, handle, prop, buffer):
    return (
        get(handle, prop, ct.c_size_t(ct.sizeof(buffer)), ct.byref(buffer), None) == 0
    )


def supports_graph_record_and_replay(device_platform_name: str, device_uuid: bytes) -> bool:
    try:
        ur = ct.CDLL(
            "ur_loader.dll" if sys.platform == "win32" else "libur_loader.so.0"
        )
    except OSError:
        return False

    # Match both platform and UUID: OpenCL and Level Zero can expose the same GPU.
    platform_bytes = device_platform_name.encode()
    name = ct.create_string_buffer(len(platform_bytes) + 1)
    uuid_buffer = (ct.c_ubyte * 16)()
    with ExitStack() as stack:
        if ur.urLoaderInit(0, None):
            return False
        stack.callback(ur.urLoaderTearDown)
        for adapter in _handles(stack, ur.urAdapterGet, release=ur.urAdapterRelease):
            for platform in _handles(stack, ur.urPlatformGet, adapter):
                if (
                    not _read_info(
                        ur.urPlatformGetInfo, platform, UR_PLATFORM_INFO_NAME, name
                    )
                    or name.value != platform_bytes
                ):
                    continue
                for device in _handles(
                    stack,
                    ur.urDeviceGet,
                    platform,
                    UR_DEVICE_TYPE_GPU,
                    release=ur.urDeviceRelease,
                ):
                    if (
                        not _read_info(
                            ur.urDeviceGetInfo, device, UR_DEVICE_INFO_UUID, uuid_buffer
                        )
                        or bytes(uuid_buffer) != device_uuid
                    ):
                        continue
                    supported = ct.c_uint8()
                    return _read_info(
                        ur.urDeviceGetInfo,
                        device,
                        UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP,
                        supported,
                    ) and bool(supported.value)
    return False
