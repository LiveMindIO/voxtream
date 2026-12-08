import ctypes as ct
from unittest.mock import Mock

import pytest

from voxtream.utils import xpu_capabilities as caps


@pytest.mark.parametrize(
    "flag,status,expected", [(1, 0, True), (0, 0, False), (1, 1, False)]
)
def test_driver_capability_matches_selected_platform_and_uuid(
    monkeypatch, flag, status, expected
):
    ur = Mock()
    ur.urLoaderInit.return_value = 0
    monkeypatch.setattr(caps.ct, "CDLL", lambda _: ur)

    def enumerate_handles(*args):
        count, handles, size = args[-3:]
        if handles is None:
            ct.cast(size, ct.POINTER(ct.c_uint32))[0] = 2
        else:
            handles[:] = [1, 2]
        return 0

    ur.urAdapterGet.side_effect = ur.urPlatformGet.side_effect = (
        ur.urDeviceGet.side_effect
    ) = enumerate_handles

    def platform_info(platform, prop, size, out, _):
        assert prop == caps.UR_PLATFORM_INFO_NAME
        ct.memmove(out, b"a\0" if platform.value == 1 else b"b\0", 2)
        return 0

    def device_info(device, prop, size, out, _):
        if prop == caps.UR_DEVICE_INFO_UUID:
            ct.memset(out, device.value, 16)
            return 0
        assert prop == caps.UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP
        assert device.value == 2
        ct.memset(out, flag, 1)
        return status

    ur.urPlatformGetInfo.side_effect = platform_info
    ur.urDeviceGetInfo.side_effect = device_info
    assert caps.supports_graph_record_and_replay(
        device_platform_name="b", device_uuid=b"\x02" * 16
    ) is expected
    assert ur.urDeviceRelease.call_count == ur.urAdapterRelease.call_count == 2
    ur.urLoaderTearDown.assert_called_once()
