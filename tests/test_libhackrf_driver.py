"""Unit tests for LibHackRFSource continuous RX streaming & retune state machine."""

from __future__ import annotations

import ctypes
import threading
import time
from unittest.mock import patch

import numpy as np

from sentinel.hardware.libhackrf import HACKRF_SUCCESS, LibHackRFSource, _HackRFTransfer


class _FakeFunc:
    def __init__(self, fn):
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._fn(*args)


class _MockLibHackRF:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []
        self.streaming = False
        self._rx_thread: threading.Thread | None = None
        self._stop_evt = threading.Event()

        self.hackrf_init = _FakeFunc(self._init)
        self.hackrf_exit = _FakeFunc(self._exit)
        self.hackrf_open = _FakeFunc(self._open)
        self.hackrf_close = _FakeFunc(self._close)
        self.hackrf_set_freq = _FakeFunc(self._set_freq)
        self.hackrf_set_sample_rate = _FakeFunc(self._set_sr)
        self.hackrf_set_lna_gain = _FakeFunc(self._set_lna)
        self.hackrf_set_vga_gain = _FakeFunc(self._set_vga)
        self.hackrf_set_amp_enable = _FakeFunc(self._set_amp)
        self.hackrf_set_antenna_enable = _FakeFunc(self._set_ant)
        self.hackrf_board_id_read = _FakeFunc(self._board_id)
        self.hackrf_compute_baseband_filter_bw_round_down_lt = _FakeFunc(lambda bw: bw)
        self.hackrf_set_baseband_filter_bandwidth = _FakeFunc(self._set_bw)
        self.hackrf_start_rx = _FakeFunc(self._start_rx)
        self.hackrf_stop_rx = _FakeFunc(self._stop_rx)
        self.hackrf_is_streaming = _FakeFunc(lambda _dev: 1 if self.streaming else 0)

    def _init(self) -> int:
        self.calls.append(("init", ()))
        return HACKRF_SUCCESS

    def _exit(self) -> int:
        self.calls.append(("exit", ()))
        return HACKRF_SUCCESS

    def _open(self, dev_ptr) -> int:
        self.calls.append(("open", ()))
        # Populate c_void_p handle with non-null sentinel pointer
        dev_ptr._obj.value = 0x1234
        return HACKRF_SUCCESS

    def _close(self, _dev) -> int:
        self.calls.append(("close", ()))
        return HACKRF_SUCCESS

    def _set_freq(self, _dev, freq: int) -> int:
        self.calls.append(("set_freq", (int(freq),)))
        return HACKRF_SUCCESS

    def _set_sr(self, _dev, sr: float) -> int:
        self.calls.append(("set_sr", (float(sr),)))
        return HACKRF_SUCCESS

    def _set_bw(self, _dev, bw: int) -> int:
        self.calls.append(("set_bw", (int(bw),)))
        return HACKRF_SUCCESS

    def _set_lna(self, _dev, g: int) -> int:
        self.calls.append(("set_lna", (int(g),)))
        return HACKRF_SUCCESS

    def _set_vga(self, _dev, g: int) -> int:
        self.calls.append(("set_vga", (int(g),)))
        return HACKRF_SUCCESS

    def _set_amp(self, _dev, a: int) -> int:
        self.calls.append(("set_amp", (int(a),)))
        return HACKRF_SUCCESS

    def _set_ant(self, _dev, a: int) -> int:
        self.calls.append(("set_ant", (int(a),)))
        return HACKRF_SUCCESS

    def _board_id(self, _dev, bid_ptr) -> int:
        bid_ptr._obj.value = 2
        return HACKRF_SUCCESS

    def _start_rx(self, dev, cb, _ctx) -> int:
        self.calls.append(("start_rx", ()))
        self.streaming = True
        self._stop_evt.clear()

        def pump():
            buf = (ctypes.c_int8 * 32768)(*([12, -8] * 16384))
            xfer = _HackRFTransfer(dev, buf, 32768, 32768, None, None)
            while not self._stop_evt.is_set():
                cb(ctypes.byref(xfer))
                time.sleep(0.002)

        self._rx_thread = threading.Thread(target=pump, daemon=True)
        self._rx_thread.start()
        return HACKRF_SUCCESS

    def _stop_rx(self, _dev) -> int:
        self.calls.append(("stop_rx", ()))
        self._stop_evt.set()
        if self._rx_thread and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=1.0)
        self.streaming = False
        return HACKRF_SUCCESS


def test_libhackrf_programs_initial_rate_and_keeps_stream_alive_across_hops():
    mock_lib = _MockLibHackRF()
    src = LibHackRFSource()

    with patch("sentinel.hardware.libhackrf.load_libhackrf", return_value=mock_lib):
        src.open()
        assert src.info().board_name == "HackRF One"
        assert ("set_ant", (0,)) in mock_lib.calls

        # First configure at 15.36 MS/s MUST set sample rate & baseband filter
        src.configure(2_414_500_000, 15_360_000, lna_gain=32, vga_gain=32, amp_enable=True)
        c1 = src.capture(16_384, timeout_s=2.0)
        assert c1.iq.size == 16_384
        assert ("set_sr", (15_360_000.0,)) in mock_lib.calls
        assert any(name == "set_bw" for name, _ in mock_lib.calls)

        # Second hop at SAME 15.36 MS/s must NOT stop/restart USB RX!
        src.configure(2_429_500_000, 15_360_000, lna_gain=32, vga_gain=32, amp_enable=True)
        c2 = src.capture(16_384, timeout_s=2.0)
        assert c2.iq.size == 16_384
        assert sum(1 for name, _ in mock_lib.calls if name == "start_rx") == 1
        assert sum(1 for name, _ in mock_lib.calls if name == "stop_rx") == 0

        # Switching sample rate to 20 MS/s cleanly stops, reprograms, and restarts RX
        src.configure(5_770_000_000, 20_000_000, lna_gain=32, vga_gain=32, amp_enable=True)
        c3 = src.capture(16_384, timeout_s=2.0)
        assert c3.iq.size == 16_384
        assert sum(1 for name, _ in mock_lib.calls if name == "start_rx") == 2
        assert sum(1 for name, _ in mock_lib.calls if name == "stop_rx") == 1

        src.close()
        assert np.isfinite(c3.iq).all()
