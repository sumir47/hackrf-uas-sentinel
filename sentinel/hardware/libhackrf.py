"""Cross-platform HackRF One drivers: native ctypes libhackrf + CLI fallback.

The native `LibHackRFSource` keeps the USB device open continuously across
frequency hops, achieving ~2 ms retune latency and high air-time duty cycle
(critical for catching brief 0.6 ms DJI DroneID bursts and FHSS hops).

If `libhackrf` (.dll / .so / .dylib) is unavailable, `HackRFCLISource`
provides a zero-compile fallback via `hackrf_transfer -r -`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from sentinel.hardware.base import HardwareInfo, IQChunk, SDRSource

# libhackrf constants
HACKRF_SUCCESS = 0
HACKRF_BOARD_ID_NAMES = {
    0: "Jellybean",
    1: "Jawbreaker",
    2: "HackRF One",
    3: "rad1o",
    4: "HackRF One (r9)",
}


class _HackRFTransfer(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_void_p),
        ("buffer", ctypes.POINTER(ctypes.c_int8)),
        ("buffer_length", ctypes.c_int),
        ("valid_length", ctypes.c_int),
        ("rx_ctx", ctypes.c_void_p),
        ("tx_ctx", ctypes.c_void_p),
    ]


_RX_CALLBACK_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(_HackRFTransfer))


def _candidate_library_names() -> list[str]:
    """Build a prioritized list of libhackrf shared library paths for the current OS."""
    candidates: list[str] = []
    env_override = os.environ.get("LIBHACKRF_PATH")
    if env_override:
        candidates.append(env_override)

    found = ctypes.util.find_library("hackrf")
    if found:
        candidates.append(found)

    if sys.platform == "win32":
        dll_names = ["hackrf.dll", "libhackrf.dll", "libhackrf-0.dll"]
        search_dirs: list[Path] = []
        for env_var in ("CONDA_PREFIX", "RADIOCONDA_PREFIX"):
            if os.environ.get(env_var):
                search_dirs.append(Path(os.environ[env_var]) / "Library" / "bin")
        home = Path.home()
        search_dirs.extend(
            [
                home / "radioconda" / "Library" / "bin",
                home / "miniforge3" / "Library" / "bin",
                Path(r"C:\Program Files\PothosSDR\bin"),
                Path(r"C:\Program Files\HackRF\bin"),
            ]
        )
        hackrf_exe = shutil.which("hackrf_transfer")
        if hackrf_exe:
            search_dirs.insert(0, Path(hackrf_exe).resolve().parent)
        for directory in search_dirs:
            for name in dll_names:
                p = directory / name
                if p.exists():
                    candidates.append(str(p))
        candidates.extend(dll_names)
    elif sys.platform == "darwin":
        candidates.extend(
            [
                "/opt/homebrew/lib/libhackrf.dylib",
                "/usr/local/lib/libhackrf.dylib",
                "libhackrf.0.dylib",
                "libhackrf.dylib",
            ]
        )
    else:
        candidates.extend(
            [
                "libhackrf.so.0",
                "libhackrf.so",
                "/usr/lib/x86_64-linux-gnu/libhackrf.so.0",
                "/usr/lib/aarch64-linux-gnu/libhackrf.so.0",
                "/usr/local/lib/libhackrf.so.0",
            ]
        )
    # Preserve order while deduplicating
    return list(dict.fromkeys(candidates))


def load_libhackrf() -> Optional[ctypes.CDLL]:
    """Attempt to load libhackrf via ctypes. Returns None if not installed."""
    for name in _candidate_library_names():
        try:
            lib = ctypes.CDLL(name)
            if hasattr(lib, "hackrf_init") and hasattr(lib, "hackrf_open"):
                return lib
        except OSError:
            continue
    return None


def _clamp_lna(gain: int) -> int:
    return int(max(0, min(40, round(gain / 8) * 8)))


def _clamp_vga(gain: int) -> int:
    return int(max(0, min(62, round(gain / 2) * 2)))


class LibHackRFSource(SDRSource):
    """Native libhackrf continuous IQ streaming driver via ctypes."""

    def __init__(self) -> None:
        self._lib: Optional[ctypes.CDLL] = None
        self._dev = ctypes.c_void_p(0)
        self._is_open = False
        self._board_name = "HackRF One"
        self._serial = ""
        self._error = ""
        self._center_freq = 0
        self._sample_rate = 0
        self._lna_gain = -1
        self._vga_gain = -1
        self._amp_enable: Optional[bool] = None

        # Capture synchronization (continuous RX stream across same-rate hops)
        self._lock = threading.Lock()
        self._capture_done = threading.Event()
        self._streaming = False
        self._collecting = False
        self._target_bytes = 0
        self._captured_chunks: list[bytes] = []
        self._captured_bytes = 0
        self._cb_ref = _RX_CALLBACK_TYPE(self._rx_callback)

    def _bind_prototypes(self, lib: ctypes.CDLL) -> None:
        lib.hackrf_init.restype = ctypes.c_int
        lib.hackrf_exit.restype = ctypes.c_int
        lib.hackrf_open.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.hackrf_open.restype = ctypes.c_int
        lib.hackrf_close.argtypes = [ctypes.c_void_p]
        lib.hackrf_close.restype = ctypes.c_int
        lib.hackrf_set_freq.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.hackrf_set_freq.restype = ctypes.c_int
        lib.hackrf_set_sample_rate.argtypes = [ctypes.c_void_p, ctypes.c_double]
        lib.hackrf_set_sample_rate.restype = ctypes.c_int
        lib.hackrf_set_lna_gain.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.hackrf_set_lna_gain.restype = ctypes.c_int
        lib.hackrf_set_vga_gain.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.hackrf_set_vga_gain.restype = ctypes.c_int
        lib.hackrf_set_amp_enable.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        lib.hackrf_set_amp_enable.restype = ctypes.c_int
        lib.hackrf_start_rx.argtypes = [
            ctypes.c_void_p,
            _RX_CALLBACK_TYPE,
            ctypes.c_void_p,
        ]
        lib.hackrf_start_rx.restype = ctypes.c_int
        lib.hackrf_stop_rx.argtypes = [ctypes.c_void_p]
        lib.hackrf_stop_rx.restype = ctypes.c_int
        if hasattr(lib, "hackrf_is_streaming"):
            lib.hackrf_is_streaming.argtypes = [ctypes.c_void_p]
            lib.hackrf_is_streaming.restype = ctypes.c_int
        if hasattr(lib, "hackrf_set_antenna_enable"):
            lib.hackrf_set_antenna_enable.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
            lib.hackrf_set_antenna_enable.restype = ctypes.c_int
        if hasattr(lib, "hackrf_board_id_read"):
            lib.hackrf_board_id_read.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.hackrf_board_id_read.restype = ctypes.c_int
        if hasattr(lib, "hackrf_compute_baseband_filter_bw_round_down_lt"):
            lib.hackrf_compute_baseband_filter_bw_round_down_lt.argtypes = [
                ctypes.c_uint32
            ]
            lib.hackrf_compute_baseband_filter_bw_round_down_lt.restype = ctypes.c_uint32
        if hasattr(lib, "hackrf_set_baseband_filter_bandwidth"):
            lib.hackrf_set_baseband_filter_bandwidth.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            lib.hackrf_set_baseband_filter_bandwidth.restype = ctypes.c_int

    def _check(self, rc: int, op: str) -> None:
        if rc != HACKRF_SUCCESS:
            self._error = f"{op} failed (code {rc})"
            raise RuntimeError(self._error)

    def _stop_streaming(self) -> None:
        with self._lock:
            self._collecting = False
            self._captured_chunks = []
        if self._streaming and self._lib is not None and self._dev.value:
            try:
                self._lib.hackrf_stop_rx(self._dev)
            except Exception:
                pass
            if hasattr(self._lib, "hackrf_is_streaming"):
                deadline = time.monotonic() + 0.15
                while (
                    self._lib.hackrf_is_streaming(self._dev) == 1
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.002)
            self._streaming = False

    def _ensure_streaming(self) -> None:
        if self._streaming or self._lib is None:
            return
        self._check(
            self._lib.hackrf_start_rx(self._dev, self._cb_ref, None),
            "hackrf_start_rx",
        )
        self._streaming = True

    def open(self) -> None:
        if self._is_open:
            return
        lib = load_libhackrf()
        if lib is None:
            self._error = "libhackrf shared library not found"
            raise RuntimeError(self._error)
        self._bind_prototypes(lib)
        self._check(lib.hackrf_init(), "hackrf_init")
        dev = ctypes.c_void_p(0)
        rc = lib.hackrf_open(ctypes.byref(dev))
        if rc != HACKRF_SUCCESS or not dev.value:
            lib.hackrf_exit()
            self._error = f"hackrf_open failed (code {rc}) — check USB connection"
            raise RuntimeError(self._error)
        self._lib = lib
        self._dev = dev
        self._is_open = True
        self._streaming = False
        self._collecting = False
        self._center_freq = 0
        self._sample_rate = 0
        self._lna_gain = -1
        self._vga_gain = -1
        self._amp_enable = None
        self._error = ""

        # Explicitly disable DC antenna bias-T power on startup
        if hasattr(lib, "hackrf_set_antenna_enable"):
            lib.hackrf_set_antenna_enable(self._dev, 0)

        # Read board ID if supported
        if hasattr(lib, "hackrf_board_id_read"):
            bid = ctypes.c_uint8(0)
            if lib.hackrf_board_id_read(self._dev, ctypes.byref(bid)) == HACKRF_SUCCESS:
                self._board_name = HACKRF_BOARD_ID_NAMES.get(
                    int(bid.value), f"HackRF (ID {bid.value})"
                )

    def close(self) -> None:
        if not self._is_open or self._lib is None:
            return
        self._stop_streaming()
        try:
            self._lib.hackrf_close(self._dev)
        except Exception:
            pass
        try:
            self._lib.hackrf_exit()
        except Exception:
            pass
        self._dev = ctypes.c_void_p(0)
        self._is_open = False

    def configure(
        self,
        center_freq_hz: int,
        sample_rate_hz: int,
        lna_gain: int = 32,
        vga_gain: int = 32,
        amp_enable: bool = True,
    ) -> None:
        if not self._is_open or self._lib is None:
            raise RuntimeError("LibHackRFSource is not open")
        lib = self._lib
        lna = _clamp_lna(lna_gain)
        vga = _clamp_vga(vga_gain)
        amp = bool(amp_enable)

        # Pause collection while retuning
        with self._lock:
            self._collecting = False

        # Only stop/restart USB RX when changing sample rate
        if int(sample_rate_hz) != self._sample_rate:
            self._stop_streaming()
            self._check(
                lib.hackrf_set_sample_rate(self._dev, float(sample_rate_hz)),
                "hackrf_set_sample_rate",
            )
            if hasattr(lib, "hackrf_compute_baseband_filter_bw_round_down_lt") and hasattr(
                lib, "hackrf_set_baseband_filter_bandwidth"
            ):
                bw = lib.hackrf_compute_baseband_filter_bw_round_down_lt(
                    int(sample_rate_hz * 0.78)
                )
                self._check(
                    lib.hackrf_set_baseband_filter_bandwidth(self._dev, bw),
                    "hackrf_set_baseband_filter_bandwidth",
                )
            self._sample_rate = int(sample_rate_hz)

        if amp != self._amp_enable:
            self._check(
                lib.hackrf_set_amp_enable(self._dev, 1 if amp else 0),
                "hackrf_set_amp_enable",
            )
            self._amp_enable = amp

        if lna != self._lna_gain:
            self._check(lib.hackrf_set_lna_gain(self._dev, lna), "hackrf_set_lna_gain")
            self._lna_gain = lna

        if vga != self._vga_gain:
            self._check(lib.hackrf_set_vga_gain(self._dev, vga), "hackrf_set_vga_gain")
            self._vga_gain = vga

        if int(center_freq_hz) != self._center_freq:
            self._check(
                lib.hackrf_set_freq(self._dev, int(center_freq_hz)),
                "hackrf_set_freq",
            )
            self._center_freq = int(center_freq_hz)
            # Brief PLL settle time when retuning on an active stream
            if self._streaming:
                time.sleep(0.012)

    def _rx_callback(self, transfer_ptr) -> int:
        transfer = transfer_ptr.contents
        nbytes = int(transfer.valid_length)
        if nbytes <= 0:
            return 0
        with self._lock:
            if not self._collecting:
                return 0
            if self._captured_bytes >= self._target_bytes:
                self._collecting = False
                self._capture_done.set()
                return 0
            need = min(nbytes, self._target_bytes - self._captured_bytes)
            chunk = ctypes.string_at(transfer.buffer, need)
            self._captured_chunks.append(chunk)
            self._captured_bytes += need
            if self._captured_bytes >= self._target_bytes:
                self._collecting = False
                self._capture_done.set()
        return 0

    def capture(self, num_samples: int, timeout_s: float = 3.0) -> IQChunk:
        if not self._is_open or self._lib is None:
            raise RuntimeError("LibHackRFSource is not open")

        self._ensure_streaming()

        # Discard a small settle prefix so no pre-retune USB buffer leaks into capture
        settle_samples = 8192
        total_samples = int(num_samples) + settle_samples
        t0 = time.time()
        with self._lock:
            self._target_bytes = total_samples * 2
            self._captured_chunks = []
            self._captured_bytes = 0
            self._capture_done.clear()
            self._collecting = True

        finished = self._capture_done.wait(timeout=timeout_s)
        with self._lock:
            self._collecting = False
            raw_bytes = b"".join(self._captured_chunks)
            self._captured_chunks = []

        if not finished and len(raw_bytes) < 2 * max(1024, num_samples // 2):
            self._stop_streaming()
            self._error = "HackRF RX capture timed out"
            raise TimeoutError(self._error)

        even_len = len(raw_bytes) - (len(raw_bytes) % 2)
        raw = np.frombuffer(raw_bytes[:even_len], dtype=np.int8)
        iq = (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)) / 128.0
        if iq.size > settle_samples:
            iq = iq[settle_samples : settle_samples + num_samples]
        if iq.size > 0:
            iq -= np.mean(iq)
        self._error = ""
        return IQChunk(
            iq=iq,
            center_freq_hz=self._center_freq,
            sample_rate_hz=self._sample_rate,
            timestamp=t0,
        )

    def info(self) -> HardwareInfo:
        return HardwareInfo(
            backend="libhackrf",
            online=self._is_open and not bool(self._error),
            board_name=self._board_name,
            serial=self._serial,
            error=self._error,
        )


class HackRFCLISource(SDRSource):
    """Fallback HackRF IQ capture using `hackrf_transfer -r -` over stdout pipe."""

    def __init__(self) -> None:
        self._center_freq = 2_429_500_000
        self._sample_rate = 15_360_000
        self._lna_gain = 32
        self._vga_gain = 32
        self._amp_enable = True
        self._online = False
        self._board_name = "HackRF One (CLI)"
        self._serial = ""
        self._error = ""

    @staticmethod
    def _creationflags() -> int:
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def open(self) -> None:
        if not shutil.which("hackrf_transfer"):
            self._error = "hackrf_transfer not found on PATH"
            raise RuntimeError(self._error)
        try:
            r = subprocess.run(
                ["hackrf_info"],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=self._creationflags(),
            )
            if "Board ID" in r.stdout:
                self._online = True
                for line in r.stdout.splitlines():
                    if "Serial number:" in line:
                        self._serial = line.split(":", 1)[1].strip()
                self._error = ""
            else:
                self._online = False
                self._error = "No HackRF board detected by hackrf_info"
                raise RuntimeError(self._error)
        except Exception as exc:
            self._online = False
            self._error = str(exc)
            raise RuntimeError(self._error) from exc

    def close(self) -> None:
        self._online = False

    def configure(
        self,
        center_freq_hz: int,
        sample_rate_hz: int,
        lna_gain: int = 32,
        vga_gain: int = 32,
        amp_enable: bool = True,
    ) -> None:
        self._center_freq = int(center_freq_hz)
        self._sample_rate = int(sample_rate_hz)
        self._lna_gain = _clamp_lna(lna_gain)
        self._vga_gain = _clamp_vga(vga_gain)
        self._amp_enable = bool(amp_enable)

    def capture(self, num_samples: int, timeout_s: float = 4.0) -> IQChunk:
        cmd = [
            "hackrf_transfer",
            "-r",
            "-",
            "-f",
            str(self._center_freq),
            "-s",
            str(self._sample_rate),
            "-n",
            str(int(num_samples)),
            "-a",
            "1" if self._amp_enable else "0",
            "-l",
            str(self._lna_gain),
            "-g",
            str(self._vga_gain),
        ]
        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
                check=False,
                creationflags=self._creationflags(),
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            self._online = False
            self._error = str(exc)
            raise RuntimeError(self._error) from exc

        if proc.returncode != 0 or len(proc.stdout) < 4:
            self._online = False
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            self._error = err or f"hackrf_transfer exited with {proc.returncode}"
            raise RuntimeError(self._error)

        even = len(proc.stdout) - (len(proc.stdout) % 2)
        raw = np.frombuffer(proc.stdout[:even], dtype=np.int8)
        iq = (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)) / 128.0
        if iq.size > 0:
            iq -= np.mean(iq)
        self._online = True
        self._error = ""
        return IQChunk(
            iq=iq,
            center_freq_hz=self._center_freq,
            sample_rate_hz=self._sample_rate,
            timestamp=t0,
        )

    def info(self) -> HardwareInfo:
        return HardwareInfo(
            backend="hackrf_transfer_cli",
            online=self._online,
            board_name=self._board_name,
            serial=self._serial,
            error=self._error,
        )
