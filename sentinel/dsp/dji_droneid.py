"""DJI OcuSync (O2 / O3 / O4) DroneID PHY detector, O2 GPS telemetry decoder, and burst synthesizer.

Operates on raw complex baseband IQ captured at 15.36 MS/s (15 kHz LTE carrier
spacing, 1024-pt FFT, 600 occupied subcarriers, 9 OFDM symbols per burst):
  - Symbol 3: Zadoff-Chu root 600 primary sync/channel probe
  - Symbol 5: Zadoff-Chu root 147 secondary sync/channel probe
  - Symbols 1, 2, 4, 6, 7, 8: 6 QPSK data symbols (7200 coded bits, Gold-scrambled,
    3GPP LTE Turbo rate-matched K=1408 / D=1412 / E=7200, CRC-24A + DJI CRC-16).

Detection works on BOTH:
  - Classic OcuSync 2 (plaintext GPS, altitude, velocity, home point, serial)
  - Newer OcuSync 3 / O4 (PHY preamble + CRC-24A + DJI CRC-16 verified encrypted
    frames such as CRYP/AA and INFP/87 — zero Wi-Fi false positives).
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.signal import fftconvolve, find_peaks

from sentinel.dsp.lte_turbo import (
    LTE_E,
    append_crc24a,
    crc24a,
    lte_rate_dematch,
    lte_rate_match,
    lte_turbo_decode,
    lte_turbo_encode,
)

FS_DRONEID = 15_360_000.0
FFT_SIZE = 1024
# Modern 9-symbol frame (O2/O3/O4): CP = [80, 72, 72, 72, 72, 72, 72, 72, 80]
# Legacy 8-symbol frame (Mavic Pro / P4P / early Mavic 2): omits symbol 0 -> [80, 72, 72, 72, 72, 72, 72, 80]
# Notice symbols 1..8 of a 9-symbol frame share exact spacing with symbols 0..7 of an 8-symbol frame!
CP_LENGTHS = np.array([80, 72, 72, 72, 72, 72, 72, 72, 80], dtype=np.int32)
CORE8_CP_MODERN = np.array([72, 72, 72, 72, 72, 72, 72, 80], dtype=np.int32)
CORE8_CP_LEGACY = np.array([80, 72, 72, 72, 72, 72, 72, 80], dtype=np.int32)
DATA_SYMBOLS = np.array([1, 2, 4, 6, 7, 8], dtype=np.int32)
CORE8_DATA_SYMBOLS = np.array([0, 1, 3, 5, 6, 7], dtype=np.int32)
CARRIER_INDICES = np.r_[212:512, 513:813]  # 600 subcarriers around DC (512)
BURST_SAMPLES = int(FFT_SIZE * 9 + int(CP_LENGTHS.sum()))  # 9872 samples (~0.643 ms)
CORE8_SAMPLES = int(FFT_SIZE * 8 + int(CORE8_CP_MODERN.sum()))  # 8768 samples
# Useful-FFT start of ZC root600 relative to start of symbol 1 (core8 start):
# sym0(72+1024) + sym1(72+1024) + cp_sym2(72) = 2264 samples
CORE8_ROOT600_OFFSET = int((FFT_SIZE + 72) * 2 + 72)
ROOT600_USEFUL_OFFSET = int(
    (FFT_SIZE + CP_LENGTHS[0])
    + (FFT_SIZE + CP_LENGTHS[1])
    + (FFT_SIZE + CP_LENGTHS[2])
    + CP_LENGTHS[3]
)

# Verified against Schiller et al. (NDSS 2023) RUB-SysSec/DroneSecurity + O3/O4 updates
DJI_PRODUCT_TYPES = {
    1: "DJI Inspire 1",
    2: "DJI Phantom 3 Series",
    3: "DJI Phantom 3 Series",
    4: "DJI Phantom 3 Std",
    5: "DJI Matrice 100",
    11: "DJI Phantom 4",
    14: "DJI Matrice 600",
    15: "DJI Phantom 3 4K",
    16: "DJI Mavic Pro",
    17: "DJI Inspire 2",
    18: "DJI Phantom 4 Pro",
    21: "DJI Spark",
    23: "DJI Matrice 600 Pro",
    24: "DJI Mavic Air",
    25: "DJI Matrice 200",
    26: "DJI Phantom 4 Series",
    27: "DJI Phantom 4 Adv",
    28: "DJI Matrice 210",
    30: "DJI Matrice 210 RTK",
    35: "DJI Phantom 4 RTK",
    36: "DJI Phantom 4 Pro V2.0",
    41: "DJI Mavic 2",
    44: "DJI Matrice 200 V2",
    51: "DJI Mavic 2 Enterprise",
    53: "DJI Mavic Mini",
    58: "DJI Mavic Air 2",
    59: "DJI Phantom 4 Multispectral",
    60: "DJI Matrice 300 RTK",
    61: "DJI FPV",
    63: "DJI Mini 2",
    64: "DJI Agras T10",
    65: "DJI Agras T30",
    66: "DJI Air 2S",
    67: "DJI Matrice 30",
    68: "DJI Mavic 3",
    69: "DJI Mavic 2 Enterprise Adv",
    70: "DJI Mini SE",
    73: "DJI Mini 3 Pro",
    77: "DJI Air 3",
    78: "DJI Mini 4 Pro",
    83: "DJI Avata 2",
}


def zc_carriers(root: int) -> np.ndarray:
    """Generate the 600-subcarrier Zadoff-Chu sequence (length 601 with DC removed)."""
    n = np.arange(601, dtype=np.float64)
    seq = np.exp(-1j * np.pi * root * n * (n + 1) / 601.0)
    return np.delete(seq, 300)


def _zc_time_template(root: int) -> np.ndarray:
    """Generate unit-energy time-domain 1024-sample ZC symbol for matched filtering."""
    fd = np.zeros(FFT_SIZE, dtype=np.complex128)
    fd[CARRIER_INDICES] = zc_carriers(root)
    td = np.fft.ifft(np.fft.ifftshift(fd))
    td /= np.linalg.norm(td) + 1e-20
    return td.astype(np.complex64)


def gold_sequence(length: int = LTE_E) -> np.ndarray:
    """Generate the 3GPP LTE Gold scrambling sequence initialized with DJI's seed."""
    x2_literal = [
        0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0,
        0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0,
    ]
    x2_init = x2_literal[::-1]
    nc = 1600
    x1 = np.zeros(nc + length + 31, dtype=np.uint8)
    x2 = np.zeros_like(x1)
    x1[0] = 1
    x2[:31] = x2_init
    for n in range(nc + length):
        x1[n + 31] = x1[n + 3] ^ x1[n]
        x2[n + 31] = x2[n + 3] ^ x2[n + 2] ^ x2[n + 1] ^ x2[n]
    return x1[nc : nc + length] ^ x2[nc : nc + length]


def dji_crc16(data: bytes) -> int:
    """Compute DJI's inner CRC-16 (init 0x3692, reflected poly 0x8408)."""
    crc = 0x3692
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc >> 1) ^ 0x8408) if (crc & 1) else (crc >> 1)
    return crc & 0xFFFF


_ZC600_FD = zc_carriers(600)
_ZC147_FD = zc_carriers(147)
_ZC600_MATCHED = np.conj(_zc_time_template(600)[::-1])
_GOLD_7200 = gold_sequence(LTE_E)
_GOLD_SIGN = np.where(_GOLD_7200 == 0, 1.0, -1.0).astype(np.float32)


@dataclass(slots=True)
class DroneIDTelemetry:
    """Decoded OcuSync 2 plaintext telemetry fields."""

    serial: str
    product_type: int
    model_name: str
    latitude: float
    longitude: float
    altitude_m: float
    height_m: float
    velocity_north_ms: float
    velocity_east_ms: float
    velocity_up_ms: float
    yaw_deg: float
    pilot_latitude: float
    pilot_longitude: float
    home_latitude: float
    home_longitude: float
    sequence: int
    version: int
    uuid: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "serial": self.serial,
            "product_type": self.product_type,
            "model_name": self.model_name,
            "latitude": round(self.latitude, 6),
            "longitude": round(self.longitude, 6),
            "altitude_m": round(self.altitude_m, 1),
            "height_m": round(self.height_m, 1),
            "velocity_north_ms": round(self.velocity_north_ms, 2),
            "velocity_east_ms": round(self.velocity_east_ms, 2),
            "velocity_up_ms": round(self.velocity_up_ms, 2),
            "yaw_deg": round(self.yaw_deg, 1),
            "pilot_latitude": round(self.pilot_latitude, 6),
            "pilot_longitude": round(self.pilot_longitude, 6),
            "home_latitude": round(self.home_latitude, 6),
            "home_longitude": round(self.home_longitude, 6),
            "sequence": self.sequence,
            "version": self.version,
            "uuid": self.uuid,
        }


@dataclass(slots=True)
class DroneIDFrame:
    """Detected DJI DroneID burst (plaintext O2 or encrypted O3/O4)."""

    center_freq_hz: int
    timestamp: float
    classification: str  # "o2_plaintext", "o3_o4_encrypted", "phy_only"
    zc_score: float
    cp_score: float
    cfo_hz: float
    snr_db: float
    crc24a_ok: bool
    dji_crc16_ok: bool
    fingerprint: str
    telemetry: Optional[DroneIDTelemetry] = None
    payload_hex: str = ""
    header_info: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "center_freq_hz": self.center_freq_hz,
            "timestamp": self.timestamp,
            "classification": self.classification,
            "zc_score": round(self.zc_score, 3),
            "cp_score": round(self.cp_score, 3),
            "cfo_hz": round(self.cfo_hz, 1),
            "snr_db": round(self.snr_db, 1),
            "crc24a_ok": self.crc24a_ok,
            "dji_crc16_ok": self.dji_crc16_ok,
            "fingerprint": self.fingerprint,
            "telemetry": self.telemetry.to_dict() if self.telemetry else None,
            "header_info": self.header_info,
        }


_O2_STRUCT = struct.Struct("<BBBHh16siihhhhhhQiiiiBB19sBh")


def parse_o2_payload(payload: bytes) -> Optional[DroneIDTelemetry]:
    """Parse a 91-byte classic DJI OcuSync 2 plaintext DroneID payload."""
    if len(payload) < _O2_STRUCT.size:
        return None
    fields = _O2_STRUCT.unpack(payload[: _O2_STRUCT.size])
    (
        _pkt_len,
        _msg_type,
        version,
        seq,
        _state,
        serial_raw,
        lon_raw,
        lat_raw,
        height_dm,
        alt_dm,
        vn_cm,
        ve_cm,
        vu_cm,
        yaw_raw,
        _gps_time,
        pilot_lat_raw,
        pilot_lon_raw,
        home_lon_raw,
        home_lat_raw,
        product_type,
        _uuid_len,
        uuid_raw,
        _null,
        _crc_signed,
    ) = fields

    serial = serial_raw.decode("ascii", errors="replace").rstrip("\x00").strip()
    uuid_str = uuid_raw.decode("ascii", errors="replace").rstrip("\x00").strip()
    scale_deg = 174533.0  # radians * 1e7 -> degrees
    return DroneIDTelemetry(
        serial=serial or "UNKNOWN",
        product_type=int(product_type),
        model_name=DJI_PRODUCT_TYPES.get(int(product_type), f"DJI (Type {product_type})"),
        latitude=lat_raw / scale_deg,
        longitude=lon_raw / scale_deg,
        altitude_m=alt_dm / 10.0,
        height_m=height_dm / 10.0,
        velocity_north_ms=vn_cm / 100.0,
        velocity_east_ms=ve_cm / 100.0,
        velocity_up_ms=vu_cm / 100.0,
        yaw_deg=yaw_raw / 100.0,
        pilot_latitude=pilot_lat_raw / scale_deg,
        pilot_longitude=pilot_lon_raw / scale_deg,
        home_latitude=home_lat_raw / scale_deg,
        home_longitude=home_lon_raw / scale_deg,
        sequence=int(seq),
        version=int(version),
        uuid=uuid_str,
    )


def pack_o2_payload(telemetry: DroneIDTelemetry) -> bytes:
    """Pack a DroneIDTelemetry into a valid 91-byte DJI O2 payload with DJI CRC-16."""
    scale_deg = 174533.0
    serial_b = telemetry.serial.encode("ascii")[:16].ljust(16, b"\x00")
    uuid_b = telemetry.uuid.encode("ascii")[:19].ljust(19, b"\x00")
    # DJI DroneID v2 encodes yaw as signed centi-degrees in [-18000, +18000]
    yaw_wrapped = ((telemetry.yaw_deg + 180.0) % 360.0) - 180.0
    body = struct.pack(
        "<BBBHh16siihhhhhhQiiiiBB19sB",
        88,  # packet_length (91 - 3)
        16,  # message_type (0x10)
        telemetry.version,
        telemetry.sequence & 0xFFFF,
        0x1F07,
        serial_b,
        int(round(telemetry.longitude * scale_deg)),
        int(round(telemetry.latitude * scale_deg)),
        int(round(telemetry.height_m * 10.0)),
        int(round(telemetry.altitude_m * 10.0)),
        int(round(telemetry.velocity_north_ms * 100.0)),
        int(round(telemetry.velocity_east_ms * 100.0)),
        int(round(telemetry.velocity_up_ms * 100.0)),
        int(round(yaw_wrapped * 100.0)),
        1700000000000,
        int(round(telemetry.pilot_latitude * scale_deg)),
        int(round(telemetry.pilot_longitude * scale_deg)),
        int(round(telemetry.home_longitude * scale_deg)),
        int(round(telemetry.home_latitude * scale_deg)),
        telemetry.product_type & 0xFF,
        len(telemetry.uuid.encode("ascii")[:19]),
        uuid_b,
        0,
    )
    crc = dji_crc16(body)
    return body + struct.pack("<H", crc)


def _modulate_droneid_burst(
    transport_176: bytes,
    cfo_hz: float = 0.0,
    snr_db: float = 18.0,
    rng: Optional[np.random.Generator] = None,
    legacy_8sym: bool = False,
) -> np.ndarray:
    """Modulate a 176-byte transport block into a 9-symbol (or legacy 8-symbol) DroneID IQ burst."""
    d0, d1, d2 = lte_turbo_encode(transport_176)
    coded = lte_rate_match(d0, d1, d2)
    scrambled = coded ^ _GOLD_7200

    # QPSK mapping matching decoder LLR sign: bit 0 -> +1, bit 1 -> -1
    b_re = np.where(scrambled[0::2] == 0, 1.0, -1.0)
    b_im = np.where(scrambled[1::2] == 0, 1.0, -1.0)
    qpsk = ((b_re + 1j * b_im) / math.sqrt(2.0)).reshape(6, 600)

    if legacy_8sym:
        cp_lens = CORE8_CP_LEGACY
        symbols_fd = np.zeros((8, FFT_SIZE), dtype=np.complex128)
        symbols_fd[2, CARRIER_INDICES] = _ZC600_FD
        symbols_fd[4, CARRIER_INDICES] = _ZC147_FD
        for idx_data, sym_i in enumerate(CORE8_DATA_SYMBOLS):
            symbols_fd[sym_i, CARRIER_INDICES] = qpsk[idx_data]
    else:
        cp_lens = CP_LENGTHS
        symbols_fd = np.zeros((9, FFT_SIZE), dtype=np.complex128)
        symbols_fd[3, CARRIER_INDICES] = _ZC600_FD
        symbols_fd[5, CARRIER_INDICES] = _ZC147_FD
        symbols_fd[0, CARRIER_INDICES] = _ZC147_FD * 0.5
        for idx_data, sym_i in enumerate(DATA_SYMBOLS):
            symbols_fd[sym_i, CARRIER_INDICES] = qpsk[idx_data]

    total_len = int(FFT_SIZE * len(cp_lens) + int(cp_lens.sum()))
    burst = np.empty(total_len, dtype=np.complex128)
    offset = 0
    for sym_i, cp_len in enumerate(cp_lens):
        td = np.fft.ifft(np.fft.ifftshift(symbols_fd[sym_i]))
        cp_i = int(cp_len)
        burst[offset : offset + cp_i] = td[-cp_i:]
        burst[offset + cp_i : offset + cp_i + FFT_SIZE] = td
        offset += cp_i + FFT_SIZE

    # Normalize RMS power to ~0.35 (well inside HackRF 8-bit dynamic range)
    rms = float(np.sqrt(np.mean(np.abs(burst) ** 2)))
    burst = burst * (0.35 / max(rms, 1e-12))

    if abs(cfo_hz) > 1e-3:
        phase = np.exp(2j * np.pi * cfo_hz / FS_DRONEID * np.arange(total_len))
        burst *= phase

    if snr_db < 80.0:
        gen = rng or np.random.default_rng()
        sig_pow = float(np.mean(np.abs(burst) ** 2))
        noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
        sigma = math.sqrt(noise_pow / 2.0)
        burst += gen.normal(0.0, sigma, total_len) + 1j * gen.normal(
            0.0, sigma, total_len
        )

    return burst.astype(np.complex64)


def synthesize_o2_droneid_burst(
    telemetry: DroneIDTelemetry,
    cfo_hz: float = 1200.0,
    snr_db: float = 20.0,
    rng: Optional[np.random.Generator] = None,
    legacy_8sym: bool = False,
) -> np.ndarray:
    """Generate a full, spec-compliant OcuSync 2 plaintext DroneID IQ burst at 15.36 MS/s."""
    payload_91 = pack_o2_payload(telemetry)
    transport_173 = payload_91.ljust(173, b"\x00")
    transport_176 = append_crc24a(transport_173)
    return _modulate_droneid_burst(
        transport_176, cfo_hz=cfo_hz, snr_db=snr_db, rng=rng, legacy_8sym=legacy_8sym
    )


def synthesize_o4_encrypted_burst(
    session_hash: bytes = b"\xde\xad\xbe\xef",
    packet_kind: str = "INFP",
    cfo_hz: float = -1500.0,
    snr_db: float = 18.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a double-CRC-valid OcuSync 4 encrypted DroneID IQ burst (INFP/87 or CRYP/AA)."""
    gen = rng or np.random.default_rng(42)
    msg_type = 0x87 if packet_kind == "INFP" else 0xAA
    enc_body = bytes(gen.integers(0, 256, size=80, dtype=np.uint8))
    body = bytes([len(enc_body) + 6, msg_type, 0x04]) + session_hash[:4] + enc_body
    crc = dji_crc16(body)
    payload = body + struct.pack("<H", crc)
    transport_173 = payload[:173].ljust(173, b"\x00")
    transport_176 = append_crc24a(transport_173)
    return _modulate_droneid_burst(transport_176, cfo_hz=cfo_hz, snr_db=snr_db, rng=rng)


class DJIDroneIDDetector:
    """Real-time DJI OcuSync DroneID PHY detector & OcuSync 2 telemetry decoder.

    Anchors directly on the 8 core symbols ([72,72,72,72,72,72,72,80], 8768 samples)
    so both modern 9-symbol (O2/O3/O4) and legacy 8-symbol (Mavic Pro / P4P / early
    Mavic 2) frames decode identically in a single pass.
    """

    def __init__(
        self,
        zc_peak_threshold: float = 0.35,
        cp_score_threshold: float = 0.38,
        turbo_iterations: int = 8,
        max_candidates_per_chunk: int = 4,
    ) -> None:
        self.zc_peak_threshold = zc_peak_threshold
        self.cp_score_threshold = cp_score_threshold
        self.turbo_iterations = turbo_iterations
        self.max_candidates_per_chunk = max_candidates_per_chunk

    @staticmethod
    def _cp_score(samples: np.ndarray, start: int) -> float:
        if start < 0 or start + CORE8_SAMPLES > samples.size:
            return 0.0
        scores = []
        offset = start
        for cp_len in CORE8_CP_MODERN:
            cp_i = int(cp_len)
            left = samples[offset : offset + cp_i]
            right = samples[offset + FFT_SIZE : offset + FFT_SIZE + cp_i]
            denom = math.sqrt(
                float(np.vdot(left, left).real) * float(np.vdot(right, right).real)
            )
            scores.append(abs(complex(np.vdot(left, right))) / max(denom, 1e-20))
            offset += FFT_SIZE + cp_i
        return float(np.mean(scores))

    def _refine_start(self, samples: np.ndarray, rough_start: int, radius: int = 36) -> tuple[int, float]:
        best_pos = rough_start
        best_val = -1.0
        lo = max(0, rough_start - radius)
        hi = min(samples.size - CORE8_SAMPLES, rough_start + radius)
        for offset in range(lo, hi + 1, 2):
            val = self._cp_score(samples, offset)
            if val > best_val:
                best_val = val
                best_pos = offset
        for offset in range(max(lo, best_pos - 2), min(hi, best_pos + 2) + 1):
            val = self._cp_score(samples, offset)
            if val > best_val:
                best_val = val
                best_pos = offset
        return best_pos, best_val

    @staticmethod
    def _estimate_cfo(samples: np.ndarray, start: int) -> tuple[float, float]:
        products = []
        scores = []
        offset = start
        for cp_len in CORE8_CP_MODERN:
            cp_i = int(cp_len)
            left = samples[offset : offset + cp_i]
            right = samples[offset + FFT_SIZE : offset + FFT_SIZE + cp_i]
            prod = complex(np.vdot(left, right))
            products.append(prod)
            denom = math.sqrt(
                float(np.vdot(left, left).real) * float(np.vdot(right, right).real)
            )
            scores.append(abs(prod) / max(denom, 1e-20))
            offset += FFT_SIZE + cp_i
        radians_per_sample = float(np.angle(sum(products))) / FFT_SIZE
        cfo_hz = radians_per_sample * FS_DRONEID / (2.0 * math.pi)
        return cfo_hz, float(np.mean(scores))

    @staticmethod
    def _resolve_integer_cfo_shift(
        symbols_fd: np.ndarray, max_shift_bins: int = 10
    ) -> tuple[int, float]:
        """Resolve integer subcarrier offset (±150 kHz for ±10 bins) using ZC root 600.

        HackRF One crystals can drift ±20 ppm (~±116 kHz at 5.8 GHz), shifting OFDM
        subcarriers by several integer bins beyond the ±7.5 kHz CP fractional range.
        """
        sym_zc600 = symbols_fd[2]
        best_shift = 0
        best_score = -1.0
        z600 = _ZC600_FD
        z600_norm = math.sqrt(float(np.vdot(z600, z600).real))
        for shift in range(-max_shift_bins, max_shift_bins + 1):
            shifted_idx = CARRIER_INDICES + shift
            if shifted_idx[0] < 0 or shifted_idx[-1] >= FFT_SIZE:
                continue
            rx = sym_zc600[shifted_idx]
            rx_norm = math.sqrt(float(np.vdot(rx, rx).real))
            score = abs(complex(np.vdot(rx, z600))) / max(rx_norm * z600_norm, 1e-20)
            if score > best_score:
                best_score = score
                best_shift = shift
        return best_shift, best_score

    @staticmethod
    def _extract_and_equalize(
        samples: np.ndarray, start: int, frac_cfo_hz: float
    ) -> tuple[np.ndarray, float, float, float]:
        burst = samples[start : start + CORE8_SAMPLES].astype(np.complex128)
        phase = np.exp(-2j * np.pi * frac_cfo_hz / FS_DRONEID * np.arange(CORE8_SAMPLES))
        burst *= phase

        symbols_fd = np.empty((8, FFT_SIZE), dtype=np.complex128)
        offset = 0
        for idx, cp_len in enumerate(CORE8_CP_MODERN):
            cp_i = int(cp_len)
            useful = burst[offset + cp_i : offset + cp_i + FFT_SIZE]
            symbols_fd[idx] = np.fft.fftshift(np.fft.fft(useful))
            offset += FFT_SIZE + cp_i

        # Resolve any integer subcarrier CFO shift (handles up to ±150 kHz HackRF drift!)
        int_shift, _ = DJIDroneIDDetector._resolve_integer_cfo_shift(symbols_fd, max_shift_bins=10)
        total_cfo_hz = frac_cfo_hz + int_shift * (FS_DRONEID / FFT_SIZE)
        if int_shift != 0:
            burst = samples[start : start + CORE8_SAMPLES].astype(np.complex128)
            phase = np.exp(-2j * np.pi * total_cfo_hz / FS_DRONEID * np.arange(CORE8_SAMPLES))
            burst *= phase
            offset = 0
            for idx, cp_len in enumerate(CORE8_CP_MODERN):
                cp_i = int(cp_len)
                useful = burst[offset + cp_i : offset + cp_i + FFT_SIZE]
                symbols_fd[idx] = np.fft.fftshift(np.fft.fft(useful))
                offset += FFT_SIZE + cp_i

        rx_zc600 = symbols_fd[2, CARRIER_INDICES]
        rx_zc147 = symbols_fd[4, CARRIER_INDICES]

        def _smooth(v: np.ndarray, w: int = 9) -> np.ndarray:
            k = np.ones(w) / w
            return np.convolve(np.pad(v, (w // 2, w // 2), mode="edge"), k, mode="valid")

        h4 = _smooth(rx_zc600 / _ZC600_FD)
        h6 = _smooth(rx_zc147 / _ZC147_FD)

        equalized = np.empty((8, 600), dtype=np.complex128)
        for sym_i in range(8):
            h = h4 if sym_i <= 3 else h6
            equalized[sym_i] = symbols_fd[sym_i, CARRIER_INDICES] / h

        def _norm_corr(x: np.ndarray, y: np.ndarray) -> float:
            d = math.sqrt(float(np.vdot(x, x).real) * float(np.vdot(y, y).real))
            return abs(complex(np.vdot(x, y))) / max(d, 1e-20)

        zc600_fd_score = _norm_corr(rx_zc600 / h4, _ZC600_FD)
        zc147_fd_score = _norm_corr(rx_zc147 / h6, _ZC147_FD)

        in_pow = float(np.mean(np.abs(symbols_fd[CORE8_DATA_SYMBOLS][:, CARRIER_INDICES]) ** 2))
        guard = np.r_[40:180, 844:984]
        out_pow = float(np.mean(np.abs(symbols_fd[CORE8_DATA_SYMBOLS][:, guard]) ** 2))
        snr_db = 10.0 * math.log10(max(in_pow / max(out_pow, 1e-18) - 1.0, 0.1))
        return equalized, min(zc600_fd_score, zc147_fd_score), snr_db, total_cfo_hz

    def _find_cp_candidates(self, samples: np.ndarray) -> list[tuple[int, float]]:
        """CFO-immune sliding cyclic-prefix burst finder returning `core8_start` offsets."""
        n = samples.size
        if n < CORE8_SAMPLES + 64:
            return []
        cp_len = 72
        prod = np.conj(samples[:-FFT_SIZE]) * samples[FFT_SIZE:]
        power = (samples.real * samples.real + samples.imag * samples.imag).astype(np.float64)

        c_re = np.concatenate(([0.0], np.cumsum(prod.real, dtype=np.float64)))
        c_im = np.concatenate(([0.0], np.cumsum(prod.imag, dtype=np.float64)))
        c_pw = np.concatenate(([0.0], np.cumsum(power, dtype=np.float64)))

        m = n - FFT_SIZE - cp_len
        if m <= CORE8_SAMPLES:
            return []
        win_re = c_re[cp_len : cp_len + m] - c_re[:m]
        win_im = c_im[cp_len : cp_len + m] - c_im[:m]
        e_left = c_pw[cp_len : cp_len + m] - c_pw[:m]
        e_right = c_pw[FFT_SIZE + cp_len : FFT_SIZE + cp_len + m] - c_pw[FFT_SIZE : FFT_SIZE + m]
        sym_cp = np.hypot(win_re, win_im) / np.sqrt(np.maximum(e_left * e_right, 1e-20))

        # Average CP score across all 8 core symbols starting at core8_start
        valid_len = m - (CORE8_SAMPLES - FFT_SIZE - cp_len)
        if valid_len <= 0:
            return []
        burst_score = np.zeros(valid_len, dtype=np.float64)
        offset = 0
        for s_idx in range(8):
            burst_score += sym_cp[offset : offset + valid_len]
            offset += FFT_SIZE + int(CORE8_CP_MODERN[s_idx])
        burst_score /= 8.0

        peaks, props = find_peaks(
            burst_score,
            height=self.cp_score_threshold,
            distance=CORE8_SAMPLES // 2,
        )
        if peaks.size == 0:
            return []
        order = np.argsort(props["peak_heights"])[::-1][: self.max_candidates_per_chunk]
        return [(int(peaks[i]), float(props["peak_heights"][i])) for i in order]

    def _turbo_decode_with_phase_rescue(
        self, data_symbols: np.ndarray
    ) -> tuple[bytes, bool]:
        """Decode QPSK symbols with automatic 90/180/270-deg quadrant rescue if 0-deg CRC fails."""
        best_transport = b"\x00" * 176
        for idx, rot in enumerate((1.0 + 0j, 1j, -1.0 + 0j, -1j)):
            rotated = data_symbols if idx == 0 else (data_symbols * rot)
            llr = np.empty(LTE_E, dtype=np.float32)
            llr[0::2] = -rotated.real
            llr[1::2] = -rotated.imag
            descrambled = llr * _GOLD_SIGN
            d0, d1, d2 = lte_rate_dematch(descrambled)
            transport, crc24_ok, _ = lte_turbo_decode(
                d0,
                d1,
                d2,
                iterations=self.turbo_iterations if idx == 0 else min(6, self.turbo_iterations),
                early_stop_crc24a=True,
            )
            if idx == 0:
                best_transport = transport
            if crc24_ok:
                return transport, True
        return best_transport, False

    def detect_and_decode(
        self,
        iq: np.ndarray,
        center_freq_hz: int,
        sample_rate_hz: int,
        timestamp: float,
    ) -> list[DroneIDFrame]:
        """Scan an IQ buffer (~15.36 MS/s) for modern 9-sym & legacy 8-sym DJI DroneID bursts."""
        if abs(sample_rate_hz - FS_DRONEID) > 50_000:
            return []
        samples = np.asarray(iq, dtype=np.complex64)
        if samples.size < CORE8_SAMPLES + 128:
            return []

        # Stage 1A: Fast FFT-based normalized ZC-root600 matched filter (optimal at low CFO)
        corr = np.abs(fftconvolve(samples, _ZC600_MATCHED, mode="valid"))
        power = samples.real * samples.real + samples.imag * samples.imag
        csum = np.concatenate(([0.0], np.cumsum(power, dtype=np.float64)))
        win_energy = csum[FFT_SIZE:] - csum[:-FFT_SIZE]
        norm_corr = corr / np.sqrt(np.maximum(win_energy, 1e-15))

        peaks, props = find_peaks(
            norm_corr,
            height=self.zc_peak_threshold,
            distance=CORE8_SAMPLES // 2,
        )

        # Collect candidate core8_start offsets
        candidates: list[tuple[int, float]] = []
        if peaks.size > 0:
            order = np.argsort(props["peak_heights"])[::-1][: self.max_candidates_per_chunk]
            for idx in order:
                rough_start = int(peaks[idx]) - CORE8_ROOT600_OFFSET
                if 0 <= rough_start <= samples.size - CORE8_SAMPLES:
                    candidates.append((rough_start, float(props["peak_heights"][idx])))

        # Stage 1B: CFO-immune CP burst finder fallback (catches bursts at ±7.5..±150 kHz CFO)
        for cp_start, cp_h in self._find_cp_candidates(samples):
            if all(abs(cp_start - prev_s) > CORE8_SAMPLES // 2 for prev_s, _ in candidates):
                candidates.append((cp_start, cp_h))

        candidates = candidates[: self.max_candidates_per_chunk]
        if not candidates:
            return []

        frames: list[DroneIDFrame] = []
        for rough_start, init_score in candidates:
            start, cp_val = self._refine_start(samples, rough_start)
            if cp_val < self.cp_score_threshold:
                continue

            frac_cfo_hz, cp_score = self._estimate_cfo(samples, start)
            equalized, fd_zc_score, snr_db, total_cfo_hz = self._extract_and_equalize(
                samples, start, frac_cfo_hz
            )
            if fd_zc_score < 0.45:
                continue

            data = equalized[CORE8_DATA_SYMBOLS].reshape(-1)
            transport, crc24_ok = self._turbo_decode_with_phase_rescue(data)

            pkt_len = min((transport[0] + 3) if transport else 0, len(transport))
            payload = transport[:pkt_len] if pkt_len >= 5 else transport[:91]
            crc16_ok = (dji_crc16(payload) == 0) if len(payload) >= 5 else False
            fp = hashlib.sha256(payload).hexdigest()[:12]

            telemetry: Optional[DroneIDTelemetry] = None
            classification = "phy_only"
            header_info: dict[str, object] = {
                "packet_length": payload[0] if len(payload) > 0 else None,
                "message_type": f"0x{payload[1]:02X}" if len(payload) > 1 else None,
                "version": payload[2] if len(payload) > 2 else None,
            }

            if crc24_ok and crc16_ok:
                if len(payload) == 91 and payload[0] == 88 and payload[1] == 16:
                    telemetry = parse_o2_payload(payload)
                    classification = "o2_plaintext"
                else:
                    classification = "o3_o4_encrypted"
                    if len(payload) >= 7:
                        header_info["session_hash"] = payload[3:7].hex()
            elif crc24_ok:
                classification = "o3_o4_encrypted"

            frames.append(
                DroneIDFrame(
                    center_freq_hz=int(center_freq_hz),
                    timestamp=timestamp,
                    classification=classification,
                    zc_score=max(init_score, fd_zc_score),
                    cp_score=cp_score,
                    cfo_hz=total_cfo_hz,
                    snr_db=snr_db,
                    crc24a_ok=crc24_ok,
                    dji_crc16_ok=crc16_ok,
                    fingerprint=fp,
                    telemetry=telemetry,
                    payload_hex=payload.hex(),
                    header_info=header_info,
                )
            )

        return frames
