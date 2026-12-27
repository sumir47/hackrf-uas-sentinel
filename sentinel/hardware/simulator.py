"""Realistic HackRF int8 IQ simulator for hardware-free testing and live demo mode.

Generates physically accurate baseband IQ containing:
  1. DJI Air 2S (OcuSync 2) live orbiting DroneID burst on 2429.5 MHz @ 15.36 MS/s
     (full ZC root600/147 + Gold + 3GPP LTE Turbo + CRC-24A + DJI CRC-16 + GPS).
  2. DJI Mini 4 Pro (OcuSync 4) encrypted INFP DroneID burst on 5776.5 MHz @ 15.36 MS/s.
  3. 5.8 GHz Analog FPV Raceband R4 (5769 MHz) domed FM carrier.
  4. DJI 5.8 GHz 10 MHz flat-top OFDM video downlink (5805 MHz) & 2.4 GHz 10 MHz OFDM (2452 MHz).
  5. Static 20 MHz Wi-Fi AP clutter on Channel 6 (2437 MHz) to verify clutter rejection.
  6. ExpressLRS 915 MHz FHSS narrowband control link hopping across 904-926 MHz.
"""

from __future__ import annotations

import math
import time

import numpy as np

from sentinel.dsp.dji_droneid import (
    FS_DRONEID,
    DroneIDTelemetry,
    synthesize_o2_droneid_burst,
    synthesize_o4_encrypted_burst,
)
from sentinel.hardware.base import HardwareInfo, IQChunk, SDRSource


def _synth_bandlimited_ofdm(
    num_samples: int,
    sample_rate_hz: float,
    offset_hz: float,
    bw_hz: float,
    amplitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a crisp rectangular flat-top OFDM spectrum at `offset_hz`."""
    n_fft = 1 << (num_samples - 1).bit_length()
    n_fft = min(n_fft, 65536)
    reps = (num_samples + n_fft - 1) // n_fft
    freqs = np.fft.fftfreq(n_fft, d=1.0 / sample_rate_hz)
    mask = np.abs(freqs - offset_hz) <= (bw_hz * 0.5)
    if not np.any(mask):
        return np.zeros(num_samples, dtype=np.complex64)
    out = np.empty(reps * n_fft, dtype=np.complex64)
    n_active = int(np.count_nonzero(mask))
    for r in range(reps):
        spec = np.zeros(n_fft, dtype=np.complex64)
        # Random QPSK subcarriers -> authentic flat-top OFDM PSD
        re = rng.choice([-1.0, 1.0], size=n_active)
        im = rng.choice([-1.0, 1.0], size=n_active)
        spec[mask] = (re + 1j * im).astype(np.complex64)
        td = np.fft.ifft(spec)
        rms = float(np.sqrt(np.mean(td.real * td.real + td.imag * td.imag)))
        if rms > 0:
            td = td * (amplitude / rms)
        out[r * n_fft : (r + 1) * n_fft] = td
    return out[:num_samples]


def _synth_analog_fpv_fm(
    num_samples: int,
    sample_rate_hz: float,
    offset_hz: float,
    bw_hz: float,
    amplitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a realistic domed 5.8 GHz Analog FPV FM video carrier."""
    # Analog NTSC/PAL video FM has a strong carrier core + Gaussian video sidebands
    t = np.arange(num_samples, dtype=np.float64) / sample_rate_hz
    # Low-frequency horizontal line sync (~15.734 kHz) + Gaussian baseband modulation
    mod = 0.65 * np.sin(2.0 * np.pi * 15_734.0 * t) + 0.35 * rng.normal(
        0.0, 1.0, size=num_samples
    )
    # Smooth modulation so instantaneous frequency deviation stays within ±bw/2
    kernel = np.hanning(17)
    kernel /= kernel.sum()
    mod = np.convolve(mod, kernel, mode="same")
    dev_hz = bw_hz * 0.42
    phase = 2.0 * np.pi * offset_hz * t + 2.0 * np.pi * dev_hz * np.cumsum(mod) / sample_rate_hz
    return (amplitude * np.exp(1j * phase)).astype(np.complex64)


class SimulatedHackRFSource(SDRSource):
    """Drop-in HackRF One simulator emitting authentic int8-quantized UAS RF signals."""

    def __init__(self, seed: int = 2026) -> None:
        self._rng = np.random.default_rng(seed)
        self._open = False
        self._center_freq = 2_429_500_000
        self._sample_rate = 15_360_000
        self._lna_gain = 32
        self._vga_gain = 32
        self._amp_enable = True
        self._start_time = time.time()
        self._o2_seq = 1
        self._elrs_channels = [
            904_500_000,
            908_200_000,
            912_400_000,
            915_800_000,
            919_600_000,
            923_100_000,
            925_700_000,
        ]
        self._elrs_idx = 0

    def open(self) -> None:
        self._open = True
        self._start_time = time.time()

    def close(self) -> None:
        self._open = False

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
        self._lna_gain = int(lna_gain)
        self._vga_gain = int(vga_gain)
        self._amp_enable = bool(amp_enable)

    def _gain_scale(self) -> float:
        total_gain = self._lna_gain + self._vga_gain + (14 if self._amp_enable else 0)
        # Nominal default gain = 32 + 32 + 14 = 78 dB -> scale 1.0
        return float(10.0 ** ((total_gain - 78.0) / 40.0))

    def capture(self, num_samples: int, timeout_s: float = 3.0) -> IQChunk:
        if not self._open:
            raise RuntimeError("SimulatedHackRFSource is not open")

        # Cap simulation buffer size so UI stays snappy even for long DroneID dwells
        n = min(int(num_samples), 131_072)
        sr = float(self._sample_rate)
        fc = float(self._center_freq)
        gain = self._gain_scale()
        now = time.time()
        elapsed = now - self._start_time

        # Baseband thermal noise floor (~ -34 dBFS total, ~ -68 dB/bin at 2048 FFT)
        noise_sigma = 0.025
        iq = (
            self._rng.normal(0.0, noise_sigma, n)
            + 1j * self._rng.normal(0.0, noise_sigma, n)
        ).astype(np.complex64)

        # 1. DJI OcuSync 2 plaintext DroneID burst on 2429.5 MHz @ 15.36 MS/s
        if abs(sr - FS_DRONEID) < 50_000 and abs(fc - 2_429_500_000) < 2_000_000:
            angle = elapsed * 0.12
            # Realistic circular flight orbit around Bengaluru (12.9716 N, 77.5946 E)
            radius_deg = 0.0022
            lat = 12.9716 + radius_deg * math.sin(angle)
            lon = 77.5946 + radius_deg * math.cos(angle)
            tel = DroneIDTelemetry(
                serial="1581F5BKD2345678",
                product_type=63,
                model_name="DJI Air 2S",
                latitude=lat,
                longitude=lon,
                altitude_m=920.0 + 18.0 * math.sin(angle * 0.5),
                height_m=64.0 + 12.0 * math.sin(angle * 0.5),
                velocity_north_ms=6.5 * math.cos(angle),
                velocity_east_ms=-6.5 * math.sin(angle),
                velocity_up_ms=0.4 * math.cos(angle * 0.5),
                yaw_deg=(math.degrees(angle) + 90.0) % 360.0,
                pilot_latitude=12.9708,
                pilot_longitude=77.5938,
                home_latitude=12.9708,
                home_longitude=77.5938,
                sequence=self._o2_seq,
                version=2,
                uuid="SIM-AIR2S-01",
            )
            self._o2_seq = (self._o2_seq + 1) % 65535
            burst = synthesize_o2_droneid_burst(
                tel, cfo_hz=1450.0, snr_db=22.0, rng=self._rng
            )
            pos = int(n * 0.35)
            if pos + burst.size < n:
                iq[pos : pos + burst.size] += burst * min(1.5, gain)

        # 2. DJI OcuSync 4 encrypted DroneID burst on 5776.5 MHz @ 15.36 MS/s
        if abs(sr - FS_DRONEID) < 50_000 and abs(fc - 5_776_500_000) < 2_000_000:
            burst = synthesize_o4_encrypted_burst(
                session_hash=b"\xa4\x19\x7c\x02",
                packet_kind="INFP",
                cfo_hz=-1680.0,
                snr_db=20.0,
                rng=self._rng,
            )
            pos = int(n * 0.42)
            if pos + burst.size < n:
                iq[pos : pos + burst.size] += burst * min(1.5, gain)

        # Helper to check if a signal lies inside the current receiver passband
        half_bw = sr * 0.44

        # 3. 5.8 GHz Analog FPV Raceband R4 (5769 MHz, ~6.5 MHz FM dome)
        fpv_freq = 5_769_000_000.0
        if abs(fpv_freq - fc) <= half_bw:
            iq += _synth_analog_fpv_fm(
                n, sr, fpv_freq - fc, bw_hz=6_800_000.0, amplitude=0.22 * gain, rng=self._rng
            )

        # 4. DJI 5.8 GHz 10 MHz OFDM video downlink (5805 MHz)
        dji58_freq = 5_805_000_000.0
        if abs(dji58_freq - fc) <= half_bw:
            iq += _synth_bandlimited_ofdm(
                n, sr, dji58_freq - fc, bw_hz=10_000_000.0, amplitude=0.18 * gain, rng=self._rng
            )

        # 5. DJI 2.4 GHz 10 MHz OFDM video downlink (2452 MHz)
        dji24_freq = 2_452_000_000.0
        if abs(dji24_freq - fc) <= half_bw:
            iq += _synth_bandlimited_ofdm(
                n, sr, dji24_freq - fc, bw_hz=10_000_000.0, amplitude=0.17 * gain, rng=self._rng
            )

        # 6. Static 20 MHz Wi-Fi Channel 6 clutter (2437 MHz)
        wifi_freq = 2_437_000_000.0
        if abs(wifi_freq - fc) <= half_bw:
            iq += _synth_bandlimited_ofdm(
                n, sr, wifi_freq - fc, bw_hz=18_500_000.0, amplitude=0.13 * gain, rng=self._rng
            )

        # 7. ExpressLRS 915 MHz FHSS hopping burst (cycles through channels visible in current window)
        if 895_000_000.0 <= fc <= 935_000_000.0:
            visible = [ch for ch in self._elrs_channels if abs(ch - fc) <= half_bw]
            if visible:
                hop_freq = float(visible[self._elrs_idx % len(visible)])
                self._elrs_idx += 1
                iq += _synth_bandlimited_ofdm(
                    n, sr, hop_freq - fc, bw_hz=500_000.0, amplitude=0.18 * gain, rng=self._rng
                )

        # Quantize through authentic HackRF 8-bit signed ADC
        i8 = np.clip(np.round(iq.real * 127.0), -128, 127).astype(np.int8)
        q8 = np.clip(np.round(iq.imag * 127.0), -128, 127).astype(np.int8)
        iq_q = (i8.astype(np.float32) + 1j * q8.astype(np.float32)) / 128.0
        iq_q -= np.mean(iq_q)

        # Small pace sleep so simulation doesn't spin CPU at 100%
        time.sleep(0.035)

        return IQChunk(
            iq=iq_q,
            center_freq_hz=self._center_freq,
            sample_rate_hz=self._sample_rate,
            timestamp=now,
        )

    def info(self) -> HardwareInfo:
        return HardwareInfo(
            backend="simulator",
            online=self._open,
            board_name="Simulated HackRF One (Synthetic RF)",
            serial="SIM-00000001",
            error="",
        )
