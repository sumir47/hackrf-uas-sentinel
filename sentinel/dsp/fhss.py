"""Multi-band RC & Telemetry FHSS detector (ELRS, TBS Crossfire, FrSky, SiK 433/868/915/2400 MHz)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from sentinel.dsp.psd import PSDResult, compute_psd, extract_regions


@dataclass(slots=True)
class FHSSDetection:
    """Detected frequency-hopping RC control or telemetry link."""

    band: str
    protocol_hint: str
    center_freq_hz: float
    hop_span_hz: float
    distinct_channels: int
    hop_count: int
    snr_db: float
    bandwidth_hz: float
    noise_floor_db: float
    score: float


class FHSSDetector:
    """Tracks narrowband/medium-band bursts across time to detect genuine FHSS hopping.

    Uses STFT time-sliced PSD analysis (so brief 2-5 ms 250/500 Hz ELRS/Crossfire
    packets are not smeared by long averaging) and requires at least 3 distinct
    frequency clusters + `hop_min_changes` sequential hops to reject static pairs.
    """

    def __init__(
        self,
        snr_threshold_db: float = 10.0,
        min_bw_hz: float = 80_000.0,
        max_bw_hz: float = 3_000_000.0,
        hop_min_delta_hz: float = 350_000.0,
        hop_min_changes: int = 3,
        history_seconds: float = 10.0,
    ) -> None:
        self.snr_threshold_db = snr_threshold_db
        self.min_bw_hz = min_bw_hz
        self.max_bw_hz = max_bw_hz
        self.hop_min_delta_hz = hop_min_delta_hz
        self.hop_min_changes = hop_min_changes
        self.history_seconds = history_seconds
        self._history: dict[str, deque[tuple[float, float, float, float, float]]] = {}

    @staticmethod
    def _protocol_hint(band: str, mean_bw_hz: float) -> str:
        bw_khz = mean_bw_hz / 1e3
        if band == "915MHz":
            return "ELRS / Crossfire 915MHz" if bw_khz <= 800 else "SiK / 915MHz FHSS"
        if band == "868MHz":
            return "ELRS / Crossfire 868MHz"
        if band == "433MHz":
            return "433MHz RC / LoRa Telemetry"
        if band == "2.4GHz":
            return "ELRS / FrSky 2.4GHz FHSS"
        return f"{band} FHSS"

    def process_iq(
        self,
        band: str,
        iq: np.ndarray,
        center_freq_hz: float,
        sample_rate_hz: float,
        timestamp: float,
        fft_size: int = 2048,
        time_slices: int = 4,
    ) -> Optional[FHSSDetection]:
        """STFT-sliced FHSS detection directly on IQ (preserves brief 2-5 ms ELRS hops)."""
        arr = np.asarray(iq, dtype=np.complex64)
        min_slice = fft_size * 2
        if arr.size < min_slice * 2 or time_slices <= 1:
            psd = compute_psd(arr, center_freq_hz, sample_rate_hz, fft_size=fft_size)
            return self.process_psd(band, psd, timestamp)

        n_slices = min(time_slices, arr.size // min_slice)
        slice_len = arr.size // n_slices
        dt_slice = slice_len / max(sample_rate_hz, 1.0)
        latest: Optional[FHSSDetection] = None
        for i in range(n_slices):
            seg = arr[i * slice_len : (i + 1) * slice_len]
            psd = compute_psd(
                seg, center_freq_hz, sample_rate_hz, fft_size=fft_size, max_segments=8
            )
            det = self.process_psd(band, psd, timestamp + i * dt_slice)
            if det is not None:
                latest = det
        return latest

    def process_psd(
        self, band: str, psd: PSDResult, timestamp: float
    ) -> Optional[FHSSDetection]:
        """Update per-band burst history from a PSD frame and return an FHSS detection if hopping."""
        regions = extract_regions(
            psd,
            snr_threshold_db=self.snr_threshold_db,
            min_bandwidth_hz=self.min_bw_hz,
            max_gap_hz=120_000.0,
            edge_guard_hz=max(250_000.0, psd.sample_rate_hz * 0.06),
        )
        narrow = [r for r in regions if self.min_bw_hz <= r.bandwidth_hz <= self.max_bw_hz]

        hist = self._history.setdefault(band, deque())
        for reg in narrow:
            hist.append(
                (timestamp, reg.center_freq_hz, reg.snr_db, reg.bandwidth_hz, reg.noise_floor_db)
            )

        cutoff = timestamp - self.history_seconds
        while hist and hist[0][0] < cutoff:
            hist.popleft()

        if len(hist) < self.hop_min_changes + 1:
            return None

        freqs = [entry[1] for entry in hist]
        clusters: list[float] = []
        for f in sorted(freqs):
            if not clusters or abs(f - clusters[-1]) >= self.hop_min_delta_hz:
                clusters.append(f)

        hop_transitions = sum(
            1
            for i in range(1, len(freqs))
            if abs(freqs[i] - freqs[i - 1]) >= self.hop_min_delta_hz
        )

        if len(clusters) < 3 or hop_transitions < self.hop_min_changes:
            return None

        snrs = [entry[2] for entry in hist]
        bws = [entry[3] for entry in hist]
        nfs = [entry[4] for entry in hist]
        mean_bw = float(np.mean(bws))
        span = float(max(freqs) - min(freqs))
        recent_freq = float(freqs[-1])
        mean_snr = float(np.mean(snrs[-5:]))

        chan_factor = min(1.0, (len(clusters) - 2) / 5.0)
        snr_factor = min(1.0, max(0.0, (mean_snr - self.snr_threshold_db) / 15.0))
        score = min(0.95, 0.50 + 0.30 * chan_factor + 0.15 * snr_factor)

        return FHSSDetection(
            band=band,
            protocol_hint=self._protocol_hint(band, mean_bw),
            center_freq_hz=recent_freq,
            hop_span_hz=span,
            distinct_channels=len(clusters),
            hop_count=hop_transitions,
            snr_db=mean_snr,
            bandwidth_hz=mean_bw,
            noise_floor_db=float(np.median(nfs)),
            score=score,
        )
