"""Fast Welch/Hann Power Spectral Density, DC masking, and spectral region extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import percentile_filter


@dataclass(slots=True)
class SpectralRegion:
    """Contiguous occupied RF energy block above the local noise floor."""

    start_bin: int
    end_bin: int
    start_freq_hz: float
    end_freq_hz: float
    center_freq_hz: float
    bandwidth_hz: float
    peak_power_db: float
    mean_power_db: float
    noise_floor_db: float
    snr_db: float
    flatness_std_db: float
    peak_to_mean_db: float


@dataclass(slots=True)
class PSDResult:
    """Computed PSD frame with calibrated dB/bin power and robust noise floor."""

    freqs_hz: np.ndarray
    power_db: np.ndarray
    baseline_db: np.ndarray
    noise_floor_db: float
    center_freq_hz: float
    sample_rate_hz: float
    bin_width_hz: float


def compute_psd(
    iq: np.ndarray,
    center_freq_hz: float,
    sample_rate_hz: float,
    fft_size: int = 2048,
    max_segments: int = 32,
    dc_guard_hz: float = 60_000.0,
) -> PSDResult:
    """Compute Hann-windowed averaged PSD with DC-spike interpolation and rolling baseline."""
    arr = np.asarray(iq, dtype=np.complex64)
    n_avail = arr.size
    if n_avail < fft_size:
        padded = np.zeros(fft_size, dtype=np.complex64)
        padded[:n_avail] = arr
        segments = padded.reshape(1, fft_size)
    else:
        n_segs = n_avail // fft_size
        segments = arr[: n_segs * fft_size].reshape(n_segs, fft_size)
        if n_segs > max_segments:
            idx = np.linspace(0, n_segs - 1, max_segments, dtype=int)
            segments = segments[idx]

    # Remove per-segment DC bias before windowing
    segments = segments - np.mean(segments, axis=1, keepdims=True)

    window = np.hanning(fft_size).astype(np.float32)
    win_energy = float(np.sum(window * window))
    spec = np.fft.fftshift(np.fft.fft(segments * window, axis=1), axes=1)
    # Power per bin in dBFS (relative to full-scale complex tone)
    bin_power = np.mean(spec.real * spec.real + spec.imag * spec.imag, axis=0) / (
        fft_size * win_energy
    )
    power_db = (10.0 * np.log10(np.maximum(bin_power, 1e-16))).astype(np.float32)

    freqs_hz = center_freq_hz + np.fft.fftshift(
        np.fft.fftfreq(fft_size, d=1.0 / sample_rate_hz)
    )
    bin_width_hz = float(sample_rate_hz / fft_size)

    # Interpolate across receiver DC LO leakage notch so it never creates fake peaks
    dc_bins = max(2, int(round(dc_guard_hz / bin_width_hz)))
    mid = fft_size // 2
    lo = max(0, mid - dc_bins)
    hi = min(fft_size - 1, mid + dc_bins)
    if lo > 0 and hi < fft_size - 1:
        power_db[lo : hi + 1] = np.linspace(
            power_db[lo - 1], power_db[hi + 1], hi - lo + 1, dtype=np.float32
        )

    # Rolling 10th-percentile baseline + 5th-percentile global floor ensure
    # wideband 18-20 MHz Wi-Fi / DJI OFDM signals occupying up to 90% of a
    # 20 MHz HackRF window do not pull up the noise-floor reference.
    kernel_bins = max(31, int(round(4_000_000.0 / bin_width_hz)) | 1)
    kernel_bins = min(kernel_bins, max(5, (fft_size // 2) | 1))
    baseline_db = percentile_filter(
        power_db, percentile=10.0, size=kernel_bins, mode="nearest"
    ).astype(np.float32)
    noise_floor_db = float(np.percentile(power_db, 5.0))

    return PSDResult(
        freqs_hz=freqs_hz,
        power_db=power_db,
        baseline_db=baseline_db,
        noise_floor_db=noise_floor_db,
        center_freq_hz=float(center_freq_hz),
        sample_rate_hz=float(sample_rate_hz),
        bin_width_hz=bin_width_hz,
    )


def extract_regions(
    psd: PSDResult,
    snr_threshold_db: float = 9.5,
    min_bandwidth_hz: float = 150_000.0,
    max_gap_hz: float = 300_000.0,
    edge_guard_hz: float = 1_000_000.0,
) -> list[SpectralRegion]:
    """Segment above-threshold PSD bins into contiguous occupied regions with shape metrics."""
    # Mild 3-bin smoothing reduces Rayleigh bin variance before thresholding
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    smooth = np.convolve(psd.power_db, kernel, mode="same")
    # Compare against the lower of rolling baseline and global floor + 2 dB
    # so a very wide 20 MHz signal filling most of the window still stands out.
    ref_floor = np.minimum(psd.baseline_db, psd.noise_floor_db + 2.0)
    excess = smooth - ref_floor

    usable = np.abs(psd.freqs_hz - psd.center_freq_hz) <= (
        psd.sample_rate_hz * 0.5 - edge_guard_hz
    )
    occupied = (excess >= snr_threshold_db) & usable
    indices = np.flatnonzero(occupied)
    if indices.size == 0:
        return []

    max_gap_bins = max(1, int(round(max_gap_hz / psd.bin_width_hz)))
    min_bins = max(2, int(round(min_bandwidth_hz / psd.bin_width_hz)))

    groups: list[tuple[int, int]] = []
    start = int(indices[0])
    prev = start
    for idx in indices[1:]:
        idx_i = int(idx)
        if idx_i - prev - 1 <= max_gap_bins:
            prev = idx_i
        else:
            groups.append((start, prev))
            start = idx_i
            prev = idx_i
    groups.append((start, prev))

    regions: list[SpectralRegion] = []
    for s, e in groups:
        width_bins = e - s + 1
        if width_bins < min_bins:
            continue
        seg_db = smooth[s : e + 1]
        seg_freqs = psd.freqs_hz[s : e + 1]
        seg_floor = float(np.median(ref_floor[s : e + 1]))
        lin = np.power(10.0, seg_db / 10.0)
        lin_sum = float(np.sum(lin))
        center = (
            float(np.sum(seg_freqs * lin) / lin_sum)
            if lin_sum > 0
            else float(0.5 * (seg_freqs[0] + seg_freqs[-1]))
        )
        peak_db = float(np.max(seg_db))
        mean_db = float(np.mean(seg_db))

        # Interior flatness (exclude 15% roll-off edges on each side)
        trim = max(1, int(width_bins * 0.15))
        interior = seg_db[trim : width_bins - trim] if width_bins > 2 * trim + 2 else seg_db
        flatness_std_db = float(np.std(interior))
        peak_to_mean_db = peak_db - mean_db

        regions.append(
            SpectralRegion(
                start_bin=s,
                end_bin=e,
                start_freq_hz=float(seg_freqs[0]),
                end_freq_hz=float(seg_freqs[-1]),
                center_freq_hz=center,
                bandwidth_hz=float(width_bins * psd.bin_width_hz),
                peak_power_db=peak_db,
                mean_power_db=mean_db,
                noise_floor_db=seg_floor,
                snr_db=mean_db - seg_floor,
                flatness_std_db=flatness_std_db,
                peak_to_mean_db=peak_to_mean_db,
            )
        )

    return regions
