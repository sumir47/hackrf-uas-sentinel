"""Unit tests for multi-band RC/Telemetry FHSS hop detection vs static interferers."""

from __future__ import annotations

import numpy as np

from sentinel.dsp.fhss import FHSSDetector
from sentinel.dsp.psd import compute_psd
from sentinel.hardware.simulator import _synth_bandlimited_ofdm


def test_elrs_915_fhss_detected_across_hops():
    rng = np.random.default_rng(21)
    det = FHSSDetector(snr_threshold_db=9.0, hop_min_delta_hz=350_000.0, hop_min_changes=3)
    fc, sr, n = 915_000_000.0, 10_000_000.0, 32_768
    offsets = [-3_200_000.0, 1_100_000.0, -1_400_000.0, 2_800_000.0, 400_000.0]

    result = None
    for i, off in enumerate(offsets):
        iq = (rng.normal(0, 0.02, n) + 1j * rng.normal(0, 0.02, n)).astype(np.complex64)
        iq += _synth_bandlimited_ofdm(n, sr, off, bw_hz=450_000.0, amplitude=0.20, rng=rng)
        psd = compute_psd(iq, fc, sr, fft_size=2048)
        result = det.process_psd("915MHz", psd, timestamp=100.0 + i * 0.5)

    assert result is not None
    assert result.band == "915MHz"
    assert result.distinct_channels >= 4
    assert result.hop_count >= 3


def test_two_alternating_static_carriers_do_not_trigger_fhss():
    rng = np.random.default_rng(22)
    det = FHSSDetector(snr_threshold_db=9.0, hop_min_delta_hz=350_000.0, hop_min_changes=3)
    fc, sr, n = 915_000_000.0, 10_000_000.0, 32_768
    offsets = [-2_000_000.0, 2_000_000.0, -2_000_000.0, 2_000_000.0, -2_000_000.0]

    result = None
    for i, off in enumerate(offsets):
        iq = (rng.normal(0, 0.02, n) + 1j * rng.normal(0, 0.02, n)).astype(np.complex64)
        iq += _synth_bandlimited_ofdm(n, sr, off, bw_hz=450_000.0, amplitude=0.20, rng=rng)
        psd = compute_psd(iq, fc, sr, fft_size=2048)
        result = det.process_psd("915MHz", psd, timestamp=200.0 + i * 0.5)

    # Only 2 distinct clusters -> rejected!
    assert result is None


def test_stft_process_iq_detects_fast_hops_within_single_capture():
    """Verify STFT slicing detects a fast-hopping ELRS transmitter jumping 4 times inside one 40 ms capture."""
    rng = np.random.default_rng(23)
    det = FHSSDetector(snr_threshold_db=9.0, hop_min_delta_hz=350_000.0, hop_min_changes=3)
    fc, sr, slice_n = 915_000_000.0, 10_000_000.0, 16_384
    offsets = [-3_000_000.0, 1_500_000.0, -900_000.0, 2_700_000.0]

    slices = []
    for off in offsets:
        seg = (rng.normal(0, 0.02, slice_n) + 1j * rng.normal(0, 0.02, slice_n)).astype(np.complex64)
        seg += _synth_bandlimited_ofdm(slice_n, sr, off, bw_hz=450_000.0, amplitude=0.20, rng=rng)
        slices.append(seg)
    iq = np.concatenate(slices)

    result = det.process_iq("915MHz", iq, fc, sr, timestamp=300.0, fft_size=2048, time_slices=4)
    assert result is not None
    assert result.distinct_channels >= 4
    assert result.hop_count >= 3
