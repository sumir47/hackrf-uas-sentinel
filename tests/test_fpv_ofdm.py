"""Unit tests for 5.8/2.4 GHz Analog FPV vs DJI OFDM vs Wi-Fi clutter classification."""

from __future__ import annotations

import numpy as np

from sentinel.dsp.fpv_ofdm import FPVOFDMClassifier, nearest_fpv_channel
from sentinel.dsp.psd import compute_psd
from sentinel.hardware.simulator import _synth_analog_fpv_fm, _synth_bandlimited_ofdm


def test_nearest_fpv_channel_mapping():
    assert nearest_fpv_channel(5_769_000_000) == "R4 (5769 MHz)"
    assert nearest_fpv_channel(5_806_000_000) == "R5 (5806 MHz)"
    assert nearest_fpv_channel(2_437_000_000) is None


def test_analog_fpv_58ghz_classified_correctly():
    rng = np.random.default_rng(11)
    n, sr, fc = 65_536, 20_000_000.0, 5_770_000_000.0
    iq = (rng.normal(0, 0.02, n) + 1j * rng.normal(0, 0.02, n)).astype(np.complex64)
    iq += _synth_analog_fpv_fm(n, sr, -1_000_000.0, bw_hz=6_800_000.0, amplitude=0.22, rng=rng)

    psd = compute_psd(iq, fc, sr, fft_size=2048)
    dets = FPVOFDMClassifier().classify_psd(psd)
    assert any(d.category == "ANALOG_FPV" and "R4" in d.channel_label for d in dets)


def test_dji_ofdm_58ghz_classified_as_ofdm():
    rng = np.random.default_rng(12)
    n, sr, fc = 65_536, 20_000_000.0, 5_805_000_000.0
    iq = (rng.normal(0, 0.02, n) + 1j * rng.normal(0, 0.02, n)).astype(np.complex64)
    iq += _synth_bandlimited_ofdm(n, sr, 0.0, bw_hz=10_000_000.0, amplitude=0.22, rng=rng)

    psd = compute_psd(iq, fc, sr, fft_size=2048)
    dets = FPVOFDMClassifier().classify_psd(psd)
    assert any(d.category == "DJI_OFDM" and d.band == "5.8GHz" for d in dets)


def test_wifi_channel6_flagged_as_wifi_clutter():
    rng = np.random.default_rng(13)
    n, sr, fc = 65_536, 20_000_000.0, 2_437_000_000.0
    iq = (rng.normal(0, 0.02, n) + 1j * rng.normal(0, 0.02, n)).astype(np.complex64)
    iq += _synth_bandlimited_ofdm(n, sr, 0.0, bw_hz=18_000_000.0, amplitude=0.18, rng=rng)

    psd = compute_psd(iq, fc, sr, fft_size=2048)
    dets = FPVOFDMClassifier().classify_psd(psd)
    assert any(d.category == "WIFI_CLUTTER" for d in dets)
