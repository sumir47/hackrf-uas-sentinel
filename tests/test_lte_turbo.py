"""Unit tests for pure-Python 3GPP TS 36.212 LTE Turbo FEC, rate matching, and CRC-24A."""

from __future__ import annotations

import numpy as np

from sentinel.dsp.lte_turbo import (
    LTE_D,
    LTE_E,
    LTE_F1,
    LTE_F2,
    LTE_K,
    _PI_IDX,
    append_crc24a,
    crc24a,
    lte_rate_dematch,
    lte_rate_match,
    lte_turbo_decode,
    lte_turbo_encode,
)


def test_qpp_interleaver_matches_3gpp_table_k1408():
    assert (LTE_K, LTE_F1, LTE_F2) == (1408, 43, 88)
    assert _PI_IDX.size == LTE_K
    assert len(set(_PI_IDX.tolist())) == LTE_K
    assert int(_PI_IDX[1]) == (43 + 88) % 1408


def test_crc24a_remainder_is_zero():
    msg = bytes(range(173))
    block = append_crc24a(msg)
    assert len(block) == 176
    assert crc24a(block) == 0
    # Flip 1 bit -> CRC must fail
    corrupted = bytearray(block)
    corrupted[42] ^= 0x04
    assert crc24a(bytes(corrupted)) != 0


def test_lte_turbo_roundtrip_with_awgn():
    rng = np.random.default_rng(7)
    payload_173 = bytes(rng.integers(0, 256, size=173, dtype=np.uint8))
    transport = append_crc24a(payload_173)

    d0, d1, d2 = lte_turbo_encode(transport)
    assert d0.size == LTE_D and d1.size == LTE_D and d2.size == LTE_D

    coded = lte_rate_match(d0, d1, d2)
    assert coded.size == LTE_E

    # Convert to noisy BPSK soft LLRs (+LLR = bit 1, -LLR = bit 0) at Es/N0 ~ 1.5 dB
    clean_llr = np.where(coded == 1, 1.0, -1.0).astype(np.float32)
    noisy_llr = clean_llr + rng.normal(0.0, 0.72, size=LTE_E).astype(np.float32)

    r0, r1, r2 = lte_rate_dematch(noisy_llr)
    decoded, crc_ok, iters = lte_turbo_decode(r0, r1, r2, iterations=8)

    assert crc_ok is True
    assert decoded == transport
    assert 1 <= iters <= 8
