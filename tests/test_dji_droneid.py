"""End-to-end tests for DJI OcuSync 2 plaintext & OcuSync 4 encrypted DroneID detection."""

from __future__ import annotations

import numpy as np

from sentinel.dsp.dji_droneid import (
    DJIDroneIDDetector,
    DroneIDTelemetry,
    FS_DRONEID,
    dji_crc16,
    pack_o2_payload,
    parse_o2_payload,
    synthesize_o2_droneid_burst,
    synthesize_o4_encrypted_burst,
)


def _quantize_hackrf_int8(iq: np.ndarray) -> np.ndarray:
    i8 = np.clip(np.round(iq.real * 127.0), -128, 127).astype(np.int8)
    q8 = np.clip(np.round(iq.imag * 127.0), -128, 127).astype(np.int8)
    return (i8.astype(np.float32) + 1j * q8.astype(np.float32)) / 128.0


def test_o2_payload_pack_unpack_and_crc():
    tel = DroneIDTelemetry(
        serial="1581F5BKD9988776",
        product_type=63,
        model_name="DJI Mini 2",
        latitude=28.6139,
        longitude=77.2090,
        altitude_m=245.5,
        height_m=52.0,
        velocity_north_ms=3.1,
        velocity_east_ms=-2.4,
        velocity_up_ms=0.5,
        yaw_deg=210.5,
        pilot_latitude=28.6130,
        pilot_longitude=77.2085,
        home_latitude=28.6130,
        home_longitude=77.2085,
        sequence=123,
        version=2,
        uuid="MINI2-TEST",
    )
    packed = pack_o2_payload(tel)
    assert len(packed) == 91
    assert dji_crc16(packed) == 0

    parsed = parse_o2_payload(packed)
    assert parsed is not None
    assert parsed.serial == "1581F5BKD9988776"
    assert parsed.model_name == "DJI Mini 2"
    assert abs(parsed.latitude - 28.6139) < 1e-4
    assert abs(parsed.longitude - 77.2090) < 1e-4
    assert abs(parsed.height_m - 52.0) < 0.2


def test_o2_droneid_detect_and_decode_through_hackrf_int8_cfo_noise():
    rng = np.random.default_rng(99)
    tel = DroneIDTelemetry(
        serial="1581F5BKD2345678",
        product_type=66,
        model_name="DJI Air 2S",
        latitude=12.9716,
        longitude=77.5946,
        altitude_m=935.0,
        height_m=60.0,
        velocity_north_ms=5.0,
        velocity_east_ms=-1.2,
        velocity_up_ms=0.2,
        yaw_deg=90.0,
        pilot_latitude=12.9708,
        pilot_longitude=77.5938,
        home_latitude=12.9708,
        home_longitude=77.5938,
        sequence=77,
        version=2,
        uuid="AIR2S-01",
    )
    burst = synthesize_o2_droneid_burst(tel, cfo_hz=2100.0, snr_db=13.0, rng=rng)
    buf = (rng.normal(0, 0.03, 90_000) + 1j * rng.normal(0, 0.03, 90_000)).astype(np.complex64)
    buf[25_000 : 25_000 + burst.size] += burst
    iq = _quantize_hackrf_int8(buf)

    det = DJIDroneIDDetector()
    frames = det.detect_and_decode(iq, 2_429_500_000, int(FS_DRONEID), 1000.0)
    assert len(frames) == 1
    fr = frames[0]
    assert fr.classification == "o2_plaintext"
    assert fr.crc24a_ok is True
    assert fr.dji_crc16_ok is True
    assert fr.telemetry is not None
    assert fr.telemetry.serial == "1581F5BKD2345678"
    assert fr.telemetry.model_name == "DJI Air 2S"
    assert abs(fr.telemetry.latitude - 12.9716) < 1e-4
    assert abs(fr.cfo_hz - 2100.0) < 250.0


def test_o4_encrypted_droneid_phy_and_double_crc_detection():
    rng = np.random.default_rng(101)
    burst = synthesize_o4_encrypted_burst(
        session_hash=b"\x11\x22\x33\x44", packet_kind="INFP", cfo_hz=-1800.0, snr_db=13.0, rng=rng
    )
    buf = (rng.normal(0, 0.03, 90_000) + 1j * rng.normal(0, 0.03, 90_000)).astype(np.complex64)
    buf[35_000 : 35_000 + burst.size] += burst
    iq = _quantize_hackrf_int8(buf)

    det = DJIDroneIDDetector()
    frames = det.detect_and_decode(iq, 5_776_500_000, int(FS_DRONEID), 1000.0)
    assert len(frames) == 1
    fr = frames[0]
    assert fr.classification == "o3_o4_encrypted"
    assert fr.crc24a_ok is True
    assert fr.dji_crc16_ok is True
    assert fr.header_info["session_hash"] == "11223344"


def test_pure_noise_produces_zero_false_positives():
    rng = np.random.default_rng(404)
    noise = (rng.normal(0, 0.08, 80_000) + 1j * rng.normal(0, 0.08, 80_000)).astype(np.complex64)
    det = DJIDroneIDDetector()
    frames = det.detect_and_decode(noise, 2_429_500_000, int(FS_DRONEID), 1000.0)
    assert frames == []


def test_high_cfo_58ghz_hackrf_crystal_drift_decodes_o2():
    """Verify decoding succeeds at +48.5 kHz CFO (~8.4 ppm at 5.8 GHz, >3 OFDM subcarriers)."""
    rng = np.random.default_rng(505)
    tel = DroneIDTelemetry(
        serial="1581F5BKD5800001",
        product_type=66,
        model_name="DJI Air 2S",
        latitude=12.9716,
        longitude=77.5946,
        altitude_m=940.0,
        height_m=55.0,
        velocity_north_ms=2.0,
        velocity_east_ms=1.5,
        velocity_up_ms=0.0,
        yaw_deg=45.0,
        pilot_latitude=12.9708,
        pilot_longitude=77.5938,
        home_latitude=12.9708,
        home_longitude=77.5938,
        sequence=88,
        version=2,
        uuid="DRIFT-58G",
    )
    burst = synthesize_o2_droneid_burst(tel, cfo_hz=48_500.0, snr_db=14.0, rng=rng)
    buf = (rng.normal(0, 0.03, 90_000) + 1j * rng.normal(0, 0.03, 90_000)).astype(np.complex64)
    buf[22_000 : 22_000 + burst.size] += burst
    iq = _quantize_hackrf_int8(buf)

    det = DJIDroneIDDetector()
    frames = det.detect_and_decode(iq, 5_776_500_000, int(FS_DRONEID), 1000.0)
    assert len(frames) == 1
    fr = frames[0]
    assert fr.classification == "o2_plaintext"
    assert fr.crc24a_ok is True
    assert fr.dji_crc16_ok is True
    assert fr.telemetry is not None
    assert fr.telemetry.serial == "1581F5BKD5800001"
    assert abs(fr.cfo_hz - 48_500.0) < 350.0


def test_legacy_8symbol_droneid_decodes_cleanly():
    """Verify legacy 8-symbol DJI OcuSync frames (Mavic Pro / P4P) decode identically."""
    rng = np.random.default_rng(606)
    tel = DroneIDTelemetry(
        serial="0M600LEG8SYM0001",
        product_type=16,
        model_name="DJI Mavic Pro",
        latitude=19.0760,
        longitude=72.8777,
        altitude_m=80.0,
        height_m=30.0,
        velocity_north_ms=1.0,
        velocity_east_ms=0.5,
        velocity_up_ms=0.0,
        yaw_deg=180.0,
        pilot_latitude=19.0755,
        pilot_longitude=72.8770,
        home_latitude=19.0755,
        home_longitude=72.8770,
        sequence=12,
        version=2,
        uuid="MAVICPRO-8",
    )
    burst = synthesize_o2_droneid_burst(
        tel, cfo_hz=-1200.0, snr_db=15.0, rng=rng, legacy_8sym=True
    )
    buf = (rng.normal(0, 0.03, 80_000) + 1j * rng.normal(0, 0.03, 80_000)).astype(np.complex64)
    buf[18_000 : 18_000 + burst.size] += burst
    iq = _quantize_hackrf_int8(buf)

    det = DJIDroneIDDetector()
    frames = det.detect_and_decode(iq, 2_414_500_000, int(FS_DRONEID), 1000.0)
    assert len(frames) == 1
    fr = frames[0]
    assert fr.classification == "o2_plaintext"
    assert fr.crc24a_ok is True and fr.dji_crc16_ok is True
    assert fr.telemetry is not None
    assert fr.telemetry.serial == "0M600LEG8SYM0001"
    assert fr.telemetry.model_name == "DJI Mavic Pro"
