"""Integration tests for SentinelEngine, FastAPI REST API, and WebSocket stream in simulator mode."""

from __future__ import annotations

from fastapi.testclient import TestClient

from sentinel.config import SentinelConfig
from sentinel.engine.scanner import SentinelEngine
from sentinel.web.app import create_app


def test_engine_simulator_cycle_detects_all_drone_types():
    cfg = SentinelConfig(source="simulator", scan_mode="unified")
    engine = SentinelEngine(cfg)
    engine._source = None
    from sentinel.hardware.simulator import SimulatedHackRFSource

    src = SimulatedHackRFSource(seed=77)
    src.open()
    engine._source = src
    engine._running = True

    # Run 3 cycles so FHSS accumulates >= 3 distinct hops and spectral tracks confirm
    payload = {}
    for _ in range(3):
        payload = engine.run_single_cycle()

    engine._running = False
    src.close()

    categories = {c["category"] for c in payload["contacts"]}
    assert "DJI_DRONEID_O2" in categories
    assert "DJI_DRONEID_O4" in categories
    assert "ANALOG_FPV" in categories
    assert "DJI_OFDM" in categories
    assert "RC_FHSS" in categories
    assert payload["system_state"] == "CONFIRMED"
    assert payload["stats"]["wifi_clutter_suppressed"] >= 1

    o2 = [c for c in payload["contacts"] if c["category"] == "DJI_DRONEID_O2"][0]
    assert o2["telemetry"] is not None
    assert o2["telemetry"]["serial"] == "1581F5BKD2345678"
    assert abs(o2["telemetry"]["latitude"] - 12.9716) < 0.05


def test_fastapi_rest_and_websocket_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr("sentinel.config.DEFAULT_CONFIG_PATH", tmp_path / "config.json")
    cfg = SentinelConfig(source="simulator", scan_mode="dji_priority")
    engine = SentinelEngine(cfg)
    app = create_app(engine, auto_start=False)

    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "HACKRF UAS SENTINEL" in r.text

        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        assert r_state.json()["running"] is False

        r_cfg = client.patch(
            "/api/config",
            json={"rf": {"amp_enable": True, "lna_gain": 40, "vga_gain": 36}},
        )
        assert r_cfg.status_code == 200
        assert r_cfg.json()["config"]["rf"]["lna_gain"] == 40

        r_start = client.post("/api/start")
        assert r_start.status_code == 200
        assert r_start.json()["hardware"]["backend"] == "simulator"

        with client.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            assert msg["type"] in ("state", "spectrum")

        r_stop = client.post("/api/stop")
        assert r_stop.status_code == 200
