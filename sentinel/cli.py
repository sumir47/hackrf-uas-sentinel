"""Command-line entry point for HackRF UAS Sentinel (Web Dashboard or Headless CLI)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import uvicorn

from sentinel.config import SentinelConfig
from sentinel.engine.scanner import SentinelEngine
from sentinel.web.app import create_app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="uas-sentinel",
        description="HackRF One Passive UAS Detector — DJI DroneID (O2/O3/O4), DJI OFDM, Analog FPV, RC FHSS",
    )
    p.add_argument(
        "--mode",
        choices=["unified", "dji_priority", "fpv_58", "rc_fhss"],
        default=None,
        help="Scan mode (default from config.json or 'unified').",
    )
    p.add_argument(
        "--source",
        choices=["auto", "libhackrf", "cli", "simulator"],
        default=None,
        help="SDR backend (default: auto).",
    )
    p.add_argument(
        "--simulate",
        action="store_true",
        help="Shortcut for --source simulator (synthetic DJI O2/O4 + FPV + ELRS IQ).",
    )
    p.add_argument(
        "--headless",
        action="store_true",
        help="Run in terminal-only mode without launching the web dashboard.",
    )
    p.add_argument("--host", default=None, help="Web dashboard bind host (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=None, help="Web dashboard port (default: 8080).")
    p.add_argument("--no-autostart", action="store_true", help="Open web UI in STANDBY mode.")
    p.add_argument("--config", type=Path, default=None, help="Path to custom config.json.")
    return p


def _run_headless(engine: SentinelEngine) -> int:
    try:
        hw = engine.start()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print("=" * 78)
    print(f" HACKRF UAS SENTINEL | {hw.board_name} ({hw.backend}) | mode={engine.config.scan_mode}")
    print(" Press Ctrl+C to stop.")
    print("=" * 78)

    try:
        while True:
            time.sleep(1.5)
            snap = engine.get_state_payload()
            state = snap["system_state"]
            contacts = snap["contacts"]
            stats = snap["stats"]
            print(
                f"\n[SWEEP #{snap['sweep_count']}] STATE={state} | "
                f"Contacts={stats['active_contacts']} | "
                f"DroneID={stats['droneid_frames_decoded']} | "
                f"WiFiFiltered={stats['wifi_clutter_suppressed']} | "
                f"Cycle={snap['cycle_ms']:.0f}ms"
            )
            for c in contacts:
                tel = c.get("telemetry")
                gps = ""
                if tel:
                    gps = (
                        f" | GPS=({tel['latitude']:.5f}, {tel['longitude']:.5f}) "
                        f"H={tel['height_m']:.1f}m"
                    )
                print(
                    f"  -> [{c['state']:9s}] {c['category']:14s} | {c['label']} "
                    f"@ {c['center_freq_mhz']:.2f} MHz | SNR={c['snr_db']:.1f} dB | "
                    f"Conf={int(c['confidence'] * 100)}%{gps}"
                )
    except KeyboardInterrupt:
        print("\nStopping scanner...")
    finally:
        engine.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = SentinelConfig.load(args.config)
    if args.mode:
        cfg.scan_mode = args.mode
    if args.simulate:
        cfg.source = "simulator"
    elif args.source:
        cfg.source = args.source
    if args.host:
        cfg.web_host = args.host
    if args.port:
        cfg.web_port = args.port

    engine = SentinelEngine(cfg)
    if args.headless:
        return _run_headless(engine)

    app = create_app(engine, auto_start=not args.no_autostart)
    print(f"HackRF UAS Sentinel Web Dashboard -> http://{cfg.web_host}:{cfg.web_port}")
    uvicorn.run(app, host=cfg.web_host, port=cfg.web_port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
