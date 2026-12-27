"""Typed configuration models and JSON persistence for HackRF UAS Sentinel."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


class RFSettings(BaseModel):
    """HackRF One receiver front-end settings."""

    amp_enable: bool = Field(
        default=True,
        description="Enable HackRF +14 dB RF front-end amplifier (disable only near strong transmitters).",
    )
    lna_gain: int = Field(
        default=32, ge=0, le=40, description="IF LNA gain in dB (0-40 in 8 dB steps)."
    )
    vga_gain: int = Field(
        default=32, ge=0, le=62, description="Baseband VGA gain in dB (0-62 in 2 dB steps)."
    )
    droneid_dwell_ms: int = Field(
        default=350,
        ge=20,
        le=2000,
        description="Continuous dwell per DJI DroneID raster frequency (ms).",
    )
    sweep_dwell_ms: int = Field(
        default=40,
        ge=10,
        le=500,
        description="Continuous dwell per wideband 20 MHz sweep window (ms).",
    )


class DJIDroneIDSettings(BaseModel):
    """DJI OcuSync (O2 / O3 / O4) DroneID PHY detector & O2 decoder settings."""

    enabled: bool = True
    sample_rate_hz: int = 15_360_000
    zc_peak_threshold: float = Field(default=0.35, ge=0.1, le=0.95)
    cp_score_threshold: float = Field(default=0.38, ge=0.1, le=0.95)
    turbo_iterations: int = Field(default=8, ge=1, le=20)
    freqs_24ghz: list[int] = Field(
        default_factory=lambda: [
            2_399_500_000,
            2_414_500_000,
            2_429_500_000,
            2_444_500_000,
            2_459_500_000,
            2_474_500_000,
        ]
    )
    freqs_58ghz: list[int] = Field(
        default_factory=lambda: [
            5_741_500_000,
            5_756_500_000,
            5_771_500_000,
            5_776_500_000,
            5_786_500_000,
            5_796_500_000,
            5_801_500_000,
            5_816_500_000,
            5_831_500_000,
        ]
    )


class FPVOFDMSettings(BaseModel):
    """Wideband 2.4 / 5.8 GHz Analog FPV & DJI OFDM spectral classifier settings."""

    enabled: bool = True
    sample_rate_hz: int = 20_000_000
    window_step_hz: int = 16_000_000
    fft_size: int = 2048
    snr_threshold_db: float = Field(default=9.5, ge=3.0, le=40.0)
    fpv_min_bw_mhz: float = 3.0
    fpv_max_bw_mhz: float = 12.5
    ofdm_min_bw_mhz: float = 8.5
    ofdm_max_bw_mhz: float = 42.0
    ofdm_flatness_max_db: float = 4.5
    scan_24ghz: bool = True
    scan_58ghz: bool = True


class FHSSSettings(BaseModel):
    """Sub-GHz & 2.4 GHz RC/Telemetry FHSS (ELRS, Crossfire, FrSky) settings."""

    enabled: bool = True
    sample_rate_hz: int = 10_000_000
    fft_size: int = 2048
    snr_threshold_db: float = Field(default=10.0, ge=3.0, le=40.0)
    hop_min_delta_hz: float = 350_000.0
    hop_min_changes: int = 3
    history_seconds: float = 10.0
    bands: dict[str, tuple[int, int]] = Field(
        default_factory=lambda: {
            "433MHz": (433_050_000, 434_790_000),
            "868MHz": (863_000_000, 870_000_000),
            "915MHz": (902_000_000, 928_000_000),
        }
    )


class TrackerSettings(BaseModel):
    """Multi-contact confidence & hysteresis state-machine settings."""

    enter_observed: float = 0.25
    enter_suspected: float = 0.50
    enter_confirmed: float = 0.75
    exit_confirmed: float = 0.60
    exit_suspected: float = 0.35
    exit_observed: float = 0.15
    decay_per_second: float = 0.08
    contact_ttl_seconds: float = 18.0
    suppress_static_wifi: bool = True


class SentinelConfig(BaseModel):
    """Top-level configuration for HackRF UAS Sentinel."""

    source: Literal["auto", "libhackrf", "cli", "simulator"] = "auto"
    scan_mode: Literal["unified", "dji_priority", "fpv_58", "rc_fhss"] = "unified"
    rf: RFSettings = Field(default_factory=RFSettings)
    dji_droneid: DJIDroneIDSettings = Field(default_factory=DJIDroneIDSettings)
    fpv_ofdm: FPVOFDMSettings = Field(default_factory=FPVOFDMSettings)
    fhss: FHSSSettings = Field(default_factory=FHSSSettings)
    tracker: TrackerSettings = Field(default_factory=TrackerSettings)
    web_host: str = "127.0.0.1"
    web_port: int = 8080

    @classmethod
    def load(cls, path: Path | None = None) -> "SentinelConfig":
        cfg_path = path or DEFAULT_CONFIG_PATH
        if not cfg_path.exists():
            return cls()
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            return cls.model_validate(raw)
        except Exception:
            return cls()

    def save(self, path: Path | None = None) -> None:
        cfg_path = path or DEFAULT_CONFIG_PATH
        cfg_path.write_text(
            self.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
