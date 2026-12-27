"""Hardware SDR source interfaces and backend factory."""

from __future__ import annotations

from sentinel.config import SentinelConfig
from sentinel.hardware.base import HardwareInfo, IQChunk, SDRSource
from sentinel.hardware.libhackrf import HackRFCLISource, LibHackRFSource
from sentinel.hardware.simulator import SimulatedHackRFSource


def create_sdr_source(config: SentinelConfig) -> SDRSource:
    """Instantiate and open the configured SDR backend (with auto fallback)."""
    mode = config.source
    if mode == "simulator":
        src = SimulatedHackRFSource()
        src.open()
        return src

    if mode == "libhackrf":
        src = LibHackRFSource()
        src.open()
        return src

    if mode == "cli":
        src = HackRFCLISource()
        src.open()
        return src

    # mode == "auto": prefer native libhackrf -> hackrf_transfer CLI
    errors: list[str] = []
    for cls in (LibHackRFSource, HackRFCLISource):
        src = cls()
        try:
            src.open()
            return src
        except Exception as exc:
            errors.append(f"{cls.__name__}: {exc}")
    raise RuntimeError(
        "No HackRF One detected (" + "; ".join(errors) + "). "
        "Connect HackRF One or launch with --simulate."
    )


__all__ = [
    "HardwareInfo",
    "IQChunk",
    "SDRSource",
    "LibHackRFSource",
    "HackRFCLISource",
    "SimulatedHackRFSource",
    "create_sdr_source",
]
