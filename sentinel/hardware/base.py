"""Abstract base interface for HackRF and simulated IQ sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class IQChunk:
    """In-memory complex64 baseband IQ observation (normalized to [-1, 1])."""

    iq: np.ndarray
    center_freq_hz: int
    sample_rate_hz: int
    timestamp: float


@dataclass(slots=True)
class HardwareInfo:
    """Status metadata for the active SDR backend."""

    backend: str
    online: bool
    board_name: str = "Unknown"
    serial: str = ""
    error: str = ""


class SDRSource(ABC):
    """Unified interface for continuous IQ streaming backends."""

    @abstractmethod
    def open(self) -> None:
        """Open and initialize the SDR device."""

    @abstractmethod
    def close(self) -> None:
        """Cleanly stop streaming and release the SDR device."""

    @abstractmethod
    def configure(
        self,
        center_freq_hz: int,
        sample_rate_hz: int,
        lna_gain: int = 32,
        vga_gain: int = 32,
        amp_enable: bool = True,
    ) -> None:
        """Tune frequency, sample rate, and front-end gains."""

    @abstractmethod
    def capture(self, num_samples: int, timeout_s: float = 3.0) -> IQChunk:
        """Capture `num_samples` contiguous complex IQ samples into memory."""

    @abstractmethod
    def info(self) -> HardwareInfo:
        """Return current device connection and backend metadata."""
