"""Signal processing and RF classification modules for HackRF UAS Sentinel."""

from sentinel.dsp.dji_droneid import (
    DJIDroneIDDetector,
    DroneIDFrame,
    DroneIDTelemetry,
    synthesize_o2_droneid_burst,
    synthesize_o4_encrypted_burst,
)
from sentinel.dsp.fhss import FHSSDetection, FHSSDetector
from sentinel.dsp.fpv_ofdm import FPVOFDMClassifier, SpectralDetection, nearest_fpv_channel
from sentinel.dsp.lte_turbo import (
    crc24a,
    lte_rate_dematch,
    lte_rate_match,
    lte_turbo_decode,
    lte_turbo_encode,
)
from sentinel.dsp.psd import PSDResult, SpectralRegion, compute_psd, extract_regions

__all__ = [
    "PSDResult",
    "SpectralRegion",
    "compute_psd",
    "extract_regions",
    "crc24a",
    "lte_turbo_encode",
    "lte_turbo_decode",
    "lte_rate_match",
    "lte_rate_dematch",
    "DJIDroneIDDetector",
    "DroneIDFrame",
    "DroneIDTelemetry",
    "synthesize_o2_droneid_burst",
    "synthesize_o4_encrypted_burst",
    "FPVOFDMClassifier",
    "SpectralDetection",
    "nearest_fpv_channel",
    "FHSSDetector",
    "FHSSDetection",
]
