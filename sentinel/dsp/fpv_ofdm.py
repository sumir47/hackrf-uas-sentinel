"""Wideband 2.4 GHz / 5.8 GHz classifier for Analog FPV video vs DJI OFDM downlinks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from sentinel.dsp.psd import PSDResult, SpectralRegion, extract_regions

# Standard 5.8 GHz Analog FPV channel table (MHz)
FPV_58_CHANNELS_MHZ: dict[str, float] = {
    # Raceband (R1-R8)
    "R1": 5658.0, "R2": 5695.0, "R3": 5732.0, "R4": 5769.0,
    "R5": 5806.0, "R6": 5843.0, "R7": 5880.0, "R8": 5917.0,
    # FatShark / ImmersionRC (F1-F8)
    "F1": 5740.0, "F2": 5760.0, "F3": 5780.0, "F4": 5800.0,
    "F5": 5820.0, "F6": 5840.0, "F7": 5860.0, "F8": 5880.0,
    # Boscam E (E1-E8)
    "E1": 5705.0, "E2": 5685.0, "E3": 5665.0, "E4": 5645.0,
    "E5": 5885.0, "E6": 5905.0, "E7": 5925.0, "E8": 5945.0,
    # Boscam A (A1-A8)
    "A1": 5865.0, "A2": 5845.0, "A3": 5825.0, "A4": 5805.0,
    "A5": 5785.0, "A6": 5765.0, "A7": 5745.0, "A8": 5725.0,
}

# Standard 20 MHz 2.4 GHz Wi-Fi center frequencies (MHz) for clutter hints
WIFI_24_CENTERS_MHZ = (2412.0, 2417.0, 2422.0, 2427.0, 2432.0, 2437.0, 2442.0, 2447.0, 2452.0, 2457.0, 2462.0)


def nearest_fpv_channel(freq_hz: float, max_error_mhz: float = 4.5) -> Optional[str]:
    """Map a 5.8 GHz frequency to the nearest standard Analog FPV channel label."""
    freq_mhz = freq_hz / 1e6
    best_name = None
    best_err = max_error_mhz
    for name, ch_mhz in FPV_58_CHANNELS_MHZ.items():
        err = abs(freq_mhz - ch_mhz)
        if err <= best_err:
            best_err = err
            best_name = f"{name} ({ch_mhz:.0f} MHz)"
    return best_name


@dataclass(slots=True)
class SpectralDetection:
    """Classified wideband RF emission (Analog FPV, DJI OFDM, or Wi-Fi/ISM)."""

    category: str  # "ANALOG_FPV", "DJI_OFDM", "WIFI_CLUTTER"
    band: str  # "2.4GHz" or "5.8GHz"
    center_freq_hz: float
    bandwidth_hz: float
    snr_db: float
    peak_power_db: float
    noise_floor_db: float
    flatness_std_db: float
    peak_to_mean_db: float
    channel_label: str
    score: float  # 0.0 - 1.0 classification confidence


def _is_wifi_20mhz_candidate(region: SpectralRegion, band: str) -> bool:
    """Heuristic check for standard 20 MHz Wi-Fi AP channels in 2.4 GHz."""
    if band != "2.4GHz":
        return False
    bw_mhz = region.bandwidth_hz / 1e6
    if not (15.5 <= bw_mhz <= 22.5):
        return False
    freq_mhz = region.center_freq_hz / 1e6
    return any(abs(freq_mhz - ch) <= 2.2 for ch in (2412.0, 2437.0, 2462.0))


class FPVOFDMClassifier:
    """Classifies PSD regions into 5.8 GHz Analog FPV video vs 2.4/5.8 GHz DJI OFDM."""

    def __init__(
        self,
        snr_threshold_db: float = 9.5,
        fpv_min_bw_mhz: float = 3.0,
        fpv_max_bw_mhz: float = 12.5,
        ofdm_min_bw_mhz: float = 8.5,
        ofdm_max_bw_mhz: float = 42.0,
        ofdm_flatness_max_db: float = 4.5,
    ) -> None:
        self.snr_threshold_db = snr_threshold_db
        self.fpv_min_bw_mhz = fpv_min_bw_mhz
        self.fpv_max_bw_mhz = fpv_max_bw_mhz
        self.ofdm_min_bw_mhz = ofdm_min_bw_mhz
        self.ofdm_max_bw_mhz = ofdm_max_bw_mhz
        self.ofdm_flatness_max_db = ofdm_flatness_max_db

    def classify_psd(self, psd: PSDResult) -> list[SpectralDetection]:
        """Extract and classify all FPV/OFDM detections in a single PSD window."""
        regions = extract_regions(
            psd,
            snr_threshold_db=self.snr_threshold_db,
            min_bandwidth_hz=2_500_000.0,
            max_gap_hz=450_000.0,
            edge_guard_hz=1_000_000.0,
        )
        detections: list[SpectralDetection] = []
        for reg in regions:
            det = self._classify_region(reg)
            if det is not None:
                detections.append(det)
        return detections

    def _classify_region(self, reg: SpectralRegion) -> Optional[SpectralDetection]:
        freq_mhz = reg.center_freq_hz / 1e6
        bw_mhz = reg.bandwidth_hz / 1e6

        if 2400.0 <= freq_mhz <= 2483.5:
            band = "2.4GHz"
        elif 5640.0 <= freq_mhz <= 5950.0:
            band = "5.8GHz"
        else:
            return None

        # Flat-top OFDM plateau check:
        # DJI OcuSync video uses 10 / 20 / 40 MHz rectangular OFDM (low interior std,
        # low peak-to-mean ratio). Analog FPV FM video has a pronounced central peak
        # / bell-shaped dome (higher peak-to-mean & interior std).
        is_flat_plateau = (
            reg.flatness_std_db <= self.ofdm_flatness_max_db
            and reg.peak_to_mean_db <= 6.8
        )

        # 1. Wide flat OFDM plateau (10/20/40 MHz) -> DJI OFDM (or Wi-Fi clutter hint)
        if self.ofdm_min_bw_mhz <= bw_mhz <= self.ofdm_max_bw_mhz and is_flat_plateau:
            if _is_wifi_20mhz_candidate(reg, band):
                return SpectralDetection(
                    category="WIFI_CLUTTER",
                    band=band,
                    center_freq_hz=reg.center_freq_hz,
                    bandwidth_hz=reg.bandwidth_hz,
                    snr_db=reg.snr_db,
                    peak_power_db=reg.peak_power_db,
                    noise_floor_db=reg.noise_floor_db,
                    flatness_std_db=reg.flatness_std_db,
                    peak_to_mean_db=reg.peak_to_mean_db,
                    channel_label=f"Wi-Fi ~{freq_mhz:.0f} MHz ({bw_mhz:.1f} MHz)",
                    score=0.35,
                )
            # 10 MHz or off-channel 20 MHz plateau on 2.4 / 5.8 GHz is classic DJI OFDM
            snr_factor = min(1.0, max(0.0, (reg.snr_db - self.snr_threshold_db) / 15.0))
            flat_factor = max(0.0, 1.0 - reg.flatness_std_db / (self.ofdm_flatness_max_db + 2.0))
            score = min(0.95, 0.50 + 0.25 * snr_factor + 0.20 * flat_factor)
            bw_tag = "10MHz" if bw_mhz < 14.5 else ("20MHz" if bw_mhz < 28.0 else "40MHz")
            return SpectralDetection(
                category="DJI_OFDM",
                band=band,
                center_freq_hz=reg.center_freq_hz,
                bandwidth_hz=reg.bandwidth_hz,
                snr_db=reg.snr_db,
                peak_power_db=reg.peak_power_db,
                noise_floor_db=reg.noise_floor_db,
                flatness_std_db=reg.flatness_std_db,
                peak_to_mean_db=reg.peak_to_mean_db,
                channel_label=f"DJI OFDM {bw_tag} ({freq_mhz:.1f} MHz)",
                score=score,
            )

        # 2. 5.8 GHz Analog FPV video carrier (domed FM, 3.0 - 12.5 MHz)
        if band == "5.8GHz" and self.fpv_min_bw_mhz <= bw_mhz <= self.fpv_max_bw_mhz:
            ch = nearest_fpv_channel(reg.center_freq_hz)
            snr_factor = min(1.0, max(0.0, (reg.snr_db - self.snr_threshold_db) / 15.0))
            ch_bonus = 0.15 if ch else 0.0
            dome_bonus = 0.10 if reg.peak_to_mean_db >= 4.0 else 0.0
            score = min(0.95, 0.55 + 0.20 * snr_factor + ch_bonus + dome_bonus)
            return SpectralDetection(
                category="ANALOG_FPV",
                band=band,
                center_freq_hz=reg.center_freq_hz,
                bandwidth_hz=reg.bandwidth_hz,
                snr_db=reg.snr_db,
                peak_power_db=reg.peak_power_db,
                noise_floor_db=reg.noise_floor_db,
                flatness_std_db=reg.flatness_std_db,
                peak_to_mean_db=reg.peak_to_mean_db,
                channel_label=ch or f"FPV {freq_mhz:.1f} MHz",
                score=score,
            )

        return None

    @staticmethod
    def deduplicate(
        detections: list[SpectralDetection], merge_tolerance_hz: float = 3_500_000.0
    ) -> list[SpectralDetection]:
        """Deduplicate detections seen twice in overlapping 20 MHz sweep windows."""
        if len(detections) <= 1:
            return detections
        sorted_dets = sorted(detections, key=lambda d: d.center_freq_hz)
        merged: list[SpectralDetection] = [sorted_dets[0]]
        for det in sorted_dets[1:]:
            prev = merged[-1]
            if (
                det.category == prev.category
                and abs(det.center_freq_hz - prev.center_freq_hz) <= merge_tolerance_hz
            ):
                # Keep the higher-SNR / higher-score observation
                if det.snr_db > prev.snr_db:
                    merged[-1] = det
            else:
                merged.append(det)
        return merged
