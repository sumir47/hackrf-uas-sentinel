"""Multi-band HackRF scanning engine combining DJI DroneID PHY, FPV/OFDM PSD, and FHSS."""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

import numpy as np

from sentinel.config import SentinelConfig
from sentinel.dsp.dji_droneid import DJIDroneIDDetector, FS_DRONEID
from sentinel.dsp.fhss import FHSSDetector
from sentinel.dsp.fpv_ofdm import FPVOFDMClassifier, SpectralDetection
from sentinel.dsp.psd import PSDResult, compute_psd
from sentinel.engine.tracker import ContactTracker
from sentinel.hardware import HardwareInfo, SDRSource, create_sdr_source

SubscriberFn = Callable[[dict[str, object]], None]


def _sweep_centers(low_hz: float, high_hz: float, sr_hz: float, step_hz: float) -> list[int]:
    """Generate overlapping center frequencies covering [low_hz, high_hz]."""
    first = low_hz + sr_hz / 2.0
    last = high_hz - sr_hz / 2.0
    if last <= first:
        return [int(round(0.5 * (low_hz + high_hz)))]
    centers = list(np.arange(first, last + step_hz * 0.25, step_hz))
    if centers[-1] < last:
        centers.append(last)
    return [int(round(min(c, last))) for c in centers]


def _downsample_psd(psd: PSDResult, target_bins: int = 256) -> dict[str, object]:
    """Downsample a PSD frame using max-hold per bin (preserves narrow peaks)."""
    n = psd.power_db.size
    if n <= target_bins:
        freqs = psd.freqs_hz
        pwr = psd.power_db
    else:
        stride = n // target_bins
        usable = stride * target_bins
        freqs = psd.freqs_hz[:usable].reshape(target_bins, stride).mean(axis=1)
        pwr = psd.power_db[:usable].reshape(target_bins, stride).max(axis=1)
    return {
        "center_mhz": round(psd.center_freq_hz / 1e6, 3),
        "span_mhz": round(psd.sample_rate_hz / 1e6, 3),
        "start_mhz": round(float(freqs[0]) / 1e6, 3),
        "end_mhz": round(float(freqs[-1]) / 1e6, 3),
        "noise_floor_db": round(psd.noise_floor_db, 1),
        "bins_db": [round(float(v), 1) for v in pwr],
    }


class SentinelEngine:
    """Orchestrates continuous HackRF IQ acquisition, DSP detectors, and live publishing."""

    def __init__(self, config: SentinelConfig | None = None) -> None:
        self.config = config or SentinelConfig.load()
        self.tracker = ContactTracker(self.config.tracker)

        self._dji_detector = DJIDroneIDDetector(
            zc_peak_threshold=self.config.dji_droneid.zc_peak_threshold,
            cp_score_threshold=self.config.dji_droneid.cp_score_threshold,
            turbo_iterations=self.config.dji_droneid.turbo_iterations,
        )
        self._fpv_classifier = FPVOFDMClassifier(
            snr_threshold_db=self.config.fpv_ofdm.snr_threshold_db,
            fpv_min_bw_mhz=self.config.fpv_ofdm.fpv_min_bw_mhz,
            fpv_max_bw_mhz=self.config.fpv_ofdm.fpv_max_bw_mhz,
            ofdm_min_bw_mhz=self.config.fpv_ofdm.ofdm_min_bw_mhz,
            ofdm_max_bw_mhz=self.config.fpv_ofdm.ofdm_max_bw_mhz,
            ofdm_flatness_max_db=self.config.fpv_ofdm.ofdm_flatness_max_db,
        )
        self._fhss_detector = FHSSDetector(
            snr_threshold_db=self.config.fhss.snr_threshold_db,
            hop_min_delta_hz=self.config.fhss.hop_min_delta_hz,
            hop_min_changes=self.config.fhss.hop_min_changes,
            history_seconds=self.config.fhss.history_seconds,
        )

        self._source: Optional[SDRSource] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._subscribers: set[SubscriberFn] = set()
        self._last_spectrum: dict[str, object] = {}
        self._band_spectra: dict[str, dict[str, object]] = {}
        self._sweep_count = 0
        self._last_cycle_ms = 0.0
        self._current_activity = "STANDBY"
        self._hw_info = HardwareInfo(backend=self.config.source, online=False)

    @property
    def is_running(self) -> bool:
        return self._running

    def subscribe(self, fn: SubscriberFn) -> None:
        with self._lock:
            self._subscribers.add(fn)

    def unsubscribe(self, fn: SubscriberFn) -> None:
        with self._lock:
            self._subscribers.discard(fn)

    def _broadcast(self, payload: dict[str, object]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for fn in subs:
            try:
                fn(payload)
            except Exception:
                pass

    def start(self) -> HardwareInfo:
        """Open SDR backend and begin scanning loop in a background thread."""
        if self._running:
            return self._hw_info
        self._source = create_sdr_source(self.config)
        self._hw_info = self._source.info()
        self._running = True
        self._current_activity = "SCANNING"
        self.tracker.add_event(
            "info",
            f"Scanner started ({self._hw_info.board_name} via {self._hw_info.backend}, mode={self.config.scan_mode})",
        )
        self._thread = threading.Thread(
            target=self._run_loop, name="sentinel-scanner", daemon=True
        )
        self._thread.start()
        return self._hw_info

    def stop(self) -> None:
        """Stop scanning thread and cleanly release the HackRF USB handle."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        if self._source is not None:
            try:
                self._source.close()
            except Exception:
                pass
            self._source = None
        self._current_activity = "STANDBY"
        self.tracker.add_event("info", "Scanner stopped")
        self._broadcast(self.get_state_payload())

    def update_config(self, updates: dict[str, object]) -> SentinelConfig:
        """Live-update RF gain, scan mode, or source settings cleanly."""
        was_running = self._running
        source_changed = "source" in updates and updates["source"] != self.config.source

        merged = self.config.model_dump()
        for key, val in updates.items():
            if isinstance(val, dict) and isinstance(merged.get(key), dict):
                merged[key].update(val)
            else:
                merged[key] = val

        new_cfg = SentinelConfig.model_validate(merged)
        self.config = new_cfg
        self._apply_detector_settings()
        self.config.save()

        if source_changed and was_running:
            self.stop()
            self.tracker.reset()
            self.start()
        else:
            self.tracker.add_event(
                "info",
                f"Settings updated (mode={self.config.scan_mode}, amp={self.config.rf.amp_enable}, "
                f"LNA={self.config.rf.lna_gain}dB, VGA={self.config.rf.vga_gain}dB)",
            )
            self._broadcast(self.get_state_payload())
        return self.config

    def _apply_detector_settings(self) -> None:
        self._dji_detector.zc_peak_threshold = self.config.dji_droneid.zc_peak_threshold
        self._dji_detector.cp_score_threshold = self.config.dji_droneid.cp_score_threshold
        self._dji_detector.turbo_iterations = self.config.dji_droneid.turbo_iterations
        self._fpv_classifier.snr_threshold_db = self.config.fpv_ofdm.snr_threshold_db
        self._fhss_detector.snr_threshold_db = self.config.fhss.snr_threshold_db
        self.tracker.settings = self.config.tracker

    def _capture_window(self, freq_hz: int, sr_hz: int, dwell_ms: int):
        assert self._source is not None
        rf = self.config.rf
        self._source.configure(
            center_freq_hz=freq_hz,
            sample_rate_hz=sr_hz,
            lna_gain=rf.lna_gain,
            vga_gain=rf.vga_gain,
            amp_enable=rf.amp_enable,
        )
        num_samples = max(32_768, int(sr_hz * (dwell_ms / 1000.0)))
        return self._source.capture(num_samples=num_samples, timeout_s=4.0)

    def _publish_spectrum(self, band_key: str, psd: PSDResult) -> None:
        frame = _downsample_psd(psd, target_bins=256)
        frame["band"] = band_key
        frame["timestamp"] = round(time.time(), 3)
        with self._lock:
            self._last_spectrum = frame
            self._band_spectra[band_key] = frame
        self._broadcast({"type": "spectrum", "spectrum": frame})

    def _run_dji_droneid_pass(self) -> None:
        cfg = self.config.dji_droneid
        if not cfg.enabled:
            return
        freqs = list(cfg.freqs_24ghz) + list(cfg.freqs_58ghz)
        # Bender (2022): DJI emits 12-20 consecutive bursts on the active channel
        # before hopping. Visit recently active DroneID channels first.
        active = getattr(self, "_active_dji_freqs", [])
        if active:
            freqs = [f for f in active if f in freqs] + [f for f in freqs if f not in active]
        hit_freqs: list[int] = []
        for freq in freqs:
            if not self._running:
                return
            self._current_activity = f"DJI DroneID {freq / 1e6:.1f} MHz"
            chunk = self._capture_window(
                freq_hz=int(freq),
                sr_hz=int(FS_DRONEID),
                dwell_ms=self.config.rf.droneid_dwell_ms,
            )
            frames = self._dji_detector.detect_and_decode(
                chunk.iq, chunk.center_freq_hz, chunk.sample_rate_hz, chunk.timestamp
            )
            if frames:
                hit_freqs.append(int(freq))
            for fr in frames:
                self.tracker.ingest_droneid(fr)

            psd = compute_psd(
                chunk.iq, chunk.center_freq_hz, chunk.sample_rate_hz, fft_size=1024
            )
            band_key = "DJI_2.4G" if freq < 3_000_000_000 else "DJI_5.8G"
            self._publish_spectrum(band_key, psd)
        if hit_freqs:
            self._active_dji_freqs = hit_freqs

    def _run_wideband_fpv_ofdm_pass(self, bands: tuple[str, ...]) -> None:
        cfg = self.config.fpv_ofdm
        if not cfg.enabled:
            return
        sr = float(cfg.sample_rate_hz)
        step = float(cfg.window_step_hz)

        band_ranges = {
            "2.4GHz": (2_400_000_000.0, 2_483_500_000.0),
            "5.8GHz": (5_725_000_000.0, 5_850_000_000.0),
        }

        for band in bands:
            if band == "2.4GHz" and not cfg.scan_24ghz:
                continue
            if band == "5.8GHz" and not cfg.scan_58ghz:
                continue
            lo, hi = band_ranges[band]
            if band == "2.4GHz" and sr >= 19_000_000.0:
                # Align 2.4 GHz windows with Wi-Fi ch 1/6/11 (2412/2437/2462 MHz)
                # so 20 MHz Wi-Fi APs are seen whole and cleanly suppressed rather
                # than sliced across window edges into false 10 MHz DJI OFDM hits.
                centers = [
                    2_412_000_000,
                    2_425_000_000,
                    2_437_000_000,
                    2_450_000_000,
                    2_462_000_000,
                    2_473_500_000,
                ]
            else:
                centers = _sweep_centers(lo, hi, sr, step)
            raw_dets: list[SpectralDetection] = []
            stitched_freqs: list[np.ndarray] = []
            stitched_pwr: list[np.ndarray] = []
            floors: list[float] = []

            for c in centers:
                if not self._running:
                    return
                self._current_activity = f"Sweep {band} ({c / 1e6:.0f} MHz)"
                chunk = self._capture_window(
                    freq_hz=c,
                    sr_hz=int(sr),
                    dwell_ms=self.config.rf.sweep_dwell_ms,
                )
                psd = compute_psd(
                    chunk.iq, chunk.center_freq_hz, chunk.sample_rate_hz, fft_size=cfg.fft_size
                )
                floors.append(psd.noise_floor_db)
                raw_dets.extend(self._fpv_classifier.classify_psd(psd))

                half_keep = step * 0.5
                mask = np.abs(psd.freqs_hz - c) <= half_keep
                stitched_freqs.append(psd.freqs_hz[mask])
                stitched_pwr.append(psd.power_db[mask])

                if band == "2.4GHz" and self.config.fhss.enabled:
                    fhss_det = self._fhss_detector.process_iq(
                        "2.4GHz",
                        chunk.iq,
                        chunk.center_freq_hz,
                        chunk.sample_rate_hz,
                        chunk.timestamp,
                        fft_size=cfg.fft_size,
                    )
                    if fhss_det is not None:
                        self.tracker.ingest_fhss(fhss_det, chunk.timestamp)

            now = time.time()
            for det in FPVOFDMClassifier.deduplicate(raw_dets):
                self.tracker.ingest_spectral(det, now)

            if stitched_freqs:
                all_f = np.concatenate(stitched_freqs)
                all_p = np.concatenate(stitched_pwr)
                order = np.argsort(all_f)
                pano = PSDResult(
                    freqs_hz=all_f[order],
                    power_db=all_p[order],
                    baseline_db=all_p[order],
                    noise_floor_db=float(np.median(floors)),
                    center_freq_hz=0.5 * (lo + hi),
                    sample_rate_hz=hi - lo,
                    bin_width_hz=float((hi - lo) / max(1, all_f.size)),
                )
                self._publish_spectrum(band, pano)

    def _run_fhss_subghz_pass(self) -> None:
        cfg = self.config.fhss
        if not cfg.enabled:
            return
        for band_name, (lo, hi) in cfg.bands.items():
            if not self._running:
                return
            span = hi - lo
            sr = int(min(cfg.sample_rate_hz, max(2_000_000, span * 1.25)))
            centers = _sweep_centers(float(lo), float(hi), float(sr), float(sr) * 0.8)
            for c in centers:
                if not self._running:
                    return
                self._current_activity = f"RC FHSS {band_name} ({c / 1e6:.1f} MHz)"
                chunk = self._capture_window(
                    freq_hz=c,
                    sr_hz=sr,
                    dwell_ms=self.config.rf.sweep_dwell_ms,
                )
                psd = compute_psd(
                    chunk.iq, chunk.center_freq_hz, chunk.sample_rate_hz, fft_size=cfg.fft_size
                )
                det = self._fhss_detector.process_iq(
                    band_name,
                    chunk.iq,
                    chunk.center_freq_hz,
                    chunk.sample_rate_hz,
                    chunk.timestamp,
                    fft_size=cfg.fft_size,
                )
                if det is not None:
                    self.tracker.ingest_fhss(det, chunk.timestamp)
                self._publish_spectrum(band_name, psd)

    def run_single_cycle(self) -> dict[str, object]:
        """Execute one full scan cycle according to `config.scan_mode` (also useful for tests)."""
        t0 = time.perf_counter()
        mode = self.config.scan_mode

        if mode == "dji_priority":
            self._run_dji_droneid_pass()
            self._run_wideband_fpv_ofdm_pass(("2.4GHz", "5.8GHz"))
        elif mode == "fpv_58":
            self._run_wideband_fpv_ofdm_pass(("5.8GHz",))
        elif mode == "rc_fhss":
            self._run_fhss_subghz_pass()
            self._run_wideband_fpv_ofdm_pass(("2.4GHz",))
        else:  # "unified"
            self._run_dji_droneid_pass()
            self._run_wideband_fpv_ofdm_pass(("5.8GHz", "2.4GHz"))
            self._run_fhss_subghz_pass()

        self.tracker.tick()
        self._sweep_count += 1
        self._last_cycle_ms = (time.perf_counter() - t0) * 1000.0
        if self._source is not None:
            self._hw_info = self._source.info()

        payload = self.get_state_payload()
        self._broadcast(payload)
        return payload

    def _run_loop(self) -> None:
        while self._running:
            try:
                self.run_single_cycle()
            except Exception as exc:
                self.tracker.add_event("error", f"Hardware/scan error: {exc}")
                if self._source is not None:
                    self._hw_info = self._source.info()
                self._broadcast(self.get_state_payload())
                time.sleep(0.75)

    def get_state_payload(self) -> dict[str, object]:
        """Return full JSON-serializable state payload for WebSocket & REST clients."""
        snap = self.tracker.snapshot()
        with self._lock:
            last_spec = dict(self._last_spectrum)
            band_specs = dict(self._band_spectra)
        return {
            "type": "state",
            "running": self._running,
            "activity": self._current_activity,
            "sweep_count": self._sweep_count,
            "cycle_ms": round(self._last_cycle_ms, 1),
            "hardware": {
                "backend": self._hw_info.backend,
                "online": self._hw_info.online,
                "board_name": self._hw_info.board_name,
                "serial": self._hw_info.serial,
                "error": self._hw_info.error,
            },
            "config": self.config.model_dump(),
            "spectrum": last_spec,
            "band_spectra": band_specs,
            **snap,
        }
