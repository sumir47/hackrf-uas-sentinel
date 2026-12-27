"""Multi-contact UAS track table with confidence hysteresis and event logging."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from sentinel.config import TrackerSettings
from sentinel.dsp.dji_droneid import DroneIDFrame
from sentinel.dsp.fhss import FHSSDetection
from sentinel.dsp.fpv_ofdm import SpectralDetection

STATE_CLEAR = "CLEAR"
STATE_OBSERVED = "OBSERVED"
STATE_SUSPECTED = "SUSPECTED"
STATE_CONFIRMED = "CONFIRMED"

_STATE_PRIORITY = {
    STATE_CLEAR: 0,
    STATE_OBSERVED: 1,
    STATE_SUSPECTED: 2,
    STATE_CONFIRMED: 3,
}


@dataclass(slots=True)
class AlertEvent:
    """Timestamped state-transition or decode event for the operator log."""

    timestamp: float
    level: str  # "info", "observed", "suspected", "confirmed", "warning", "error"
    track_id: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": round(self.timestamp, 3),
            "level": self.level,
            "track_id": self.track_id,
            "message": self.message,
        }


@dataclass
class ContactTrack:
    """Tracked RF UAS contact with confidence, state machine, and optional GPS trail."""

    track_id: str
    category: str  # DJI_DRONEID_O2, DJI_DRONEID_O4, DJI_OFDM, ANALOG_FPV, RC_FHSS
    label: str
    band: str
    center_freq_hz: float
    bandwidth_hz: float
    snr_db: float
    confidence: float
    state: str
    hits: int
    first_seen: float
    last_seen: float
    last_decay_time: float
    telemetry: Optional[dict[str, object]] = None
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=120))
    details: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "track_id": self.track_id,
            "category": self.category,
            "label": self.label,
            "band": self.band,
            "center_freq_mhz": round(self.center_freq_hz / 1e6, 3),
            "bandwidth_mhz": round(self.bandwidth_hz / 1e6, 2),
            "snr_db": round(self.snr_db, 1),
            "confidence": round(self.confidence, 3),
            "state": self.state,
            "hits": self.hits,
            "first_seen": round(self.first_seen, 2),
            "last_seen": round(self.last_seen, 2),
            "age_s": round(max(0.0, time.time() - self.last_seen), 1),
            "telemetry": self.telemetry,
            "trail": [[round(lat, 6), round(lon, 6)] for lat, lon in self.trail],
            "details": self.details,
        }


class ContactTracker:
    """Thread-safe multi-contact fusion, hysteresis state machine, and clutter suppressor."""

    def __init__(self, settings: TrackerSettings | None = None) -> None:
        self.settings = settings or TrackerSettings()
        self._lock = threading.Lock()
        self._tracks: dict[str, ContactTrack] = {}
        self._events: deque[AlertEvent] = deque(maxlen=250)
        self._wifi_suppressed_count = 0
        self._total_droneid_frames = 0

    def reset(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._wifi_suppressed_count = 0
            self._total_droneid_frames = 0

    def add_event(self, level: str, message: str, track_id: str = "system") -> None:
        with self._lock:
            self._events.append(
                AlertEvent(
                    timestamp=time.time(),
                    level=level,
                    track_id=track_id,
                    message=message,
                )
            )

    def _apply_hysteresis(self, track: ContactTrack) -> None:
        s = self.settings
        old = track.state
        c = track.confidence

        if old == STATE_CLEAR:
            if c >= s.enter_confirmed:
                track.state = STATE_CONFIRMED
            elif c >= s.enter_suspected:
                track.state = STATE_SUSPECTED
            elif c >= s.enter_observed:
                track.state = STATE_OBSERVED
        elif old == STATE_OBSERVED:
            if c >= s.enter_confirmed:
                track.state = STATE_CONFIRMED
            elif c >= s.enter_suspected:
                track.state = STATE_SUSPECTED
            elif c < s.exit_observed:
                track.state = STATE_CLEAR
        elif old == STATE_SUSPECTED:
            if c >= s.enter_confirmed:
                track.state = STATE_CONFIRMED
            elif c < s.exit_observed:
                track.state = STATE_CLEAR
            elif c < s.exit_suspected:
                track.state = STATE_OBSERVED
        elif old == STATE_CONFIRMED:
            if c < s.exit_observed:
                track.state = STATE_CLEAR
            elif c < s.exit_suspected:
                track.state = STATE_OBSERVED
            elif c < s.exit_confirmed:
                track.state = STATE_SUSPECTED

        if track.state != old and track.state != STATE_CLEAR:
            lvl = track.state.lower()
            freq_mhz = track.center_freq_hz / 1e6
            self._events.append(
                AlertEvent(
                    timestamp=time.time(),
                    level=lvl,
                    track_id=track.track_id,
                    message=f"{track.state}: {track.label} @ {freq_mhz:.2f} MHz (SNR {track.snr_db:.1f} dB)",
                )
            )

    def ingest_droneid(self, frame: DroneIDFrame) -> ContactTrack:
        """Ingest a verified DJI OcuSync DroneID burst."""
        with self._lock:
            self._total_droneid_frames += 1
            now = frame.timestamp
            band = "2.4GHz" if frame.center_freq_hz < 3_000_000_000 else "5.8GHz"

            if frame.classification == "o2_plaintext" and frame.telemetry is not None:
                tel = frame.telemetry
                tid = f"dji-o2:{tel.serial}"
                category = "DJI_DRONEID_O2"
                label = f"{tel.model_name} [{tel.serial}]"
                boost = 0.92
                tel_dict = tel.to_dict()
            elif frame.classification == "o3_o4_encrypted":
                sh = str(frame.header_info.get("session_hash") or f"{frame.center_freq_hz // 1_000_000}M")
                tid = f"dji-o4:{sh}"
                category = "DJI_DRONEID_O4"
                msg_t = frame.header_info.get("message_type", "")
                label = f"DJI O3/O4 Encrypted ({msg_t} #{sh[:8]})"
                boost = 0.86
                tel_dict = None
            else:
                tid = f"dji-phy:{band}:{int(round(frame.center_freq_hz / 5e6))}"
                category = "DJI_DRONEID_PHY"
                label = f"DJI DroneID PHY ({band})"
                boost = 0.42
                tel_dict = None

            details = {
                "zc_score": round(frame.zc_score, 3),
                "cp_score": round(frame.cp_score, 3),
                "cfo_hz": round(frame.cfo_hz, 1),
                "crc24a_ok": frame.crc24a_ok,
                "dji_crc16_ok": frame.dji_crc16_ok,
                "fingerprint": frame.fingerprint,
                **frame.header_info,
            }

            track = self._tracks.get(tid)
            if track is None:
                track = ContactTrack(
                    track_id=tid,
                    category=category,
                    label=label,
                    band=band,
                    center_freq_hz=float(frame.center_freq_hz),
                    bandwidth_hz=9_000_000.0,
                    snr_db=frame.snr_db,
                    confidence=min(1.0, boost),
                    state=STATE_CLEAR,
                    hits=1,
                    first_seen=now,
                    last_seen=now,
                    last_decay_time=now,
                    telemetry=tel_dict,
                    details=details,
                )
                self._tracks[tid] = track
            else:
                track.center_freq_hz = float(frame.center_freq_hz)
                track.snr_db = frame.snr_db
                track.confidence = min(1.0, max(track.confidence, boost) + 0.05)
                track.hits += 1
                track.last_seen = now
                track.last_decay_time = now
                track.details = details
                if tel_dict is not None:
                    track.telemetry = tel_dict

            if tel_dict is not None:
                lat = float(tel_dict["latitude"])
                lon = float(tel_dict["longitude"])
                if abs(lat) > 0.001 or abs(lon) > 0.001:
                    if not track.trail or (
                        abs(track.trail[-1][0] - lat) > 1e-6
                        or abs(track.trail[-1][1] - lon) > 1e-6
                    ):
                        track.trail.append((lat, lon))

            self._apply_hysteresis(track)
            return track

    def ingest_spectral(
        self, det: SpectralDetection, timestamp: float
    ) -> Optional[ContactTrack]:
        """Ingest a wideband Analog FPV or DJI OFDM spectral detection."""
        with self._lock:
            if det.category == "WIFI_CLUTTER" and self.settings.suppress_static_wifi:
                self._wifi_suppressed_count += 1
                return None

            # Bucket frequency to nearest 5 MHz so minor centroid jitter stays on one track
            freq_bucket = int(round(det.center_freq_hz / 5_000_000.0) * 5)
            tid = f"{det.category.lower()}:{det.band}:{freq_bucket}M"
            delta_conf = 0.28 + 0.22 * det.score
            details = {
                "channel_label": det.channel_label,
                "flatness_std_db": round(det.flatness_std_db, 2),
                "peak_to_mean_db": round(det.peak_to_mean_db, 2),
                "peak_power_db": round(det.peak_power_db, 1),
                "noise_floor_db": round(det.noise_floor_db, 1),
            }

            track = self._tracks.get(tid)
            if track is None:
                track = ContactTrack(
                    track_id=tid,
                    category=det.category,
                    label=det.channel_label,
                    band=det.band,
                    center_freq_hz=det.center_freq_hz,
                    bandwidth_hz=det.bandwidth_hz,
                    snr_db=det.snr_db,
                    confidence=min(0.95, delta_conf),
                    state=STATE_CLEAR,
                    hits=1,
                    first_seen=timestamp,
                    last_seen=timestamp,
                    last_decay_time=timestamp,
                    details=details,
                )
                self._tracks[tid] = track
            else:
                track.center_freq_hz = 0.7 * track.center_freq_hz + 0.3 * det.center_freq_hz
                track.bandwidth_hz = 0.7 * track.bandwidth_hz + 0.3 * det.bandwidth_hz
                track.snr_db = det.snr_db
                track.label = det.channel_label
                track.confidence = min(0.98, track.confidence + delta_conf * 0.65)
                track.hits += 1
                track.last_seen = timestamp
                track.last_decay_time = timestamp
                track.details = details

            self._apply_hysteresis(track)
            return track

    def ingest_fhss(self, det: FHSSDetection, timestamp: float) -> ContactTrack:
        """Ingest a multi-channel RC/Telemetry FHSS hopping detection."""
        with self._lock:
            tid = f"fhss:{det.band}"
            delta_conf = 0.30 + 0.25 * det.score
            details = {
                "protocol_hint": det.protocol_hint,
                "distinct_channels": det.distinct_channels,
                "hop_count": det.hop_count,
                "hop_span_mhz": round(det.hop_span_hz / 1e6, 2),
                "noise_floor_db": round(det.noise_floor_db, 1),
            }
            track = self._tracks.get(tid)
            if track is None:
                track = ContactTrack(
                    track_id=tid,
                    category="RC_FHSS",
                    label=det.protocol_hint,
                    band=det.band,
                    center_freq_hz=det.center_freq_hz,
                    bandwidth_hz=det.bandwidth_hz,
                    snr_db=det.snr_db,
                    confidence=min(0.95, delta_conf),
                    state=STATE_CLEAR,
                    hits=1,
                    first_seen=timestamp,
                    last_seen=timestamp,
                    last_decay_time=timestamp,
                    details=details,
                )
                self._tracks[tid] = track
            else:
                track.center_freq_hz = det.center_freq_hz
                track.snr_db = det.snr_db
                track.confidence = min(0.98, track.confidence + delta_conf * 0.6)
                track.hits += 1
                track.last_seen = timestamp
                track.last_decay_time = timestamp
                track.details = details

            self._apply_hysteresis(track)
            return track

    def tick(self, now: float | None = None) -> None:
        """Apply time-based confidence decay and expire stale contacts."""
        t = now if now is not None else time.time()
        with self._lock:
            expired: list[str] = []
            for tid, track in self._tracks.items():
                age = t - track.last_seen
                if age > self.settings.contact_ttl_seconds:
                    expired.append(tid)
                    continue
                if age > 2.5:
                    dt = max(0.0, t - track.last_decay_time)
                    track.confidence = max(
                        0.0, track.confidence - self.settings.decay_per_second * dt
                    )
                    track.last_decay_time = t
                    self._apply_hysteresis(track)
            for tid in expired:
                old = self._tracks.pop(tid)
                if old.state in (STATE_CONFIRMED, STATE_SUSPECTED):
                    self._events.append(
                        AlertEvent(
                            timestamp=t,
                            level="info",
                            track_id=tid,
                            message=f"CLEARED: {old.label} timed out",
                        )
                    )

    def snapshot(self) -> dict[str, object]:
        """Return a thread-safe serialized snapshot of threat state, contacts, and events."""
        with self._lock:
            tracks_sorted = sorted(
                self._tracks.values(),
                key=lambda tr: (_STATE_PRIORITY.get(tr.state, 0), tr.confidence, tr.snr_db),
                reverse=True,
            )
            system_state = STATE_CLEAR
            if tracks_sorted:
                system_state = tracks_sorted[0].state

            return {
                "system_state": system_state,
                "contacts": [tr.to_dict() for tr in tracks_sorted],
                "events": [ev.to_dict() for ev in list(self._events)[-60:]][::-1],
                "stats": {
                    "active_contacts": len(tracks_sorted),
                    "confirmed_contacts": sum(
                        1 for tr in tracks_sorted if tr.state == STATE_CONFIRMED
                    ),
                    "wifi_clutter_suppressed": self._wifi_suppressed_count,
                    "droneid_frames_decoded": self._total_droneid_frames,
                },
            }
