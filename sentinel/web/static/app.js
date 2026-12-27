/* HackRF UAS Sentinel — Live WebSocket Dashboard + Canvas Spectrum/Waterfall/Radar */

(() => {
  const el = (id) => document.getElementById(id);

  const wsDot = el("wsDot");
  const hwSubtitle = el("hwSubtitle");
  const modeSelect = el("modeSelect");
  const sourceSelect = el("sourceSelect");
  const btnStart = el("btnStart");
  const btnStop = el("btnStop");
  const btnReset = el("btnReset");
  const btnAudio = el("btnAudio");
  const btnApplyRf = el("btnApplyRf");

  const threatBanner = el("threatBanner");
  const bannerState = el("bannerState");
  const bannerDetail = el("bannerDetail");
  const statContacts = el("statContacts");
  const statDroneId = el("statDroneId");
  const statWifi = el("statWifi");
  const statCycle = el("statCycle");
  const statActivity = el("statActivity");

  const specInfo = el("specInfo");
  const contactsBody = el("contactsBody");
  const telemetryDetails = el("telemetryDetails");
  const eventLog = el("eventLog");

  const chkAmp = el("chkAmp");
  const chkWifi = el("chkWifi");
  const rngLna = el("rngLna");
  const rngVga = el("rngVga");
  const rngSnr = el("rngSnr");
  const rngDwell = el("rngDwell");
  const valLna = el("valLna");
  const valVga = el("valVga");
  const valSnr = el("valSnr");
  const valDwell = el("valDwell");

  const specCanvas = el("spectrumCanvas");
  const specCtx = specCanvas.getContext("2d");
  const wfCanvas = el("waterfallCanvas");
  const wfCtx = wfCanvas.getContext("2d");
  const radarCanvas = el("radarCanvas");
  const radarCtx = radarCanvas.getContext("2d");

  let selectedBand = "5.8GHz";
  let bandSpectra = {};
  let peakHold = {};
  let audioEnabled = false;
  let lastAlertAt = 0;
  let announcedTracks = new Set();
  let audioCtx = null;
  let configHydrated = false;

  // Color LUT for waterfall (dark navy -> cyan -> green -> yellow -> red)
  const wfLut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let r = 0, g = 0, b = 0;
    if (t < 0.25) {
      const k = t / 0.25;
      r = 6; g = Math.round(14 + k * 42); b = Math.round(24 + k * 90);
    } else if (t < 0.5) {
      const k = (t - 0.25) / 0.25;
      r = Math.round(6 + k * 30); g = Math.round(56 + k * 140); b = Math.round(114 + k * 60);
    } else if (t < 0.78) {
      const k = (t - 0.5) / 0.28;
      r = Math.round(36 + k * 210); g = Math.round(196 + k * 34); b = Math.round(174 - k * 145);
    } else {
      const k = (t - 0.78) / 0.22;
      r = 250; g = Math.round(230 - k * 185); b = Math.round(29 - k * 20);
    }
    wfLut[i * 3] = r;
    wfLut[i * 3 + 1] = g;
    wfLut[i * 3 + 2] = b;
  }

  // Band pills
  document.querySelectorAll("#bandPills .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#bandPills .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      selectedBand = btn.dataset.band;
      wfCtx.fillStyle = "#06090c";
      wfCtx.fillRect(0, 0, wfCanvas.width, wfCanvas.height);
      if (selectedBand !== "AUTO" && bandSpectra[selectedBand]) {
        drawSpectrum(bandSpectra[selectedBand], true);
      }
    });
  });

  // Slider live labels
  rngLna.addEventListener("input", () => (valLna.textContent = `${rngLna.value} dB`));
  rngVga.addEventListener("input", () => (valVga.textContent = `${rngVga.value} dB`));
  rngSnr.addEventListener("input", () => (valSnr.textContent = `${rngSnr.value} dB`));
  rngDwell.addEventListener("input", () => (valDwell.textContent = `${rngDwell.value} ms`));

  // Audio alert helpers
  btnAudio.addEventListener("click", () => {
    audioEnabled = !audioEnabled;
    btnAudio.textContent = audioEnabled ? "🔊 AUDIO: ON" : "🔊 AUDIO: OFF";
    btnAudio.classList.toggle("active", audioEnabled);
    if (audioEnabled && !audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
  });

  function playAlertTone(spokenText) {
    if (!audioEnabled) return;
    const now = Date.now();
    if (now - lastAlertAt < 4500) return;
    lastAlertAt = now;
    try {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(1180, audioCtx.currentTime);
      osc.frequency.setValueAtTime(1480, audioCtx.currentTime + 0.12);
      gain.gain.setValueAtTime(0.14, audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.35);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start();
      osc.stop(audioCtx.currentTime + 0.36);
    } catch (_) {}
    if ("speechSynthesis" in window && spokenText) {
      try {
        const u = new SpeechSynthesisUtterance(spokenText);
        u.rate = 1.05;
        window.speechSynthesis.speak(u);
      } catch (_) {}
    }
  }

  // REST helpers
  async function apiPost(url) {
    const res = await fetch(url, { method: "POST" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      alert(data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  async function apiPatchConfig(payload) {
    const res = await fetch("/api/config", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      alert(data.detail || "Failed to update settings");
    }
    return data;
  }

  btnStart.addEventListener("click", () => apiPost("/api/start"));
  btnStop.addEventListener("click", () => apiPost("/api/stop"));
  btnReset.addEventListener("click", () => {
    announcedTracks.clear();
    peakHold = {};
    apiPost("/api/reset");
  });
  modeSelect.addEventListener("change", () => apiPatchConfig({ scan_mode: modeSelect.value }));
  sourceSelect.addEventListener("change", () => apiPatchConfig({ source: sourceSelect.value }));
  btnApplyRf.addEventListener("click", () => {
    apiPatchConfig({
      rf: {
        amp_enable: chkAmp.checked,
        lna_gain: Number(rngLna.value),
        vga_gain: Number(rngVga.value),
        droneid_dwell_ms: Number(rngDwell.value),
      },
      fpv_ofdm: { snr_threshold_db: Number(rngSnr.value) },
      tracker: { suppress_static_wifi: chkWifi.checked },
    });
  });

  // Draw spectrum & scrolling waterfall
  function drawSpectrum(frame, pushWaterfall = true) {
    if (!frame || !Array.isArray(frame.bins_db) || frame.bins_db.length < 4) return;
    const bins = frame.bins_db;
    const band = frame.band || "LIVE";
    const minDb = -105;
    const maxDb = -20;

    // Update decaying peak-hold per band
    if (!peakHold[band] || peakHold[band].length !== bins.length) {
      peakHold[band] = bins.slice();
    } else {
      const ph = peakHold[band];
      for (let i = 0; i < bins.length; i++) {
        ph[i] = Math.max(bins[i], ph[i] - 0.35);
      }
    }

    specInfo.textContent =
      `${band} | ${frame.start_mhz.toFixed(1)} – ${frame.end_mhz.toFixed(1)} MHz ` +
      `(Span ${frame.span_mhz.toFixed(1)} MHz) | Noise Floor: ${frame.noise_floor_db.toFixed(1)} dB`;

    const w = specCanvas.width;
    const h = specCanvas.height;
    const padL = 44, padR = 12, padT = 14, padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    specCtx.fillStyle = "#06090c";
    specCtx.fillRect(0, 0, w, h);

    // Grid lines
    specCtx.strokeStyle = "#14202d";
    specCtx.lineWidth = 1;
    specCtx.font = "10px Consolas, monospace";
    specCtx.fillStyle = "#6c8299";

    for (let db = -100; db <= -20; db += 20) {
      const y = padT + ((maxDb - db) / (maxDb - minDb)) * plotH;
      specCtx.beginPath();
      specCtx.moveTo(padL, y);
      specCtx.lineTo(w - padR, y);
      specCtx.stroke();
      specCtx.fillText(`${db}`, 8, y + 3);
    }

    const nFreqTicks = 6;
    for (let i = 0; i <= nFreqTicks; i++) {
      const frac = i / nFreqTicks;
      const x = padL + frac * plotW;
      const f = frame.start_mhz + frac * (frame.end_mhz - frame.start_mhz);
      specCtx.beginPath();
      specCtx.moveTo(x, padT);
      specCtx.lineTo(x, h - padB);
      specCtx.stroke();
      specCtx.fillText(`${f.toFixed(1)}`, Math.max(padL, x - 18), h - 7);
    }

    const dbToY = (db) => {
      const clamped = Math.max(minDb, Math.min(maxDb, db));
      return padT + ((maxDb - clamped) / (maxDb - minDb)) * plotH;
    };

    // Noise floor dashed line
    const nfY = dbToY(frame.noise_floor_db);
    specCtx.save();
    specCtx.setLineDash([5, 5]);
    specCtx.strokeStyle = "rgba(56, 189, 248, 0.7)";
    specCtx.beginPath();
    specCtx.moveTo(padL, nfY);
    specCtx.lineTo(w - padR, nfY);
    specCtx.stroke();
    specCtx.restore();

    // Peak-hold trace
    const ph = peakHold[band];
    specCtx.strokeStyle = "rgba(245, 158, 11, 0.55)";
    specCtx.lineWidth = 1.2;
    specCtx.beginPath();
    for (let i = 0; i < ph.length; i++) {
      const x = padL + (i / (ph.length - 1)) * plotW;
      const y = dbToY(ph[i]);
      if (i === 0) specCtx.moveTo(x, y);
      else specCtx.lineTo(x, y);
    }
    specCtx.stroke();

    // Live PSD trace + subtle area fill
    specCtx.strokeStyle = "#3ddc97";
    specCtx.lineWidth = 1.6;
    specCtx.beginPath();
    for (let i = 0; i < bins.length; i++) {
      const x = padL + (i / (bins.length - 1)) * plotW;
      const y = dbToY(bins[i]);
      if (i === 0) specCtx.moveTo(x, y);
      else specCtx.lineTo(x, y);
    }
    specCtx.stroke();

    specCtx.lineTo(w - padR, h - padB);
    specCtx.lineTo(padL, h - padB);
    specCtx.closePath();
    specCtx.fillStyle = "rgba(61, 220, 151, 0.11)";
    specCtx.fill();

    // Scroll waterfall down 2px and paint new top row
    if (pushWaterfall) {
      const ww = wfCanvas.width;
      const wh = wfCanvas.height;
      wfCtx.drawImage(wfCanvas, 0, 0, ww, wh - 2, 0, 2, ww, wh - 2);
      const img = wfCtx.createImageData(ww, 2);
      const data = img.data;
      const floorRef = frame.noise_floor_db - 4;
      const spanDb = 38;
      for (let x = 0; x < ww; x++) {
        const bi = Math.min(bins.length - 1, Math.floor((x / ww) * bins.length));
        const norm = Math.max(0, Math.min(1, (bins[bi] - floorRef) / spanDb));
        const ci = Math.floor(norm * 255) * 3;
        const r = wfLut[ci], g = wfLut[ci + 1], b = wfLut[ci + 2];
        for (let row = 0; row < 2; row++) {
          const off = (row * ww + x) * 4;
          data[off] = r;
          data[off + 1] = g;
          data[off + 2] = b;
          data[off + 3] = 255;
        }
      }
      wfCtx.putImageData(img, 0, 0);
    }
  }

  // Draw offline tactical radar map for decoded DJI O2 GPS + pilot/home + flight trail
  function drawRadar(contacts) {
    const w = radarCanvas.width;
    const h = radarCanvas.height;
    const cx = w / 2;
    const cy = h / 2;
    const maxR = Math.min(cx, cy) - 18;

    radarCtx.fillStyle = "#06090c";
    radarCtx.fillRect(0, 0, w, h);

    // Concentric range rings
    radarCtx.strokeStyle = "#172533";
    radarCtx.lineWidth = 1;
    for (let rFrac of [0.33, 0.66, 1.0]) {
      radarCtx.beginPath();
      radarCtx.arc(cx, cy, maxR * rFrac, 0, Math.PI * 2);
      radarCtx.stroke();
    }
    radarCtx.beginPath();
    radarCtx.moveTo(cx - maxR, cy); radarCtx.lineTo(cx + maxR, cy);
    radarCtx.moveTo(cx, cy - maxR); radarCtx.lineTo(cx, cy + maxR);
    radarCtx.stroke();

    radarCtx.fillStyle = "#5c748c";
    radarCtx.font = "10px Consolas, monospace";
    radarCtx.fillText("N", cx - 3, cy - maxR - 4);
    radarCtx.fillText("E", cx + maxR + 5, cy + 3);

    const gpsContacts = contacts.filter((c) => c.telemetry && (c.telemetry.latitude || c.telemetry.longitude));
    if (gpsContacts.length === 0) {
      radarCtx.fillStyle = "#6b8299";
      radarCtx.fillText("NO DECODED GPS TRACKS YET", cx - 78, cy + 4);
      return;
    }

    // Center radar on first pilot/home location (or drone's first point)
    const firstTel = gpsContacts[0].telemetry;
    const refLat = firstTel.pilot_latitude || firstTel.home_latitude || firstTel.latitude;
    const refLon = firstTel.pilot_longitude || firstTel.home_longitude || firstTel.longitude;
    const metersPerDegLat = 111320;
    const metersPerDegLon = 111320 * Math.cos((refLat * Math.PI) / 180);

    // Auto-scale range ring radius
    let maxDistM = 350;
    for (const c of gpsContacts) {
      const dx = (c.telemetry.longitude - refLon) * metersPerDegLon;
      const dy = (c.telemetry.latitude - refLat) * metersPerDegLat;
      maxDistM = Math.max(maxDistM, Math.hypot(dx, dy) * 1.3);
    }

    radarCtx.fillStyle = "#6c8299";
    radarCtx.fillText(`${Math.round(maxDistM)}m`, cx + 4, cy - maxR + 12);

    // Draw pilot/home marker at center
    radarCtx.fillStyle = "#38bdf8";
    radarCtx.beginPath();
    radarCtx.arc(cx, cy, 4, 0, Math.PI * 2);
    radarCtx.fill();
    radarCtx.fillText("HOME/PILOT", cx + 7, cy + 12);

    const toXY = (lat, lon) => {
      const dx = (lon - refLon) * metersPerDegLon;
      const dy = (lat - refLat) * metersPerDegLat;
      return [cx + (dx / maxDistM) * maxR, cy - (dy / maxDistM) * maxR];
    };

    for (const c of gpsContacts) {
      const trail = c.trail || [];
      if (trail.length > 1) {
        radarCtx.strokeStyle = "rgba(167, 139, 250, 0.7)";
        radarCtx.lineWidth = 1.6;
        radarCtx.beginPath();
        trail.forEach(([lat, lon], idx) => {
          const [px, py] = toXY(lat, lon);
          if (idx === 0) radarCtx.moveTo(px, py);
          else radarCtx.lineTo(px, py);
        });
        radarCtx.stroke();
      }
      const [dx, dy] = toXY(c.telemetry.latitude, c.telemetry.longitude);
      radarCtx.fillStyle = "#ef4444";
      radarCtx.beginPath();
      radarCtx.arc(dx, dy, 5, 0, Math.PI * 2);
      radarCtx.fill();
      radarCtx.fillStyle = "#f8fafc";
      radarCtx.fillText(
        `${c.telemetry.model_name} (${c.telemetry.height_m}m)`,
        Math.min(w - 135, Math.max(6, dx + 8)),
        Math.max(12, dy - 6)
      );
    }
  }

  function renderTelemetryCards(contacts) {
    const djiContacts = contacts.filter(
      (c) => c.category === "DJI_DRONEID_O2" || c.category === "DJI_DRONEID_O4" || c.category === "DJI_DRONEID_PHY"
    );
    if (djiContacts.length === 0) {
      telemetryDetails.innerHTML =
        `<div class="empty-tel">Listening for DJI OcuSync Zadoff-Chu DroneID bursts (15.36 MS/s)...</div>`;
      return;
    }
    telemetryDetails.innerHTML = djiContacts
      .map((c) => {
        if (c.telemetry) {
          const t = c.telemetry;
          const speed = Math.hypot(t.velocity_north_ms, t.velocity_east_ms).toFixed(1);
          return `
            <div class="tel-card">
              <div class="tel-card-head">
                <span>${t.model_name} · ${t.serial}</span>
                <span class="tag tag-confirmed">O2 DECODED</span>
              </div>
              <div class="tel-kv">
                <div>GPS: ${t.latitude.toFixed(5)}, ${t.longitude.toFixed(5)}</div>
                <div>Height: ${t.height_m.toFixed(1)}m (Alt ${t.altitude_m.toFixed(0)}m)</div>
                <div>Speed: ${speed} m/s · Yaw ${t.yaw_deg.toFixed(0)}°</div>
                <div>Freq: ${c.center_freq_mhz.toFixed(1)} MHz · SNR ${c.snr_db} dB</div>
              </div>
            </div>`;
        }
        const d = c.details || {};
        return `
          <div class="tel-card">
            <div class="tel-card-head">
              <span>${c.label}</span>
              <span class="tag tag-confirmed">O3/O4 PHY+CRC</span>
            </div>
            <div class="tel-kv">
              <div>Freq: ${c.center_freq_mhz.toFixed(1)} MHz (${c.band})</div>
              <div>SNR: ${c.snr_db} dB · CFO: ${d.cfo_hz ?? "—"} Hz</div>
              <div>ZC Score: ${d.zc_score ?? "—"} · CP: ${d.cp_score ?? "—"}</div>
              <div>CRC24A: ${d.crc24a_ok ? "OK" : "—"} · CRC16: ${d.dji_crc16_ok ? "OK" : "—"}</div>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderContacts(contacts) {
    if (!contacts || contacts.length === 0) {
      contactsBody.innerHTML = `<tr><td colspan="8" class="empty-row">No active UAS contacts detected.</td></tr>`;
      return;
    }
    contactsBody.innerHTML = contacts
      .map((c) => {
        const pct = Math.round(c.confidence * 100);
        const stCls = `tag-${c.state.toLowerCase()}`;
        const fillColor = c.state === "CONFIRMED" ? "#ef4444" : c.state === "SUSPECTED" ? "#f59e0b" : "#3ddc97";
        return `
          <tr>
            <td><span class="tag ${stCls}">${c.state}</span></td>
            <td><span class="cat-badge cat-${c.category}">${c.category}</span></td>
            <td>${c.label}</td>
            <td>${c.center_freq_mhz.toFixed(2)}</td>
            <td>${c.bandwidth_mhz.toFixed(1)}</td>
            <td>${c.snr_db.toFixed(1)} dB</td>
            <td><span class="conf-bar"><span class="conf-fill" style="width:${pct}%;background:${fillColor}"></span></span>${pct}%</td>
            <td>${c.hits}</td>
          </tr>`;
      })
      .join("");
  }

  function renderEvents(events) {
    if (!events || events.length === 0) return;
    eventLog.innerHTML = events
      .slice(0, 40)
      .map((ev) => {
        const dt = new Date(ev.timestamp * 1000);
        const ts = dt.toTimeString().slice(0, 8);
        return `<div class="ev-line"><span class="ev-time">${ts}</span><span class="ev-${ev.level}">${ev.message}</span></div>`;
      })
      .join("");
  }

  function applyState(state) {
    const running = Boolean(state.running);
    btnStart.disabled = running;
    btnStop.disabled = !running;

    const hw = state.hardware || {};
    hwSubtitle.textContent = hw.online
      ? `${hw.board_name} (${hw.backend})`
      : `${hw.backend || "auto"} · ${hw.error || "STANDBY"}`;

    if (state.config) {
      modeSelect.value = state.config.scan_mode;
      sourceSelect.value = state.config.source;
      if (!configHydrated) {
        chkAmp.checked = Boolean(state.config.rf.amp_enable);
        chkWifi.checked = Boolean(state.config.tracker.suppress_static_wifi);
        rngLna.value = state.config.rf.lna_gain;
        rngVga.value = state.config.rf.vga_gain;
        rngSnr.value = state.config.fpv_ofdm.snr_threshold_db;
        rngDwell.value = state.config.rf.droneid_dwell_ms;
        valLna.textContent = `${rngLna.value} dB`;
        valVga.textContent = `${rngVga.value} dB`;
        valSnr.textContent = `${rngSnr.value} dB`;
        valDwell.textContent = `${rngDwell.value} ms`;
        configHydrated = true;
      }
    }

    // Banner
    const sysState = running ? (state.system_state || "CLEAR") : "STANDBY";
    const contacts = state.contacts || [];
    threatBanner.className = `threat-banner state-${sysState === "STANDBY" ? "clear" : sysState.toLowerCase()}`;
    bannerState.textContent =
      sysState === "CLEAR" ? "AIRSPACE CLEAR" :
      sysState === "CONFIRMED" ? "UAS CONTACT CONFIRMED" :
      sysState === "SUSPECTED" ? "UAS SIGNAL SUSPECTED" :
      sysState === "OBSERVED" ? "SIGNAL OBSERVED" : "STANDBY";

    if (contacts.length > 0 && running) {
      const top = contacts[0];
      bannerDetail.textContent =
        `Primary: ${top.label} @ ${top.center_freq_mhz.toFixed(2)} MHz · SNR ${top.snr_db.toFixed(1)} dB · Conf ${Math.round(top.confidence * 100)}%`;
      if (top.state === "CONFIRMED" && !announcedTracks.has(top.track_id)) {
        announcedTracks.add(top.track_id);
        playAlertTone(`Drone detected. ${top.category.replace(/_/g, " ")} at ${Math.round(top.center_freq_mhz)} megahertz.`);
      }
    } else if (running) {
      bannerDetail.textContent = `Scanning active — ${state.activity || ""}`;
    } else {
      bannerDetail.textContent = "Connect HackRF One or switch SDR to RF Simulator and click START";
    }

    const st = state.stats || {};
    statContacts.textContent = st.active_contacts ?? 0;
    statDroneId.textContent = st.droneid_frames_decoded ?? 0;
    statWifi.textContent = st.wifi_clutter_suppressed ?? 0;
    statCycle.textContent = state.cycle_ms ? `${Math.round(state.cycle_ms)} ms` : "—";
    statActivity.textContent = state.activity || "STANDBY";

    if (state.band_spectra) {
      bandSpectra = { ...bandSpectra, ...state.band_spectra };
      if (selectedBand !== "AUTO" && bandSpectra[selectedBand]) {
        drawSpectrum(bandSpectra[selectedBand], false);
      }
    }

    renderContacts(contacts);
    renderTelemetryCards(contacts);
    drawRadar(contacts);
    renderEvents(state.events);
  }

  // WebSocket with automatic reconnect
  function connectWs() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws`);
    ws.onopen = () => {
      wsDot.className = "brand-dot online";
    };
    ws.onclose = () => {
      wsDot.className = "brand-dot error";
      setTimeout(connectWs, 1500);
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "spectrum" && msg.spectrum) {
        const b = msg.spectrum.band;
        if (b) bandSpectra[b] = msg.spectrum;
        if (selectedBand === "AUTO" || selectedBand === b) {
          drawSpectrum(msg.spectrum, true);
        }
      } else if (msg.type === "state") {
        applyState(msg);
      }
    };
  }

  connectWs();
})();
