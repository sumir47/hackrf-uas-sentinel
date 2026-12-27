# HackRF UAS Sentinel

A cross-platform (Windows + Linux), **passive receive-only** RF drone detection and telemetry decoding system built from scratch for **HackRF One**, featuring a live offline-capable Web Dashboard with spectrum, scrolling waterfall, and GPS radar.

---

## Key Capabilities

| Signal Type | Bands | Method | What You Get |
|---|---|---|---|
| **DJI OcuSync 2 DroneID** | 2.4 & 5.8 GHz (`15.36 MS/s`) | Zadoff-Chu root 600 + 147 matched filter, CP timing & CFO, QPSK Gold descrambler, pure-Python 3GPP LTE Turbo FEC (`K=1408, E=7200`), CRC-24A + DJI CRC-16 | **Full decoded telemetry**: serial number, model name, live GPS lat/lon, altitude/height, velocity, yaw, pilot & home location, live radar trail |
| **DJI OcuSync 3 / O4 DroneID** | 2.4 & 5.8 GHz (`15.36 MS/s`) | Same ZC PHY preamble + LTE Turbo FEC + double-CRC verification (`INFP/0x87`, `CRYP/0xAA`) | **Zero-Wi-Fi-false-positive DJI detection** + session hash & RF fingerprinting (payload remains encrypted on O4) |
| **DJI Wideband OFDM Video** | 2.4 & 5.8 GHz (`20 MS/s`) | Welch/Hann PSD + 5th-percentile noise floor + interior flatness classification (10–40 MHz rectangular plateaus) | Detects DJI downlinks even when DroneID isn't active; aligns 2.4 GHz windows with Wi-Fi ch 1/6/11 to suppress static Wi-Fi APs |
| **Analog FPV Video** | 5.8 GHz (`5725–5850 MHz`) | Domed FM spectral classifier (3–12.5 MHz) + standard channel mapping | Instant channel label (Raceband `R1–R8`, FatShark `F1–F8`, Boscam `A/E`) |
| **RC & Telemetry FHSS** | 433 / 868 / 915 MHz & 2.4 GHz | Multi-channel hop cluster tracker (requires ≥3 distinct channels + sequential hops) | Detects ELRS, TBS Crossfire, FrSky, SiK telemetry while rejecting static interferers |

### Why Native `libhackrf` Streaming Matters for DJI
Spawning `hackrf_transfer` per channel introduces ~200–400 ms of USB re-enumeration dead time and yields `<1%` air-time duty cycle — missing brief **0.64 ms DJI DroneID bursts** and fast FHSS hops.

`hackrf-uas-sentinel` loads **`libhackrf`** directly via Python `ctypes` (`hackrf.dll` on Windows, `libhackrf.so.0` on Linux), keeping the USB stream open across hops (~2 ms retune) with automatic fallback to `hackrf_transfer` CLI if the shared library isn't present.

---

## Quick Start

### Windows 10 / 11

1. Install **Python 3.10+** (check *"Add Python to PATH"*).
2. Install **HackRF tools & `hackrf.dll`** via [Radioconda](https://github.com/ryanvolz/radioconda) and add `C:\Users\<YOU>\radioconda\Library\bin` to System `PATH`.
3. Double-click or run:
   ```bat
   scripts\install.bat
   scripts\run.bat
   ```
4. Open **http://127.0.0.1:8080** in your browser.

### Linux (Ubuntu / Debian / Raspberry Pi)

```bash
sudo apt update && sudo apt install -y hackrf libhackrf0 libhackrf-dev python3-venv
chmod +x scripts/install.sh scripts/run.sh
./scripts/install.sh
./scripts/run.sh
```

### Test Immediately Without a Drone (Synthetic RF Simulator Mode)

Verify the entire DSP pipeline (live orbiting DJI Air 2S O2 GPS telemetry, DJI O4 encrypted DroneID, 5.8 GHz Analog FPV R4, DJI 5.8/2.4 GHz OFDM, Wi-Fi clutter suppression, and 915 MHz ELRS FHSS) immediately:

```bash
# Linux / macOS
./scripts/run.sh --simulate

# Windows
scripts\run.bat --simulate
```

### Headless CLI Mode (Raspberry Pi / SSH)

```bash
.venv/bin/python -m sentinel --headless --mode dji_priority
```

---

## Field Tips for Detecting DJI with HackRF One

1. **Antenna:** The stock ANT500 telescopic whip performs poorly at 5.8 GHz. Use a **dual-band 2.4 / 5.8 GHz omni or directional patch antenna** for reliable DJI detection.
2. **Start in `DJI OcuSync Priority` mode:** Sweeps the complete paper-verified DJI DroneID raster channels (`2399.5, 2414.5, 2429.5, 2444.5, 2459.5, 2474.5 MHz` and `5741.5, 5756.5, 5771.5, 5776.5, 5786.5, 5796.5, 5801.5, 5816.5, 5831.5 MHz`) at `15.36 MS/s` with `350 ms` dwell, unified modern 9-symbol + legacy 8-symbol decoding, ±150 kHz crystal-drift CFO recovery, and active-channel priority, plus 2.4 & 5.8 GHz wideband OFDM sweeps.
3. **RF Gain:** Start with **RF Amp ON (`+14 dB`), LNA `32 dB`, VGA `32 dB`**. Only turn RF Amp OFF if strong nearby transmitters overload the HackRF 8-bit ADC.
4. **OcuSync 2 vs OcuSync 3/4:**
   - **O2** (Mini 2, Air 2, Air 2S, Mavic 2, Mavic Pro, DJI FPV): decodes full GPS coordinates, altitude, speed, pilot/home position, and serial number.
   - **O3/O4** (Mavic 3, Mini 3/4 Pro, Air 3, Avata 2): DroneID payloads are encrypted, so the detector verifies the Zadoff-Chu PHY + double CRC and raises a confirmed **`DJI_DRONEID_O4`** alert with zero Wi-Fi false positives.

---

## Project Architecture

```text
sentinel/
├── config.py                  # Pydantic config + config.json persistence
├── cli.py                     # CLI & server launcher (--simulate, --headless, --mode)
├── hardware/
│   ├── base.py                # SDRSource abstraction
│   ├── libhackrf.py           # Continuous ctypes libhackrf driver + CLI fallback
│   └── simulator.py           # Realistic int8 IQ simulator (DJI O2/O4, FPV, OFDM, ELRS)
├── dsp/
│   ├── psd.py                 # Hann/Welch PSD, DC-notch interpolation, 5th-pct noise floor
│   ├── lte_turbo.py           # Pure-Python 3GPP TS 36.212 LTE Turbo FEC (K=1408, F1=43, F2=88) + CRC-24A
│   ├── dji_droneid.py         # Unified 9/8-sym DJI OcuSync ZC PHY + ±150 kHz CFO + O2 telemetry decoder
│   ├── fpv_ofdm.py            # 5.8 GHz Analog FPV vs DJI OFDM classifier + Wi-Fi clutter hints
│   └── fhss.py                # STFT time-sliced multi-band RC FHSS hop cluster detector
├── engine/
│   ├── tracker.py             # Thread-safe contact tracker, confidence hysteresis, GPS trails
│   └── scanner.py             # Multi-band scan scheduler, active-channel lock-on & WS broadcaster
└── web/
    ├── app.py                 # FastAPI REST API + WebSocket stream
    └── static/                # Zero-CDN offline dashboard (Spectrum, Waterfall, GPS Radar)
tests/                         # 19 automated DSP, CFO, legacy 8-sym, STFT FHSS, driver & API tests
```

---

## Research & Technical References

- **Schiller et al. (NDSS 2023)** — *Drone Security and the Mysterious Case of DJI's DroneID* (`RUB-SysSec/DroneSecurity`): OcuSync PHY structure, 9/8-symbol OFDM layout, QPSK quadrant handling, product-type table, Gold sequence (`0x12345678`).
- **Bender (2022, arXiv:2207.10795)** — *DJI Drone IDs Are Not Encrypted*: 2.4 & 5.8 GHz 13-channel frequency raster and 12–20 burst dwell behavior before hopping.
- **3GPP TS 36.212** & **`ttsou/turbofec`** — LTE Turbo interleaver (`K=1408, f1=43, f2=88`), RSC (`013/015`), sub-block interleaving & `RV=0` rate matching (`E=7200`), CRC-24A (`0x1864CFB`).
- **STFT / Blind UAV FHSS & OFDM RF Detection Literature** — Time-sliced STFT burst tracking for rapid FHSS RC links (ELRS/Crossfire) and spectral flatness separation of wideband OFDM vs FM FPV carriers.

---

## Running Tests

```bash
.venv/bin/pytest -v
```

---

## Legal Notice

This project is **strictly passive (receive-only)** and contains no RF transmission or jamming functionality. Always comply with local radio and privacy regulations in your jurisdiction.
