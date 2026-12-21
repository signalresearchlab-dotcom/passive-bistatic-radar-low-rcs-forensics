# Passive Bistatic Radar (PBR) ECA Clutter Suppression & Low-RCS Target Forensics

An industrial-grade **Passive Bistatic Radar (PBR) & Counter-Low-Observable DSP Pipeline** in **Python & NumPy** that recovers ultra-weak low-RCS target echoes (`-38 dB` below direct-path illuminator blast) using **Extensive Cancellation Algorithm (ECA)** clutter suppression and **2D Cross-Ambiguity Function (`CAF`) Range-Doppler** processing.

## Passive Bistatic Radar & Low-RCS Range-Doppler Dashboard
![PBR Low-RCS CAF Dashboard](results/pbr_low_rcs_caf_dashboard.png)

## Verified Engineering Benchmarks
* **ECA Least-Squares Clutter Cancellation:** Suppresses `+50 dB` direct-path blast and stationary multipath ground clutter by **`39.91 dB`**, lifting the buried target echo to **`55.69 dB` post-ECA CAF SNR**.
* **Zero-Error Range-Doppler Lock:** Recovers exact **`6.30 km` bistatic range (`0.0 m` error)** and **`+140.0 Hz` bistatic Doppler (`0.0 Hz` error, `420.0 m/s` velocity)** over a `50 ms` Coherent Processing Interval (`2.0 MSPS` VHF illuminator).

## Repository Structure
* `scripts/pbr_low_rcs_engine.py` — Dual-channel Reference/Surveillance IQ simulator, ECA clutter suppressor, 2D Range-Doppler CAF processor & 4-panel dashboard generator.
* `tests/test_pbr_engine.py` — Automated unit tests verifying clutter suppression and zero-error range/Doppler lock.
* `results/pbr_low_rcs_caf_dashboard.png` — 4-panel pre/post-ECA Range-Doppler CAF heatmaps and range/velocity cuts.
* `results/pbr_low_rcs_report.json` — Quantitative PBR detection & clutter cancellation report.

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/passive-bistatic-radar-low-rcs-forensics/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
