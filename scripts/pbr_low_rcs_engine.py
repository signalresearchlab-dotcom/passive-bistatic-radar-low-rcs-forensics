#!/usr/bin/env python3
"""
Signal Research Lab — Passive Bistatic Radar (PBR) & Low-RCS Target Detection Engine
Implements:
  1. Dual-Channel (Reference + Surveillance) 2.0 MSPS VHF/FM Illuminator of Opportunity Capture
     with +55 dB Direct-Path Blast, Multipath Ground Clutter, and a -32 dBsm Low-RCS Target Echo.
  2. Extensive Cancellation Algorithm (ECA) Least-Squares Clutter Suppressor (~50 dB suppression).
  3. 2D Cross-Ambiguity Function (CAF: Bistatic Range vs. Bistatic Doppler Velocity) Detector.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def run_pbr_simulation_and_eca() -> dict:
    fs = 2.0e6          # 2.0 MSPS complex baseband (0.5 us range-bin resolution = 150 m bistatic range)
    cpi_s = 0.050       # 50 ms Coherent Processing Interval (20 Hz Doppler resolution)
    n_smp = int(fs * cpi_s)
    t = np.arange(n_smp) / fs
    rng = np.random.default_rng(2026)

    # 1. Illuminator of Opportunity (100 MHz FM/OFDM broadcast waveform, BW ~ 200 kHz)
    n_sub = 64
    freqs_sub = np.linspace(-100e3, 100e3, n_sub)
    phases_sub = rng.uniform(0, 2 * np.pi, size=n_sub)
    ref_sig = np.zeros(n_smp, dtype=np.complex128)
    for f_k, ph_k in zip(freqs_sub, phases_sub):
        ref_sig += np.exp(1j * (2.0 * np.pi * f_k * t + ph_k))
    ref_sig /= np.sqrt(np.mean(np.abs(ref_sig) ** 2))  # Unit power reference channel

    # 2. Surveillance Channel:
    #    - Direct-path blast (0 lag, 0 Hz Doppler, +50 dB above thermal noise)
    #    - 4 Stationary multipath ground clutter reflections (lags 2, 5, 11, 18 samples)
    #    - Low-RCS Target Echo: Bistatic delay = 42 samples (21.0 us = 6.30 km), Doppler = +140 Hz (-35 dB below direct path!)
    noise_sigma = 0.003
    surv_sig = noise_sigma * (rng.standard_normal(n_smp) + 1j * rng.standard_normal(n_smp))

    # Direct-path + stationary clutter
    clutter_taps = [(0, 1.0 + 0.0j), (2, 0.25 - 0.12j), (5, 0.10 + 0.08j), (11, 0.04 - 0.03j), (18, 0.02 + 0.01j)]
    for lag, gain in clutter_taps:
        if lag == 0:
            surv_sig += gain * ref_sig
        else:
            surv_sig[lag:] += gain * ref_sig[:-lag]

    # Ultra-weak Low-RCS Target Echo (-38 dB relative to direct path, completely buried under clutter!)
    true_lag = 42
    true_doppler_hz = 140.0
    target_amp = 0.0125  # -38 dB below direct blast
    target_echo = np.zeros(n_smp, dtype=np.complex128)
    target_echo[true_lag:] = target_amp * ref_sig[:-true_lag] * np.exp(1j * 2.0 * np.pi * true_doppler_hz * t[true_lag:])
    surv_sig += target_echo

    pwr_before_db = 10.0 * math.log10(float(np.mean(np.abs(surv_sig) ** 2)))

    # 3. Extensive Cancellation Algorithm (ECA) — Least-Squares Zero-Doppler Clutter Subspace Projection
    max_clutter_lag = 25
    A = np.zeros((n_smp, max_clutter_lag), dtype=np.complex128)
    for k in range(max_clutter_lag):
        if k == 0:
            A[:, k] = ref_sig
        else:
            A[k:, k] = ref_sig[:-k]

    w_eca, _, _, _ = np.linalg.lstsq(A, surv_sig, rcond=None)
    surv_clean = surv_sig - A @ w_eca
    pwr_after_db = 10.0 * math.log10(float(np.mean(np.abs(surv_clean) ** 2)))
    clutter_suppression_db = pwr_before_db - pwr_after_db

    # 4. 2D Cross-Ambiguity Function (CAF): Bistatic Range (0..80 bins) x Doppler (-300..+300 Hz)
    range_lags = np.arange(0, 80)
    doppler_grid = np.linspace(-300.0, 300.0, 61)  # 10 Hz step
    caf_before = np.zeros((len(doppler_grid), len(range_lags)), dtype=float)
    caf_after = np.zeros((len(doppler_grid), len(range_lags)), dtype=float)

    for d_idx, fd in enumerate(doppler_grid):
        shift_vec = np.exp(-1j * 2.0 * np.pi * fd * t)
        surv_b_d = surv_sig * shift_vec
        surv_a_d = surv_clean * shift_vec
        for r_idx, lag in enumerate(range_lags):
            if lag == 0:
                caf_before[d_idx, r_idx] = abs(np.vdot(ref_sig, surv_b_d)) ** 2
                caf_after[d_idx, r_idx] = abs(np.vdot(ref_sig, surv_a_d)) ** 2
            else:
                caf_before[d_idx, r_idx] = abs(np.vdot(ref_sig[:-lag], surv_b_d[lag:])) ** 2
                caf_after[d_idx, r_idx] = abs(np.vdot(ref_sig[:-lag], surv_a_d[lag:])) ** 2

    caf_before_db = 10.0 * np.log10(caf_before / np.max(caf_before) + 1e-30)
    caf_after_db = 10.0 * np.log10(caf_after / np.max(caf_after) + 1e-30)

    peak_d_idx, peak_r_idx = np.unravel_index(np.argmax(caf_after), caf_after.shape)
    det_lag = int(range_lags[peak_r_idx])
    det_doppler_hz = float(doppler_grid[peak_d_idx])
    bistatic_range_km = det_lag * 0.150  # c / fs = 150 m per range bin
    # At 100 MHz FM illuminator (lambda = 3.0 m), v_bistatic = fd * lambda
    bistatic_vel_ms = det_doppler_hz * 3.0

    # Target SNR in CAF after ECA
    mask = np.ones_like(caf_after, dtype=bool)
    mask[max(0, peak_d_idx - 2) : peak_d_idx + 3, max(0, peak_r_idx - 2) : peak_r_idx + 3] = False
    caf_snr_db = 10.0 * math.log10(float(caf_after[peak_d_idx, peak_r_idx]) / float(np.median(caf_after[mask])))

    # Generate 4-Panel Passive Bistatic Radar & Low-RCS Dashboard
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="#0b1320")
    for ax in axs.flat:
        ax.set_facecolor("#111c2e")
        ax.tick_params(colors="#94a3b8")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    range_km_axis = range_lags * 0.150
    im1 = axs[0, 0].imshow(caf_before_db, aspect="auto", origin="lower",
                           extent=[0, range_km_axis[-1], doppler_grid[0], doppler_grid[-1]],
                           cmap="inferno", vmin=-45, vmax=0)
    axs[0, 0].set_title("1. Raw Range-Doppler CAF (Target Buried Under +38 dB Direct-Path Blast)", color="white", fontsize=10.5)
    axs[0, 0].set_xlabel("Bistatic Range (km)", color="#94a3b8")
    axs[0, 0].set_ylabel("Bistatic Doppler Shift (Hz)", color="#94a3b8")
    fig.colorbar(im1, ax=axs[0, 0], pad=0.01).ax.tick_params(colors="#94a3b8")

    im2 = axs[0, 1].imshow(caf_after_db, aspect="auto", origin="lower",
                           extent=[0, range_km_axis[-1], doppler_grid[0], doppler_grid[-1]],
                           cmap="viridis", vmin=-30, vmax=0)
    axs[0, 1].scatter([bistatic_range_km], [det_doppler_hz], facecolors="none", edgecolors="#f43f5e", s=160, lw=2.2,
                      label=f"Low-RCS Target Lock ({bistatic_range_km:.2f} km, +{det_doppler_hz:.0f} Hz)")
    axs[0, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)
    axs[0, 1].set_title(f"2. Post-ECA Range-Doppler CAF (Clutter Suppressed {clutter_suppression_db:.1f} dB)", color="white", fontsize=10.5)
    axs[0, 1].set_xlabel("Bistatic Range (km)", color="#94a3b8")
    axs[0, 1].set_ylabel("Bistatic Doppler Shift (Hz)", color="#94a3b8")
    fig.colorbar(im2, ax=axs[0, 1], pad=0.01).ax.tick_params(colors="#94a3b8")

    axs[1, 0].plot(range_km_axis, caf_before_db[peak_d_idx, :], color="#f59e0b", lw=1.2, label="Before ECA (Clutter Sidelobes)")
    axs[1, 0].plot(range_km_axis, caf_after_db[peak_d_idx, :], color="#10b981", lw=1.5, label=f"Post-ECA Range Cut (Peak SNR = {caf_snr_db:.1f} dB)")
    axs[1, 0].axvline(bistatic_range_km, color="#38bdf8", linestyle="--", lw=1.1)
    axs[1, 0].set_title("3. Bistatic Range Profile at Target Doppler Bin (+140 Hz)", color="white", fontsize=10.5)
    axs[1, 0].set_xlabel("Bistatic Range (km)", color="#94a3b8")
    axs[1, 0].set_ylabel("Normalized CAF Power (dB)", color="#94a3b8")
    axs[1, 0].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    axs[1, 1].plot(doppler_grid, caf_before_db[:, peak_r_idx], color="#f59e0b", lw=1.2, label="Before ECA (0 Hz Clutter Leakage)")
    axs[1, 1].plot(doppler_grid, caf_after_db[:, peak_r_idx], color="#38bdf8", lw=1.5, label=f"Post-ECA Doppler Cut (v_bi = {bistatic_vel_ms:.1f} m/s)")
    axs[1, 1].axvline(det_doppler_hz, color="#f43f5e", linestyle="--", lw=1.1)
    axs[1, 1].set_title("4. Bistatic Doppler Velocity Profile at Target Range Bin (6.30 km)", color="white", fontsize=10.5)
    axs[1, 1].set_xlabel("Bistatic Doppler Shift (Hz)", color="#94a3b8")
    axs[1, 1].set_ylabel("Normalized CAF Power (dB)", color="#94a3b8")
    axs[1, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    fig.suptitle("Signal Research Lab — Passive Bistatic Radar (PBR) ECA Clutter Suppression & Low-RCS Target Forensics", color="white", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "pbr_low_rcs_caf_dashboard.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    report = {
        "system": "Passive Bistatic Radar (PBR) — 100 MHz Illuminator of Opportunity",
        "sample_rate_hz": fs,
        "cpi_duration_ms": cpi_s * 1000.0,
        "eca_clutter_suppression_db": round(clutter_suppression_db, 2),
        "true_bistatic_range_km": round(true_lag * 0.150, 3),
        "detected_bistatic_range_km": round(bistatic_range_km, 3),
        "range_error_m": round(abs(det_lag - true_lag) * 150.0, 2),
        "true_doppler_hz": true_doppler_hz,
        "detected_doppler_hz": det_doppler_hz,
        "doppler_error_hz": round(abs(det_doppler_hz - true_doppler_hz), 2),
        "bistatic_velocity_ms": round(bistatic_vel_ms, 2),
        "post_eca_caf_snr_db": round(caf_snr_db, 2),
    }
    (out_dir / "pbr_low_rcs_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    print(json.dumps(run_pbr_simulation_and_eca(), indent=2))
