"""Minimal APDA water-vapour retrieval demo, on the HYPS simulated dataset.

Two inputs:
- the LUT: radiative-transfer table used by the algorithm (all WV values),
- the HYPS file: MODTRAN-simulated TOA spectra, each simulated with a known
  water vapour. That known value is the truth we score against; a real
  image has no truth.

Run:  pixi run python examples/hyps_demo.py
Data: $APDA_LUT_PATH / $APDA_TOA_PATH (defaults: the HYPS files on /mnt/ceph).
"""

import os

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.stats import pearsonr, spearmanr

from core import log

from apda import APDALUT, retrieve

from add_noise import add_noise

def add_model_noise(rho, snr_model_name, ):
    a = noise_def.a.sel(snr_model_name=snr_model_name).values[noise_idx]  # (n_toa_ch,)
    b = noise_def.b.sel(snr_model_name=snr_model_name).values[noise_idx]  # (n_toa_ch,)
    return add_noise(rho, a, b,)

# --- Scoring ------------------------------------------------------------------
def score_and_plot(pw, label, band, instrument):
    """Score a retrieval against truth and save the scatter + residual plots.

    `label` is used in titles/filenames (e.g. "noise_free" or an SNR model name).
    `instrument` is folded into every figure filename.
    """
    # --- Scoring: truth is per config, broadcast over the 10 surfaces --------
    rel_err = abs(pw - wv_true) / wv_true
    print(f"{label} {band} nm: median relative error {float(rel_err.median()):.1%}")

    p = pw.values.ravel()
    t = np.broadcast_to(wv_true.values[:, None], pw.shape).ravel()

    r, _ = pearsonr(p, t)
    rho_s, _ = spearmanr(p, t)
    mse = float(np.mean((p - t) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(p - t)))

    residual = p - t

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [3, 2]})

    # --- Left: scatter pw vs wv_true -----------------------------------------
    ax.scatter(t, p, s=8, alpha=0.5, edgecolors="none", label="retrieval")
    lims = [min(t.min(), p.min()), max(t.max(), p.max())]
    ax.plot(lims, lims, "r--", lw=1, label="1:1")
    ax.set_xlabel("wv_true (g/cm²)")
    ax.set_ylabel("pw retrieved (g/cm²)")
    ax.set_title(f"APDA {band} nm — {label}")
    ax.text(0.98, 0.02, f"Pearson r = {r:.4f}\nSpearman ρ = {rho_s:.4f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.8))
    ax.legend(loc="upper left")

    # --- Right: histogram of residuals (pw - wv_true) + error stats ----------
    ax2.hist(residual, bins=40, color="steelblue", edgecolor="white", alpha=0.85)
    mu = float(np.mean(residual))
    sd = float(np.std(residual))
    ax2.axvline(0.0, color="k", ls="--", lw=1)
    ax2.axvline(mu, color="red", ls="-", lw=1)
    ax2.set_xlabel("residual  pw − wv_true (g/cm²)")
    ax2.set_ylabel("count")
    ax2.set_title(f"Residuals — {band} nm")
    stats = (f"MSE  = {mse:.3e} g²/cm⁴\n"
             f"RMSE = {rmse:.4f} g/cm²\n"
             f"MAE  = {mae:.4f} g/cm²\n"
             f"mean = {mu:+.4f}\nstd  = {sd:.4f}")
    ax2.text(0.98, 0.97, stats, transform=ax2.transAxes, ha="right", va="top",
             fontsize=10, family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.8))
    fig.tight_layout()
    out = f"images/{instrument}_pw_vs_wv_true_{label}_{band}.png"
    os.makedirs("images", exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"{label} {band} nm: r={r:.4f}, MSE={mse:.3e}, RMSE={rmse:.4f}, MAE={mae:.4f}  -> {out}")

    stats = {
        "instrument": instrument,
        "noise_model": label,
        "band_nm": band,
        "median_rel_err": float(rel_err.median()),
        "pearson_r": float(r),
        "spearman_rho": float(rho_s),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "residual_mean": mu,
        "residual_std": sd,
    }
    return stats

# --- Retrieval -----------------------------------------------------------------
def run_retrievals(label, instrument):
    """Retrieve pw for both bands from the current `scene`, score and plot each.

    Returns one stats dict per band, to be recorded in the ASCII scores file.
    """
    results = []
    for band in ("910", "1100"):
        # rho=0.5: LUT surface-reflectance node the model is fitted on
        pw = retrieve(lut, scene, band, rho=0.5, interp_method="ols")  # (simulation_config, spectrum_type), g/cm²
        results.append(score_and_plot(pw, label, band, instrument))
    return results




if __name__=='__main__':

  # LUT_PATH = os.environ.get("APDA_LUT_PATH", "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4/lut_get_h2o.nc")
  # LUT_PATH = os.environ.get("APDA_LUT_PATH", "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4_opac_desert/lut_get_h2o.nc")
  LUT_PATH = os.environ.get("APDA_LUT_PATH", "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4_opac_cont_avg/lut_get_h2o.nc")

  path_to_noise_def = "/mnt/ceph/proj/hyperspectral/hyps_wv_snr/Water_vapour_study_input_snr.nc"

  noise_def = xr.open_dataset(path_to_noise_def)

  log.set_lvl(log.lvl.WARNING)  # apda logs every fit / iteration at debug level

  # --- Inputs (shared across instruments) ----------------------------------------
  lut = APDALUT(LUT_PATH)
  lut.validate()

  scores_file = "images/apda_wv_scores.txt"
  os.makedirs("images", exist_ok=True)
  header = ["instrument", "noise_model", "band_nm",
            "median_rel_err", "pearson_r", "spearman_rho",
            "mse", "rmse", "mae", "residual_mean", "residual_std"]
  all_rows = []  # list of dicts, one per (instrument, noise model, band)

  for instrument in ["perfect", "spectral_shift", "target_standard", "threshold_desert"]:

    print(f"=== instrument: {instrument} ===")

    if instrument == "perfect":
      TOA_PATH = os.environ.get("APDA_TOA_PATH", "/mnt/ceph/proj/hyperspectral/hygeos_data_corathyp_sub_perfect_FT4.nc")
    else:
      TOA_PATH = os.environ.get("APDA_TOA_PATH", "/mnt/ceph/proj/hyperspectral/hygeos_data_corathyp_sub_spectral_shift_FT4.nc")

    hyps = xr.open_dataset(TOA_PATH)

    # truth: the water vapour each config was simulated with, kg/m² → g/cm²
    wv_true = hyps["modtran_water_vapor"] * 0.1  # (simulation_config,)

    if instrument=="target_standard":
        hyps["toa_output"].values = hyps["toa_output"].values * (1.0+hyps["instr_interband_calib_one_percent_standard"].values[None, None, :])
        hyps["toa_output"].values = hyps["toa_output"].values * 1.03
    elif instrument=="threshold_desert":
        hyps["toa_output"].values = hyps["toa_output"].values * (1.0+hyps["instr_interband_calib_two_percent_hyper_nominal_2"].values[None, None, :])
        hyps["toa_output"].values = hyps["toa_output"].values * 1.05

    # Convert radiance → reflectance: rho = rad * pi / (cos(sza) * sun_irrad).
    # toa_output: (config, surface, ch); cos_sza: (config,1,1); sun_irrad: (ch,)
    # -> broadcast over the 3-D array.
    cos_sza = np.cos(np.radians(hyps["modtran_sun_zenith"].values))[:, None, None]  # (config, 1, 1)
    rho_toa =  hyps["toa_output"] * np.pi / (cos_sza * hyps.sun_irrad.values[None, None, :])

    scene = xr.Dataset({
        # TOA reflectance, 3-D array of 216 × 10 × 184 = 2160 spectra:
        #   simulation_config (216): MODTRAN runs, 18 geometries × 3 WV × 4 repeats
        #   spectrum_type     (10):  the same run over 10 surfaces (snow, soils, ...)
        #   wavelength        (184): spectral bands, µm

        "rho_toa": rho_toa.rename(toa_lambda0="wavelength"),

        # Geometry, 1-D arrays of 216 values (one per run). The 10 surfaces of a
        # run share its angles, so there is no spectrum_type dim: apda broadcasts.
        "sza": hyps["modtran_sun_zenith"],
        "vza": hyps["modtran_view_zenith"],
        "saa": hyps["modtran_sun_azimuth"],
        "vaa": hyps["modtran_view_azimuth"],
        "aot": hyps["modtran_aot"],
    })

    # --- Noise -------------------------------------------------------------------
    # The TOA wavelengths are a subset of the noise model's grid (noise_def.lambda0):
    # each toa_lambda0 falls in the same 10 nm bin as exactly one noise-def channel.
    # Map each TOA channel to its noise-def index so we can pick a, b directly
    # (no interpolation needed).
    toa_lam = hyps["lambda0"].values  # (n_toa_ch,) µm
    nd_lam = noise_def.lambda0.values  # (n_nd_ch,) µm
    noise_idx = np.searchsorted(np.round(nd_lam, 2), np.round(toa_lam, 2))
    assert (noise_idx < len(nd_lam)).all() and (np.round(nd_lam[noise_idx], 2) == np.round(toa_lam, 2)).all(), \
        "toa_lambda0 is not a subset of the noise-def lambda0 grid"

    # --- Case 1: no added noise (baseline) ------------------------------------------
    all_rows += run_retrievals("noise_free", instrument)

    # --- Case 2: with added noise, per SNR model -------------------------------------
    for snr_model_name in noise_def.snr_model_name.values:

        if snr_model_name not in ["SNR_atm_80", "SNR_atm_05"]:
            continue

        # Add channel-based noise to every TOA radiance spectrum (toa_output), using
        # the a, b coefficients of this SNR model (picked per channel from the noise grid).
        noisy_rad = add_model_noise(hyps["toa_output"].values, snr_model_name)  # (config, surface, ch)

        # Convert noisy radiance → reflectance: rho = rad * pi / (cos(sza) * sun_irrad).
        # noisy_rad: (config, surface, ch); cos_sza: (config,1,1); sun_irrad: (ch,)
        # -> broadcast over the 3-D array.
        cos_sza = np.cos(np.radians(scene["sza"].values))[:, None, None]  # (config, 1, 1)
        rho_noisy = noisy_rad * np.pi / (cos_sza * hyps.sun_irrad.values[None, None, :])

        # --- Example spectrum: noise-free vs noisy reflectance, 800-1300 nm ------
        cfg, srf = 0, 0
        sel = (toa_lam * 1e3 >= 800) & (toa_lam * 1e3 <= 1300)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(toa_lam[sel] * 1e3, rho_toa.values[cfg, srf, sel],
                drawstyle="steps-mid", color="tab:blue", lw=1.5, label="noise-free")
        ax.plot(toa_lam[sel] * 1e3, rho_noisy[cfg, srf, sel],
                drawstyle="steps-mid", color="tab:red", lw=0.8, alpha=0.7, label="noisy")
        ax.set_xlabel(r"$\lambda_0$ (nm)")
        ax.set_ylabel("TOA reflectance (-)")
        ax.set_title(f"{snr_model_name} — spectrum (config {cfg}, surface {srf}), 800-1300 nm")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out = f"images/{instrument}_noisy_spectrum_{snr_model_name}.png"
        os.makedirs("images", exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"{snr_model_name}: example spectrum (reflectance) -> {out}")

        # --- Example spectrum: noise-free vs noisy radiance, 800-1300 nm --------
        rad_clean = hyps["toa_output"].values[cfg, srf, sel]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(toa_lam[sel] * 1e3, rad_clean,
                drawstyle="steps-mid", color="tab:blue", lw=1.5, label="noise-free")
        ax.plot(toa_lam[sel] * 1e3, noisy_rad[cfg, srf, sel],
                drawstyle="steps-mid", color="tab:red", lw=0.8, alpha=0.7, label="noisy")
        ax.set_xlabel(r"$\lambda_0$ (nm)")
        ax.set_ylabel("TOA radiance (W m$^{-2}$ sr$^{-1}$ µm$^{-1}$)")
        ax.set_title(f"{snr_model_name} — radiance (config {cfg}, surface {srf}), 800-1300 nm")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out = f"images/{instrument}_noisy_radiance_{snr_model_name}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"{snr_model_name}: example spectrum (radiance) -> {out}")

        # (dims, data) form: add_model_noise returns a plain ndarray.
        scene["rho_toa"] = (scene["rho_toa"].dims, rho_noisy)

        all_rows += run_retrievals(snr_model_name, instrument)

  # --- Write the statistical scores to an ASCII file (aligned columns) ----------------
  def fmt(col, v):
      return f"{v:.6g}" if isinstance(v, float) else str(v)

  cells = [[fmt(c, row[c]) for c in header] for row in all_rows]
  widths = [max(len(header[i]), *(len(r[i]) for r in cells)) for i in range(len(header))]

  with open(scores_file, "w") as f:
      f.write("  ".join(h.rjust(w) for h, w in zip(header, widths)) + "\n")
      f.write("  ".join("-" * w for w in widths) + "\n")
      for r in cells:
          f.write("  ".join(v.rjust(w) for v, w in zip(r, widths)) + "\n")
  print(f"scores -> {scores_file}")