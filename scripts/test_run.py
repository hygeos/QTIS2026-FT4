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

# LUT_PATH = os.environ.get("APDA_LUT_PATH", "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4/lut_get_h2o.nc")
LUT_PATH = os.environ.get("APDA_LUT_PATH", "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4_opac_desert/lut_get_h2o.nc")
# LUT_PATH = os.environ.get("APDA_LUT_PATH", "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4_opac_cont_avg/lut_get_h2o.nc")


# TOA_PATH = os.environ.get("APDA_TOA_PATH", "/mnt/ceph/proj/hyperspectral/hygeos_data_corathyp_sub_FT4.nc")
TOA_PATH = os.environ.get("APDA_TOA_PATH", "/mnt/ceph/proj/hyperspectral/hygeos_data_corathyp_sub_FT4_DESERTaerONLY.nc")

log.set_lvl(log.lvl.WARNING)  # apda logs every fit / iteration at debug level

# --- Inputs ------------------------------------------------------------------
lut = APDALUT(LUT_PATH)
lut.validate()

hyps = xr.open_dataset(TOA_PATH)
scene = xr.Dataset({
    # TOA reflectance, 3-D array of 216 × 10 × 184 = 2160 spectra:
    #   simulation_config (216): MODTRAN runs, 18 geometries × 3 WV × 4 repeats
    #   spectrum_type     (10):  the same run over 10 surfaces (snow, soils, ...)
    #   wavelength        (184): spectral bands, µm
    "rho_toa": hyps["toa_reflectance"].rename(toa_lambda0="wavelength"),
    # Geometry, 1-D arrays of 216 values (one per run). The 10 surfaces of a
    # run share its angles, so there is no spectrum_type dim: apda broadcasts.
    "sza": hyps["modtran_sun_zenith"],
    "vza": hyps["modtran_view_zenith"],
    "saa": hyps["modtran_sun_azimuth"],
    "vaa": hyps["modtran_view_azimuth"],
    "aot": hyps["modtran_aot"],
})
# truth: the water vapour each config was simulated with, kg/m² → g/cm²
wv_true = hyps["modtran_water_vapor"] * 0.1  # (simulation_config,)

# --- Retrieval ---------------------------------------------------------------
for band in ("910", "1100"):
    # rho=0.5: LUT surface-reflectance node the model is fitted on
    pw = retrieve(lut, scene, band, rho=0.5, interp_method="ols")  # (simulation_config, spectrum_type), g/cm²

    # --- Scoring: truth is per config, broadcast over the 10 surfaces --------
    rel_err = abs(pw - wv_true) / wv_true
    print(f"{band} nm: median relative error {float(rel_err.median()):.1%}")

    # --- Scatter plot pw vs wv_true + stats ----------------------------------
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
    ax.set_title(f"APDA {band} nm — pw vs wv_true")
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
    out = f"images/pw_vs_wv_true_{band}.png"
    os.makedirs("images", exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"{band} nm: r={r:.4f}, MSE={mse:.3e}, RMSE={rmse:.4f}, MAE={mae:.4f}  -> {out}")