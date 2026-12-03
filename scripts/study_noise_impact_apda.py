"""Minimal APDA water-vapour retrieval demo, on the HYPS simulated dataset.

Two inputs:
- the LUT: radiative-transfer table used by the algorithm (all WV values),
- the HYPS file: MODTRAN-simulated TOA spectra, each simulated with a known
  water vapour. That known value is the truth we score against; a real
  image has no truth.

Scoring:
- one noise-free baseline retrieval,
- then n-draws (default 50) independent noise realizations: for every draw,
  fresh Gaussian noise is added to all 2160 TOA spectra (216 configs ×
  10 surfaces) and pw is re-retrieved. Statistics are aggregated over the
  full Monte-Carlo ensemble (global metrics + per-draw spread).

Run:  pixi run python scripts/study_noise_impact_apda.py [--n-draws 50] [--seed 0]
Data: $APDA_LUT_PATH / $APDA_TOA_PATH (defaults: the HYPS files on /mnt/ceph).
"""

import argparse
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
def score_and_plot(pw, label, band, instrument, wv_true, aer=None, srf=None):
    """Score a single retrieval against truth and save the scatter + residual plots.

    `label` is used in titles/filenames (e.g. "noise_free" or an SNR model name).
    `instrument` is folded into every figure filename. When `aer`/`srf` are
    given, per-aerosol-type and per-surface-type rows are appended to the
    returned stats dict under the `"groups"` key.
    """
    # --- Scoring: truth is per config, broadcast over the 10 surfaces --------
    p = pw.values.ravel()
    t = np.broadcast_to(wv_true.values[:, None], pw.shape).ravel()

    residual = p - t
    ok = np.isfinite(residual)          # diverged fits -> excluded, reported via nan_frac
    rel_err = abs(pw - wv_true) / wv_true
    med_rel = float(np.nanmedian(rel_err.values))
    med_str = f"{med_rel:.1%}" if np.isfinite(med_rel) else "n/a (all diverged)"
    print(f"{label} {band} nm: median relative error {med_str}"
          + (f"  ({100 * float(np.mean(~ok)):.2f} % diverged)" if not ok.all() else ""))

    # correlations on the finite pairs only
    pf, tf = p[ok], t[ok]
    r = float(pearsonr(pf, tf)[0]) if (ok.sum() > 2 and np.std(pf) > 0) else float("nan")
    rho_s = float(spearmanr(pf, tf)[0]) if (ok.sum() > 2 and np.std(pf) > 0) else float("nan")
    mse = float(np.nanmean(residual ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.nanmean(np.abs(residual)))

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
    ax2.hist(residual[ok], bins=40, color="steelblue", edgecolor="white", alpha=0.85)
    mu = float(np.nanmean(residual))
    sd = float(np.nanstd(residual))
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
        "n_draws": 1,
        "nan_frac": float(np.mean(~ok)),
        "median_rel_err": float(np.nanmedian(rel_err.values)),
        "pearson_r": r,
        "spearman_rho": rho_s,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "residual_mean": mu,
        "residual_std": sd,
        # no Monte-Carlo spread for the deterministic baseline:
        "residual_p01": np.nan, "residual_p99": np.nan,
        "pearson_r_std_per_draw": np.nan, "rmse_mean_per_draw": np.nan,
        "rmse_std_per_draw": np.nan, "mae_std_per_draw": np.nan,
    }
    if aer is not None and srf is not None:
        stats["groups"] = _group_rows(pw.values, wv_true.values, aer, srf,
                                      instrument, label, band, 1)
    return stats

# --- Monte-Carlo scoring ---------------------------------------------------------
def score_mc_and_plot(pw_mc, label, band, instrument, wv_true, aer=None, srf=None):
    """Score the full Monte-Carlo ensemble of retrievals and plot the per-draw spread.

    `pw_mc` has shape (n_draws, config, surface), one slice per independent noise draw
    over all scenes. Global metrics are computed over every (draw, scene) pair; the
    per-draw statistics quantify how much each individual noise realization moves the
    retrieval. When `aer`/`srf` are given, per-aerosol-type and per-surface-type rows
    are appended under the `"groups"` key (NaN-tolerant). Returns one stats dict per
    call, for the ASCII scores file.
    """
    pw = np.asarray(pw_mc)
    n_draws = pw.shape[0]

    # truth: (config,) broadcast to a single (1, config, surface) slice, then to all draws
    t = np.broadcast_to(wv_true.values[:, None], pw.shape[1:])[None, ...]  # (1, cfg, srf)
    t = np.broadcast_to(t, pw.shape)                                      # (n_draws, cfg, srf)

    resid_d = pw - t                                                       # (n_draws, cfg, srf)
    residual = resid_d.ravel()                                             # (n_draws*cfg*srf,)
    p = pw.ravel()

    # --- Global metrics over the full ensemble (NaN-tolerant) ----------------
    ok = np.isfinite(resid_d)
    okf = ok.ravel()
    rel_err = np.abs(resid_d) / t
    pf, tf = p[okf], t.ravel()[okf]
    r = float(pearsonr(pf, tf)[0]) if (ok.sum() > 2 and np.std(pf) > 0) else float("nan")
    rho_s = float(spearmanr(pf, tf)[0]) if (ok.sum() > 2 and np.std(pf) > 0) else float("nan")
    mse = float(np.nanmean(resid_d ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.nanmean(np.abs(resid_d)))
    med_rel = float(np.nanmedian(rel_err))
    med_str = f"{med_rel:.1%}" if np.isfinite(med_rel) else "n/a (all diverged)"
    print(f"{label} {band} nm (MC, {n_draws} draws): median relative error {med_str}"
          + (f"  ({100 * float(np.mean(~ok)):.2f} % diverged)" if not ok.all() else ""))

    # --- Per-draw metrics: (draw, config, surface) -> (draw,) -----------------
    rmse_d = np.sqrt(np.nanmean(resid_d ** 2, axis=(1, 2)))
    mae_d = np.nanmean(np.abs(resid_d), axis=(1, 2))
    # truth is identical for every draw; ravel of the broadcast view `t` would
    # span all draws (n_draws * n_scenes), so build a single-draw vector:
    t0 = np.broadcast_to(wv_true.values[:, None], pw.shape[1:]).ravel()  # (n_scenes,)
    r_d = []
    for i in range(n_draws):
        pi = pw[i].ravel()
        m = np.isfinite(pi) & np.isfinite(t0)
        if m.sum() > 2 and np.std(pi[m]) > 0:
            r_d.append(pearsonr(pi[m], t0[m])[0])
        else:
            r_d.append(float("nan"))
    r_d = np.array(r_d)

    # --- Global residual stats (NaN-tolerant) ----------------------------------
    mu = float(np.nanmean(residual))
    sd = float(np.nanstd(residual))
    p1, p50, p99 = (float(np.nanpercentile(residual, q)) for q in (1, 50, 99))

    # --- Plot: boxplot of per-draw residuals + global residual histogram ------
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [2, 3]})
    # matplotlib's boxplot ignores NaN entries in each draw automatically
    ax.boxplot([pw_mc[i].ravel() - t0 for i in range(n_draws)],
               showfliers=False, widths=0.65, patch_artist=True,
               boxprops=dict(facecolor="steelblue", alpha=0.6))
    ax.axhline(0.0, color="k", ls="--", lw=1)
    ax.set_xlabel(f"Monte-Carlo draw (independent noise realization, n = {n_draws})")
    ax.set_ylabel("residual  pw − wv_true (g/cm²)")
    ax.set_title(f"Per-draw residuals — {label}, {band} nm")
    ax.grid(alpha=0.3, axis="y")

    n_bins = 80
    ax2.hist(residual[ok.ravel()], bins=n_bins, color="steelblue", edgecolor="white", alpha=0.85)
    ax2.axvline(0.0, color="k", ls="--", lw=1)
    ax2.axvline(mu, color="red", ls="-", lw=1, label=f"mean = {mu:+.4f}")
    ax2.set_xlabel("residual  pw − wv_true (g/cm²), all draws × all scenes")
    ax2.set_ylabel("count")
    ax2.set_title(f"Residuals — {label}, {band} nm")
    stats_txt = (f"global MSE   = {mse:.3e} g²/cm⁴\n"
                 f"global RMSE  = {rmse:.4f} g/cm²\n"
                 f"global MAE   = {mae:.4f} g/cm²\n"
                 f"Pearson r    = {r:.4f}\n"
                 f"resid mean   = {mu:+.4f}\n"
                 f"resid std    = {sd:.4f}\n"
                 f"p1 / p50 / p99 = {p1:+.3f} / {p50:+.3f} / {p99:+.3f}")
    ax2.text(0.98, 0.97, stats_txt, transform=ax2.transAxes, ha="right", va="top",
             fontsize=10, family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.8))
    fig.tight_layout()
    out = f"images/{instrument}_pw_mc_{label}_{band}.png"
    os.makedirs("images", exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"{label} {band} nm (MC): r={r:.4f}, MSE={mse:.3e}, RMSE={rmse:.4f}, "
          f"MAE={mae:.4f}  -> {out}")

    stats = {
        "instrument": instrument,
        "noise_model": label,
        "band_nm": band,
        "n_draws": n_draws,
        "nan_frac": float(np.mean(~ok)),
        "median_rel_err": float(np.nanmedian(rel_err)),
        "pearson_r": r,
        "spearman_rho": rho_s,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "residual_mean": mu,
        "residual_std": sd,
        "residual_p01": p1,
        "residual_p99": p99,
        "pearson_r_std_per_draw": float(r_d.std()),
        "rmse_mean_per_draw": float(rmse_d.mean()),
        "rmse_std_per_draw": float(rmse_d.std()),
        "mae_std_per_draw": float(mae_d.std()),
    }
    if aer is not None and srf is not None:
        stats["groups"] = _group_rows(pw, wv_true.values, aer, srf,
                                      instrument, label, band, n_draws)
    return stats


def _group_rows(pw, t0, aer, srf, instrument, model, band, n_draws):
    """Per-aerosol-type and per-surface-type score rows.

    `pw` has shape (..., config, surface); `t0` is the (config,) truth; `aer`
    a (config,) list of aerosol-type strings; `srf` a (surface,) list of
    surface-type strings. NaN-tolerant: diverged scenes are reported via
    `nan_frac` instead of poisoning the group metrics. Works for a single
    retrieval (2-D) and a Monte-Carlo stack (3-D, draws flattened in).
    """
    pw = np.asarray(pw, dtype=float)
    cfg_n = pw.shape[-2]
    shape = [1] * pw.ndim
    shape[-2] = cfg_n
    t = np.broadcast_to(np.asarray(t0, dtype=float).reshape(shape), pw.shape)
    resid = pw - t
    rel = np.abs(resid) / t  # wv_true > 0 for every config here

    rows = []

    def emit(gtype, gname, r, l):
        n = int(r.size)
        ok = np.isfinite(r)
        rows.append({
            "instrument": instrument, "noise_model": model, "band_nm": band,
            "n_draws": n_draws, "group_type": gtype, "group": gname,
            "n_scenes": n, "nan_frac": float(np.mean(~ok)) if n else np.nan,
            "median_rel_err": float(np.nanmedian(l[ok])) if ok.any() else np.nan,
            "rmse": float(np.sqrt(np.nanmean(r ** 2))) if ok.any() else np.nan,
            "mae": float(np.nanmean(np.abs(r))) if ok.any() else np.nan,
            "bias": float(np.nanmean(r)) if ok.any() else np.nan,
        })

    for a in sorted(set(aer)):
        m = np.array([v == a for v in aer])          # (config,) boolean
        emit("aerosol", a, resid[..., m, :].ravel(), rel[..., m, :].ravel())
    for j, s in enumerate(srf):
        emit("surface", s, resid[..., :, j].ravel(), rel[..., :, j].ravel())
    return rows


def example_spectrum_plot(instrument, label, toa_lam, rho_clean, rho_noisy,
                          rad_clean, rad_noisy, sel, cfg=0, srf=0):
    """Save the noise-free vs noisy reflectance and radiance spectrum figures."""
    for kind, (clean, noisy, ylab, unit) in {
        "reflectance": (rho_clean, rho_noisy, "TOA reflectance (-)", ""),
        "radiance": (rad_clean, rad_noisy,
                     "TOA radiance (W m$^{-2}$ sr$^{-1}$ µm$^{-1}$)", ""),
    }.items():
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(toa_lam[sel] * 1e3, clean[cfg, srf, sel],
                drawstyle="steps-mid", color="tab:blue", lw=1.5, label="noise-free")
        ax.plot(toa_lam[sel] * 1e3, noisy[cfg, srf, sel],
                drawstyle="steps-mid", color="tab:red", lw=0.8, alpha=0.7, label="noisy")
        ax.set_xlabel(r"$\lambda_0$ (nm)")
        ax.set_ylabel(ylab)
        ax.set_title(f"{label} — {kind} (config {cfg}, surface {srf}), 800-1300 nm")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out = f"images/{instrument}_noisy_{kind}_{label}.png"
        os.makedirs("images", exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"{label}: example spectrum ({kind}) -> {out}")


# --- Retrieval -----------------------------------------------------------------
def run_retrievals(label, instrument, wv_true, aer=None, srf=None):
    """Retrieve pw for both bands from the current `scene` (noise-free baseline),
    score and plot each. Returns one stats dict per band, for the ASCII file.

    (The Monte-Carlo case is driven directly in `__main__`: one retrieval per
    noise draw over all 2160 scenes, scored with :func:`score_mc_and_plot`.)
    """
    results = []
    for band in ("910", "1100"):
        # rho=0.5: LUT surface-reflectance node the model is fitted on
        pw = retrieve(lut, scene, band, rho=0.5, interp_method="ols")  # (config, surface), g/cm²
        results.append(score_and_plot(pw, label, band, instrument, wv_true, aer=aer, srf=srf))
    return results




if __name__=='__main__':

  parser = argparse.ArgumentParser(description="APDA WV retrieval — noise impact study (Monte-Carlo)")
  parser.add_argument("--n-draws", type=int, default=50,
                      help="independent noise draws per SNR model (default: 50)")
  parser.add_argument("--seed", type=int, default=None,
                      help="seed for the noise RNG (default: unseeded)")
  args = parser.parse_args()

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
  header = ["instrument", "noise_model", "band_nm", "n_draws", "nan_frac",
            "median_rel_err", "pearson_r", "spearman_rho",
            "mse", "rmse", "mae", "residual_mean", "residual_std",
            "residual_p01", "residual_p99",
            "pearson_r_std_per_draw", "rmse_mean_per_draw", "rmse_std_per_draw",
            "mae_std_per_draw"]
  all_rows = []  # list of dicts, one per (instrument, noise model, band)

  for instrument in ["perfect", "spectral_shift", "target_standard", "threshold_desert"]:

    print(f"=== instrument: {instrument} ===")

    if instrument == "perfect":
      TOA_PATH = os.environ.get("APDA_TOA_PATH", "/mnt/ceph/proj/hyperspectral/hygeos_data_corathyp_sub_perfect_FT4.nc")
    else:
      TOA_PATH = os.environ.get("APDA_TOA_PATH", "/mnt/ceph/proj/hyperspectral/hygeos_data_corathyp_sub_spectral_shift_FT4.nc")

    hyps = xr.open_dataset(TOA_PATH)

    # Scene grouping: each of the 216 configs carries one aerosol type, and each
    # config is repeated over the 10 surface types. Used for per-group scoring.
    aer = [str(v) for v in hyps.modtran_aerosol_type.values]            # (config,)
    srf = [v.decode() if isinstance(v, bytes) else str(v) for v in hyps.spectrum_type.values]  # (surface,)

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

    # --- Case 1: no added noise (baseline, single deterministic retrieval) --------
    all_rows += run_retrievals("noise_free", instrument, wv_true, aer=aer, srf=srf)

    # Independent noise realizations for every (instrument, model) pair: one
    # SeedSequence per instrument, one child stream per SNR model. Without this,
    # the same draw sequence is replayed for each model and the rows that share
    # identical a/b coefficients (the 910 band here) come out bit-identical.
    ss = np.random.SeedSequence(args.seed)
    n_models = int(noise_def.snr_model_name.size)

    # --- Case 2: with added noise, per SNR model -------------------------------------
    for model_idx, snr_model_name in enumerate(noise_def.snr_model_name.values):

        if snr_model_name not in ["SNR_atm_80", "SNR_atm_05"]:
            continue

        # --- Monte-Carlo: n_draws independent noise realizations over ALL scenes --
        # Each draw adds fresh Gaussian noise (sigma per channel from the a, b
        # coefficients of this SNR model) to all 2160 TOA spectra; pw is then
        # re-retrieved on every draw. The stack has shape (draw, config, surface)
        # so the ensemble statistics span 50 × 2160 = 108 000 retrievals per band.
        rng = np.random.default_rng(ss.spawn(n_models)[model_idx])
        pw_mc = {band: [] for band in ("910", "1100")}

        cos_sza = np.cos(np.radians(scene["sza"].values))[:, None, None]  # (config, 1, 1)
        rad_clean = hyps["toa_output"].values  # (config, surface, ch)
        sel = (toa_lam * 1e3 >= 800) & (toa_lam * 1e3 <= 1300)

        a_ch = noise_def.a.sel(snr_model_name=snr_model_name).values[noise_idx]  # (n_toa_ch,)
        b_ch = noise_def.b.sel(snr_model_name=snr_model_name).values[noise_idx]  # (n_toa_ch,)

        # Geometry is identical across draws, so each draw is an independent
        # single-scene retrieval over all 2160 spectra; the scene stays 3-D and
        # only rho_toa changes from draw to draw.
        for draw in range(args.n_draws):
            noisy_rad = add_noise(rad_clean, a_ch, b_ch, rng=rng)  # (config, surface, ch)
            # Convert noisy radiance → reflectance: rho = rad * pi / (cos(sza) * sun_irrad).
            rho_noisy = noisy_rad * np.pi / (cos_sza * hyps.sun_irrad.values[None, None, :])
            scene["rho_toa"] = (scene["rho_toa"].dims, rho_noisy)
            for band in ("910", "1100"):
                pw_mc[band].append(retrieve(lut, scene, band, rho=0.5, interp_method="ols").values)
            print(f"{snr_model_name} draw {draw + 1}/{args.n_draws} done ({instrument})")

        # --- Example spectrum: last draw, noise-free vs noisy, 800-1300 nm --------
        example_spectrum_plot(instrument, snr_model_name, toa_lam,
                              rho_toa.values, rho_noisy,
                              rad_clean, noisy_rad, sel)

        for band in ("910", "1100"):
            pw_mc_arr = np.stack(pw_mc[band], axis=0)  # (draw, config, surface), g/cm²
            all_rows.append(score_mc_and_plot(pw_mc_arr, snr_model_name, band, instrument, wv_true, aer=aer, srf=srf))

  # --- Write the statistical scores to an ASCII file (aligned columns) ----------------
  def fmt(col, v):
      if isinstance(v, (float, np.floating)):
          return f"{float(v):.6g}"
      return str(v)

  def write_table(path, header, rows):
      cells = [[fmt(c, row[c]) for c in header] for row in rows]
      widths = [max(len(header[i]), *(len(r[i]) for r in cells)) for i in range(len(header))]
      with open(path, "w") as f:
          f.write("  ".join(h.rjust(w) for h, w in zip(header, widths)) + "\n")
          f.write("  ".join("-" * w for w in widths) + "\n")
          for r in cells:
              f.write("  ".join(v.rjust(w) for v, w in zip(r, widths)) + "\n")

  write_table(scores_file, header, all_rows)
  print(f"scores -> {scores_file}")

  # --- Per-group rows (aerosol type / surface type), one block per case ----------
  group_header = ["instrument", "noise_model", "band_nm", "group_type", "group",
                  "n_scenes", "nan_frac", "median_rel_err", "rmse", "mae", "bias"]
  group_rows = [g for row in all_rows for g in row.get("groups", [])]
  group_file = "images/apda_wv_scores_groups.txt"
  write_table(group_file, group_header, group_rows)
  print(f"group scores -> {group_file} ({len(group_rows)} rows)")