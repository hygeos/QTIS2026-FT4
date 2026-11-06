import xarray as xr
import os
import matplotlib
matplotlib.rcParams.update({'font.size': 15})
import matplotlib.pyplot as plt

import numpy as np

from apda.bands import CURATED_BANDS

def find_nearest(array, value):
   array = np.asarray(array)
   idx = (np.abs(array - value)).argmin()
   return idx

if __name__=='__main__':
    
    # LUT_PATH = os.environ.get("APDA_LUT_PATH", "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4/lut_get_h2o.nc")
    # LUT_PATH = os.environ.get("APDA_LUT_PATH", "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4_opac_desert/lut_get_h2o.nc")
    LUT_PATH = os.environ.get("APDA_LUT_PATH", "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4_opac_cont_avg/lut_get_h2o.nc")

    ds_get_h2o_artdeco  = xr.open_dataset(LUT_PATH)
    print(ds_get_h2o_artdeco)

    isza=0
    ivza=0
    iraa=0
    iaot=0

    # Full geometry index set; only the dims actually present on a variable
    # are applied (direct_trans_down has sza/aot only; rho_atm has all four).
    sel = {"sza": isza, "vza": ivza, "raa": iraa, "aot": iaot}

    def plot_var(var):
        varr = ds_get_h2o_artdeco[var]
        idx = {d: i for d, i in sel.items() if d in varr.dims}
        data = varr.isel(**idx)
        wl = data["wavelength"].values
        wv_vals = data["WV"].values
        cmap = plt.get_cmap("viridis")
        fig, ax = plt.subplots(figsize=(10, 7))
        wv_handles = []
        for i_wv, wv in enumerate(wv_vals):
            color = cmap(i_wv / max(len(wv_vals) - 1, 1))
            ln, = ax.plot(wl, data.isel(WV=i_wv).values, color=color, lw=1.2)
            wv_handles.append((ln, f"WV={wv:.3f}"))
        parts = [f"{d}={ds_get_h2o_artdeco[d].values[i]:g}" for d, i in idx.items()]
        ax.set_xlabel("wavelength (µm)")
        ax.set_ylabel(var)
        ax.set_title(f"{var} vs wavelength — {', '.join(parts)}\n"
                     f"(all WV; isza={isza}, ivza={ivza}, iraa={iraa}, iaot={iaot})")

        # Mark CURATED_BANDS: measurement channels (solid) & reference (dashed).
        band_colors = {"910": "tab:red", "1100": "tab:blue"}
        for band, cs in CURATED_BANDS.items():
            c = band_colors.get(band, "black")
            for w in cs.meas:
                ax.axvline(w, color=c, ls="-", lw=1.0, alpha=0.5)
            for w in cs.ref:
                ax.axvline(w, color=c, ls="--", lw=1.0, alpha=0.5)
            # shade the measurement window and label the band once
            m0, m1 = min(cs.meas), max(cs.meas)
            ax.axvspan(m0, m1, color=c, alpha=0.08)
            ax.text((m0 + m1) / 2, 0.97, f"{band} nm", color=c,
                    ha="center", va="top", fontsize=10, weight="bold",
                    transform=ax.get_xaxis_transform())

        # Combine WV legend + band markers into one figure
        handles = [h for h, lbl in wv_handles]
        labels = [lbl for h, lbl in wv_handles]
        legend1 = ax.legend(handles, labels, title="WV (g/cm²)", fontsize=7,
                            ncol=3, loc="upper left")
        ax.add_artist(legend1)
        band_handles = [plt.Line2D([], [], color=band_colors[b], ls="-", lw=2,
                                   label=f"{b} meas") for b in CURATED_BANDS]
        band_handles += [plt.Line2D([], [], color=band_colors[b], ls="--", lw=2,
                                    label=f"{b} ref") for b in CURATED_BANDS]
        ax.legend(handles=band_handles, title="CURATED_BANDS", fontsize=8,
                  loc="upper right", ncol=2)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out = f"images/{var}.png"
        os.makedirs("images", exist_ok=True)
        fig.savefig(out, dpi=150)
        print(f"saved -> {out}")
        return fig

    plot_var("direct_trans_down")
    plot_var("rho_atm")
    plt.show()




