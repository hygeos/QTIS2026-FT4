import xarray as xr
import numpy as np
import matplotlib.pyplot as plt


def noise_sigma(a, b, L):
    return np.sqrt(a+b*L)


def add_noise(L, a, b, rng=None):
    """Add random noise to a luminance `L`.

    The noise is drawn from a normal distribution (zero mean), with the
    standard deviation computed per channel as ``noise_sigma(a, b, L)``.

    Parameters
    ----------
    L : array_like
        Luminance values, shape ``(…, n_channels)`` where the last axis is
        the spectral channel axis.
    a, b : array_like
        Noise model coefficients, shape ``(n_channels,)``, one value per
        spectral channel.
    rng : numpy.random.Generator, optional
        Random number generator used for the draw. A default one is created
        if not provided (seed it for reproducible results).

    Returns
    -------
    np.ndarray
        The noisy luminance, same shape as ``L``.
    """
    L = np.asarray(L)
    sigma = noise_sigma(a, b, L)  # broadcast over channels
    if rng is None:
        rng = np.random.default_rng()
    return L + rng.normal(0.0, sigma, size=L.shape)


def contiguous_bands(mask, x):
    """Yield (x0, x1) spans of contiguous True regions, bounded by midpoints of the edges."""
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j+1]:
                j += 1
            x0 = (x[i-1] + x[i]) / 2 if i > 0 else x[0]
            x1 = (x[j] + x[j+1]) / 2 if j + 1 < n else x[-1]
            yield x0, x1
            i = j + 1
        else:
            i += 1


if __name__=='__main__':

    path_to_noise_def = "/mnt/ceph/proj/hyperspectral/hyps_wv_snr/Water_vapour_study_input_snr.nc"

    noise_def = xr.open_dataset(path_to_noise_def)

    L = noise_def.rad_ref.values
    lam = noise_def.lambda0.values
    in_abs = noise_def.is_in_atmospheric_absorption.values

    n_models = len(noise_def.snr_model_name)
    cmap = plt.get_cmap('viridis')

    fig, ax = plt.subplots(figsize=(12, 6))
    for x0, x1 in contiguous_bands(in_abs, lam * 1e3):
        ax.axvspan(x0, x1, color='tab:red', alpha=0.08)

    for i, snr_model_name in enumerate(noise_def.snr_model_name.values):
        a = noise_def.a.sel(snr_model_name=snr_model_name).values
        b = noise_def.b.sel(snr_model_name=snr_model_name).values
        sigma = noise_sigma(a, b, L)
        snr = L / sigma  # rad_ref / noise_sigma
        color = cmap(i / max(n_models - 1, 1))
        ax.plot(lam * 1e3, snr, lw=1.2, color=color, label=snr_model_name,
                drawstyle='steps-mid')

    ax.set_xlabel(r'$\lambda_0$ (nm)')
    ax.set_ylabel(r'$rad_{ref} / \sigma_{noise}$ (-)')
    ax.set_title('rad_ref / noise_sigma — all snr_model_names')
    ax.grid(alpha=0.3)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()

    out = "rad_ref_over_noise_sigma_all_models.png"
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print(f"saved: {out}")

    # --- rad_ref with added noise (SNR_atm_05 vs SNR_atm_80), 800-1300 nm ---
    lam_nm = lam * 1e3
    sel = (lam_nm >= 800) & (lam_nm <= 1300)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for ax, snr_model_name in zip(axes, ['SNR_atm_05', 'SNR_atm_80']):
        a = noise_def.a.sel(snr_model_name=snr_model_name).values[sel]
        b = noise_def.b.sel(snr_model_name=snr_model_name).values[sel]
        L_sel = L[sel]
        L_noisy = add_noise(L_sel, a, b,)

        ax.plot(lam_nm[sel], L_sel, lw=1.5, color='tab:blue', label='rad_ref',
                drawstyle='steps-mid')
        ax.plot(lam_nm[sel], L_noisy, lw=0.5, alpha=0.6, color='tab:red',
                label='rad_ref + noise', drawstyle='steps-mid')
        # ax.set_yscale('log')
        ax.set_ylabel(r'$rad_{ref}$ (W m$^{-2}$ sr$^{-1}$ µm$^{-1}$)')
        ax.set_title(snr_model_name)
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)

    axes[-1].set_xlabel(r'$\lambda_0$ (nm)')
    fig.suptitle('rad_ref with added noise — 800 to 1300 nm', y=1.02)
    fig.tight_layout()

    out = "rad_ref_with_noise_800_1300.png"
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print(f"saved: {out}")

