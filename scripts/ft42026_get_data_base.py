import xarray as xr
import numpy as np
import re
from pathlib import Path
import matplotlib
matplotlib.rcParams.update({'font.size': 13})
from matplotlib.pyplot import cm
import matplotlib.pyplot as plt


instr_list = ["perfect", "spectral_shift"]

for instrument in instr_list:

    ds_all           = xr.open_dataset("/mnt/ceph/proj/hyperspectral/hygeos_data_corathyp_full.nc")
    ds_all           = ds_all.assign_coords(actual_sim_config = ("simulation_config",ds_all.simulation_config.data))
    # print(ds_all)
    # print(ds_all.simulation_config.data)

    ds_sun_irrad = xr.open_dataset("/mnt/ceph/proj/hyperspectral/artdeco_data/e.nc")
    # print(ds_sun_irrad)

    print("instr_interband_calibration_type = ",np.unique(ds_all.instr_interband_calibration_type.values))
    print("instr_spectral_shift             = ",np.unique(ds_all.instr_spectral_shift.values))
    print("instr_snr_model_name             = ",np.unique(ds_all.instr_snr_model_name.values))
    print("instr_absolute_calibration_error = ",np.unique(ds_all.instr_absolute_calibration_error.values))

    if instrument == "perfect":
        good = (
            (ds_all.instr_interband_calibration_type == "no_error") &
            (ds_all.instr_snr_model_name             == "no_noise")             &
            (ds_all.instr_spectral_shift             == 0.0)                   &
            (ds_all.instr_absolute_calibration_error == 0.0)
        )
    elif instrument == "spectral_shift":
        good = (
            (ds_all.instr_interband_calibration_type == "no_error") &
            (ds_all.instr_snr_model_name             == "no_noise")             &
            (ds_all.instr_spectral_shift             == 0.001)                   &
            (ds_all.instr_absolute_calibration_error == 0.)
        )
 

    print(np.sum(good))
    # print(ds_all.simulation_config[good].data)

    ds_all                = ds_all.sel(simulation_config = ds_all.simulation_config[good])     
    # ds_all                = ds_all.assign_coords(select_sim_config = ("simulation_config",ds_all.simulation_config.data))
    # ds_all                = ds_all.assign_coords(simulation_config = ("simulation_config",ds_all.actual_sim_config.data))

    # print(ds_all)

    # print(ds_all.actual_sim_config.data)
    # print(result_isofit_all.actual_sim_config.data)
    # print(ds_all.simulation_config.data)
    # print(result_isofit_all.simulation_config.data)

    ds_all = ds_all.assign(sun_irrad=(["toa_lambda0"], ds_sun_irrad["__xarray_dataarray_variable__"].values))
    # print(ds_all.sun_irrad)

    # ds_reflectance = ds_all.assign(
    #     toa_reflectance=(
    #         ds_all.toa_output * np.pi / (np.cos(np.radians(ds_all.modtran_sun_zenith)) * ds_all.sun_irrad)
    #     )
    # )
    # print(ds_reflectance["toa_reflectance"])

    # ds_reflectance.to_netcdf("/mnt/ceph/proj/hyperspectral/hygeos_data_corathyp_sub_%s_FT4.nc"%instrument)
    ds_all.to_netcdf("/mnt/ceph/proj/hyperspectral/hygeos_data_corathyp_sub_%s_FT4.nc"%instrument)
