# TPOSE-Vel manuscript figures

[![DOI](https://zenodo.org/badge/github/1496981704.svg)](https://doi.org/10.5281/zenodo.25214811)

This folder holds the code for every figure in the TPOSE-Vel velocity-assimilation manuscript. Each script or notebook writes its PNG to `figs/`.

TPOSE-Vel output is available from https://ecco.ucsd.edu/tpose.html. Every path in the code that points to a local copy is marked `# from TPOSE Vel https://ecco.ucsd.edu/tpose.html`.

## Environment

Use the `tpose` conda environment. It needs xarray, xmitgcm, xgcm, gsw, cmocean, seaborn, scipy and `mitgcm_assim` (see https://github.com/eldavenport/mitgcm-assim).

Run notebooks from this folder so that `tpose_data.py` and `forecast_utils.py` can be imported.

## Figures

| Figure | Code |
|---|---|
| `cost_normcost_finalIter_controls.png` | `fig_cost_controls.ipynb` |
| `adcp_UV_vs_Iter0_prof_140W.png` | `fig_adcp_iter0.ipynb` |
| `rmsd_uq.png` | `fig_rmsd_uq.ipynb` (original notebook; its input files are no longer on disk) |
| `zonal_velocity.png`, `meridional_velocity_{170W,140W,110W}.png` | `fig_velocity.ipynb` |
| `shear_mean_prof.png` | `fig_shear_mean_prof.ipynb` |
| `depth_variance_profiles_theta.png` | `fig_variance_profiles.ipynb` |
| `tpose_spectrum_V_viridis.png` | `fig_spectrum.ipynb` |
| `ssh_rmse_vs_aviso_multi_window.png` | `fig_ssh_forecast.ipynb` |
| `vel_u_rmse_per_loc_multi_window_rmse_clim.png`, `..._rmse_clim_tpose_only.png` | `fig_uv_forecast.ipynb` |
| `error_and_decomp_profiles_sep2012.png` | `tiw_controls/error_profiles.py` |
| `misfit_cost_allwindows_byregion_noCTD.png` | `tiw_controls/misfit_cost.py` |
| `L4_energy.png` | `tiw_controls/energy.py` |

## Shared modules

- `tpose_data.py` opens TPOSE-noVel and TPOSE-Vel daily output for Sep 2012 – Jun 2013, joining the assimilation windows. It also opens the TAO daily ADCP data and samples the models at the moorings.
- `forecast_utils.py` holds paths and time settings for the six 4-month forecast windows, plus a daily HYCOM loader.
- `tiw_controls/common.py` holds the run table, loaders and metrics for the Sep–Dec 2012 withheld-control experiments.

## tiw_controls

The model output is reduced to small cache files, and the figures are plotted from that cache:

```
cd tiw_controls
python error_profiles.py compute   # optional: rebuild the cache from model output (hours)
python error_profiles.py           # plot from the cache
```

`misfit_cost.py` and `energy.py` work the same way.

## Data

This analysis requires downloads of the following for sep 1 2012 - jun 30 2013: TAO/TRITON ADCP and CUR data, HYCOM/NCODA 1/12 Reanalysis, AVISO, GLORYS, TPOSE-Vel and TPOSE-noVel (TPOSE6).
