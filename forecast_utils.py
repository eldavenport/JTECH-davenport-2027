"""Paths and time parameters for the 4-month TPOSE forecast windows (Sep 2012 - Jul 2013),
and a daily HYCOM reanalysis loader. Used by fig_ssh_forecast and fig_uv_forecast."""
import os
import numpy as np
import pandas as pd
import xarray as xr
from types import SimpleNamespace

GRID_DIR = '/data/SO6/TPOSE_diags/tpose6/grid_6/'
HYCOM_DIR = '/data/SO3/edavenport/tpose6/hycom_data/'
FORECAST_DIR = '/data/SO3/edavenport/tpose6/forecasts/'
GLORYS_PATH = '/data/SO3/edavenport/tpose6/glorys_data/glorys_*.nc'
AVISO_DIR = '/home/edavenport/analysis/vel-assim-manuscript/forecasts/aviso_data/'   # AVISO ADT + 1993-2012 climatology
TAO_CLIM_DIR = '/home/edavenport/analysis/vel-assim-manuscript/forecasts/tao_data/'  # TAO ADCP monthly climatology 1993-2012
TAO_ADCP_FILES = ['/data/SO3/edavenport/tpose6/tao_profiles/TAO_WO_2012_ADCP_v2.nc',
                  '/data/SO3/edavenport/tpose6/tao_profiles/TAO_WO_2013_ADCP.nc']

# TPOSE-noVel state estimate runs that don't follow the standard path pattern
_NOVEL_OVERRIDES = {
    ('sep', 2012): ('/data/SO6/TPOSE_diags/tpose6/sep2012/diags_iter7_daily/', 48),
    ('nov', 2012): ('/data/SO6/TPOSE_diags/tpose6/nov2012/diags_jul2026/', 72),
    ('jan', 2013): ('/data/SO6/TPOSE_diags/tpose6/jan2013/diags_daily/', 72),
}

# TPOSE-Vel state estimate, by window start (no estimate for May/Jul 2013)
VEL_EST_DIRS = {
    pd.Timestamp('2012-09-01'): '/data/SO3/edavenport/tpose6/diags/sep2012/run_iter14',  # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
    pd.Timestamp('2012-11-01'): '/data/SO3/edavenport/tpose6/diags/nov2012/run_iter20',  # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
    pd.Timestamp('2013-01-01'): '/data/SO3/edavenport/tpose6/diags/jan2013/run_iter14',  # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
    pd.Timestamp('2013-03-01'): '/data/SO3/edavenport/tpose6/diags/mar2013/run_iter16',  # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
}
VEL_EST_ITERS_PER_FILE = 72   # TPOSE-Vel always writes 72 iters/day (sep2012 noVel uses 48)

ALL_WINDOWS = [pd.Timestamp(d) for d in
               ('2012-09-01', '2012-11-01', '2013-01-01', '2013-03-01', '2013-05-01', '2013-07-01')]


def open_tpose_win(data_dir, p, prefix):
    """One window of daily TPOSE output (estimate or forecast)."""
    from xmitgcm import open_mdsdataset
    ds = open_mdsdataset(data_dir=data_dir, grid_dir=p.grid_dir, iters=p.intervals, prefix=prefix,
                         ref_date=p.ref_date, delta_t=p.delta_t)
    for c in ('XC', 'YC', 'Z', 'XG', 'YG'):
        ds[c] = ds[c].astype(float)
    return ds


def avg_over_windows(arrays, max_days):
    """NaN-pad per-window arrays (n_days, ...) to max_days and average across windows."""
    if not arrays:
        return None
    stacked = np.full((len(arrays), max_days) + arrays[0].shape[1:], np.nan)
    for i, arr in enumerate(arrays):
        stacked[i, :len(arr)] = arr
    return np.nanmean(stacked, axis=0)


def get_forecast_params(start_date):
    """Directories and open_mdsdataset arguments for the 4-month window starting `start_date`."""
    start_date = pd.Timestamp(start_date)
    end_date = start_date + pd.DateOffset(months=4) - pd.Timedelta(days=1)
    month_str, day_str, year_str = (start_date.strftime('%b').lower(), start_date.strftime('%d'),
                                    start_date.strftime('%Y'))
    key = (month_str, start_date.year)
    if key in _NOVEL_OVERRIDES:
        noVel_dir, itpf = _NOVEL_OVERRIDES[key]
    elif start_date.year == 2012:
        noVel_dir, itpf = f'/data/SO6/TPOSE_diags/tpose6/{month_str}{year_str}/diags/', 72
    else:
        noVel_dir, itpf = f'/data/SO3/averdy/TPOSE6/{month_str}{year_str}/diags_daily/', 72
    n_days = (end_date - start_date).days
    return SimpleNamespace(
        start_date=start_date, end_date=end_date, month_str=month_str, year_str=year_str,
        noVel_est_dir=noVel_dir,
        noVel_fct_dir=f'{FORECAST_DIR}{month_str}{day_str}{year_str}_tpose_noVel/',
        vel_fct_dir=f'{FORECAST_DIR}{month_str}{day_str}{year_str}/',   # from TPOSE Vel https://ecco.ucsd.edu/tpose.html (forecast)
        vel_est_dir=VEL_EST_DIRS.get(start_date),
        grid_dir=GRID_DIR, ref_date=start_date.strftime('%Y-%m-%d'),
        itPerFile=itpf, delta_t=1440 / itpf * 60,
        intervals=range(itpf, itpf * (n_days + 1), itpf),
        n_forecast_days=n_days, eval_slice=slice(0, n_days))


def vel_est_params(p):
    """Same window, with the TPOSE-Vel output cadence (differs from noVel only in sep2012)."""
    if p.itPerFile == VEL_EST_ITERS_PER_FILE:
        return p
    ipf = VEL_EST_ITERS_PER_FILE
    return SimpleNamespace(**{**vars(p), 'itPerFile': ipf, 'delta_t': 1440 / ipf * 60,
                              'intervals': range(ipf, ipf * (p.n_forecast_days + 1), ipf)})


def load_hycom_daily(start_date, end_date):
    """HYCOM reanalysis (surf_el, water_u, water_v) for the window, daily-averaged and
    reindexed to every day (missing days NaN). lon -180:180, depth positive down.
    Returns None if no monthly files exist."""
    start_date, end_date = pd.Timestamp(start_date), pd.Timestamp(end_date)
    months = pd.date_range(start_date.to_period('M').to_timestamp(),
                           end_date.to_period('M').to_timestamp(), freq='MS')
    files = [f'{HYCOM_DIR}hycom_{m.year}_{m.month:02d}.nc' for m in months]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        return None
    ds = xr.open_mfdataset(files, combine='by_coords')
    ds = ds.sel(time=slice(start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')))
    ds = ds.resample(time='1D').mean()
    return ds.reindex(time=pd.date_range(start_date, end_date, freq='1D'))
