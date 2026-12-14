"""Shared paths, run table, loaders and metrics for the withheld-control (TIW) experiments.

Sep-Dec 2012 window. Each experiment starts from the TPOSE-Vel prior (iteration 0) and turns ON
only the named control(s) at their optimized TPOSE-Vel values; everything else stays at the prior.
"""
import glob
import os
import string
import numpy as np
import pandas as pd
import xarray as xr
from xmitgcm import open_mdsdataset

GRID = '/data/SO6/TPOSE_diags/tpose6/grid_6/'
CACHE = '/data/SO3/edavenport/tiw-controls/cache'     # reduced model output (compute step writes here)
HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(os.path.dirname(HERE), 'figs')
os.makedirs(FIGS, exist_ok=True)
REF_DATE = '2012-09-01'
LAT_LIMIT = 17.0    # score obs only within the 17S-17N assimilation domain

_EXP = '/data/SO3/edavenport/tpose6/withheld_controls_exp/sep2012'
# role -> (data_dir, itPerFile, delta_t)
RUNS = {
    'prior': ('/data/SO3/edavenport/tpose6/diags/sep2012/run_iter0', 72, 1200),   # TPOSE-Vel prior (iteration 0)
    'noVel': ('/data/SO6/TPOSE_diags/tpose6/sep2012/diags', 48, 1800),
    'Vel':   ('/data/SO3/edavenport/tpose6/diags/sep2012/run_iter14', 72, 1200),  # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
    # withheld-control experiments
    'initialT':         (f'{_EXP}/run_initialT', 72, 1200),
    'initialS':         (f'{_EXP}/run_initialS', 72, 1200),
    'zonalWind':        (f'{_EXP}/run_zonalWind', 72, 1200),
    'theta_salt':       (f'{_EXP}/run_theta_salt', 72, 1200),
    'initialT_uwind':   (f'{_EXP}/run_initialT_uwind', 72, 1200),
    'theta_salt_uwind': (f'{_EXP}/run_theta_salt_uwind', 72, 1200),
}

# model field + horizontal grid per obs variable
FIELD = {'T': ('THETA', ('XC', 'YC')), 'S': ('SALT', ('XC', 'YC')),
         'U': ('UVEL', ('XG', 'YC')), 'V': ('VVEL', ('XC', 'YG'))}
_HFAC = {('XC', 'YC'): 'hFacC', ('XG', 'YC'): 'hFacW', ('XC', 'YG'): 'hFacS'}


def wet_mask(ds, field):
    """hFac > 0 on the field's grid (dry cells are 0.0 in MDS output; drop before interp)."""
    xy = [c for c in field.dims if c in ('XC', 'XG', 'YC', 'YG')]
    xy = (next(c for c in xy if c.startswith('X')), next(c for c in xy if c.startswith('Y')))
    return ds[_HFAC[xy]] > 0


def load_run(name, prefix=('diag_state',), ref_date=REF_DATE, spec=None):
    """Daily MDS output with `time` = the physical day each daily average covers
    (record at iter N covers day N/itPerFile - 1 after ref_date). Iters are read from disk."""
    data_dir, itpf, dt = spec if spec is not None else RUNS[name]
    its = sorted(int(os.path.basename(f).split('.')[1]) for f in glob.glob(f'{data_dir}/{prefix[0]}.*.data'))
    if len(its) != (its[-1] - its[0]) // itpf + 1:
        print(f'WARNING {name}/{prefix[0]}: missing daily records', flush=True)
    ds = open_mdsdataset(data_dir=data_dir, grid_dir=GRID, iters=its, prefix=list(prefix),
                         ref_date=ref_date, delta_t=dt)
    for c in ('XC', 'YC', 'Z', 'XG', 'YG'):
        if c in ds.coords:
            ds[c] = ds[c].astype(float)
    return ds.assign_coords(time=pd.to_datetime(ref_date) + pd.to_timedelta([i // itpf - 1 for i in its], 'D'))


def open_obs(path):
    """MITprof file with coords time/lon(0-360)/lat (iPROF) and depth (iDEPTH, negative). Fill -9999."""
    ds = xr.open_dataset(path)
    hms = np.minimum(ds['prof_HHMMSS'].values.astype(np.int64), 235959)   # some files carry 240000
    dt = pd.to_datetime([d + t.zfill(6) for d, t in zip(ds['prof_YYYYMMDD'].values.astype(np.int64).astype(str),
                                                        hms.astype(str))], format='%Y%m%d%H%M%S')
    return ds.assign_coords(time=('iPROF', dt), lon=('iPROF', ds['prof_lon'].values.astype(float) % 360.0),
                            lat=('iPROF', ds['prof_lat'].values.astype(float)),
                            depth=('iDEPTH', -ds['prof_depth'].values.astype(float)))


def sample_profiles(field, obs, mask=None):
    """Model field (time, Z, y, x) at profile obs -> (iPROF, iDEPTH). Same model day, linear in x, y, z."""
    xname = next(c for c in field.dims if c in ('XC', 'XG'))
    yname = next(c for c in field.dims if c in ('YC', 'YG'))
    if mask is not None:
        field = field.where(mask)
    lon, lat, zneg = obs['lon'].values, obs['lat'].values, obs['depth'].values
    oday = pd.to_datetime(obs['time'].values).floor('D')
    out = np.full((lon.size, zneg.size), np.nan)
    for di, day in enumerate(pd.to_datetime(field['time'].values)):
        sel = np.where(oday == day)[0]
        if sel.size:
            m = field.isel(time=di).load().interp({xname: xr.DataArray(lon[sel], dims='p'),
                                                   yname: xr.DataArray(lat[sel], dims='p'),
                                                   'Z': xr.DataArray(zneg, dims='iDEPTH')})
            out[sel] = m.transpose('p', 'iDEPTH').values
    return out


def valid(obs, model, weight):
    """Points with a finite obs/model and weight > 0 (weights only used as a validity mask
    for RMSE; the normalized cost uses them as 1/sigma^2)."""
    m = np.isfinite(obs) & np.isfinite(model) & (obs != -9999.) & np.isfinite(weight) & (weight > 0)
    return obs[m], model[m], weight[m]


def rmse_profile(obs, model, weight):
    """RMSE vs depth over profiles; arrays (iPROF, iDEPTH)."""
    o = np.where((obs != -9999.) & (weight > 0), obs, np.nan)
    return np.sqrt(np.nanmean((o - np.where(np.isfinite(o), model, np.nan)) ** 2, axis=0))


def label_panels(axes, loc=(0.03, 0.97), **kw):
    """(a), (b), ... in the order given."""
    style = dict(fontsize=14, va='top', ha='left')
    style.update(kw)
    for i, ax in enumerate(axes):
        ax.text(*loc, f'({string.ascii_lowercase[i]})', transform=ax.transAxes, **style)


# ---- gridded obs (SST, SSH) on the model grid -----------------------------------
_LINKED = '/data/SO6/TPOSE/model_setup/linked_files/TP6'


def _read_fortran(filename, nx, ny, nt):
    return np.fromfile(filename, dtype='>f4').reshape((nx, ny, nt), order='F').transpose(1, 0, 2).astype(float)


def _grid_err(fname, nx, ny):
    """Static ECCO gencost error grid -> (ny, nx); err <= 0 (unused points) -> NaN."""
    e = np.fromfile(f'{_LINKED}/{fname}', dtype='>f4').reshape((nx, ny), order='F').T
    e[e <= 0] = np.nan
    return e


def load_rads(nx, ny, year=2012, nt=366):
    """RADS Jason (ja) / CryoSat (c2) along-track SSH gridded daily, m."""
    out = {}
    for sat in ('ja', 'c2'):
        d = _read_fortran(f'/data/SO6/TPOSE/constraints/rads/rads_{sat}_tpose6_QC_{year}', nx, ny, nt)
        d[d == -9999.] = np.nan
        out[sat] = d / 100.0
    return out


def load_sst(nx, ny, year=2012, nt=366):
    """mw_fusion SST (ny, nx, nt) and its error grid (ny, nx)."""
    sst = _read_fortran(f'/data/SO6/TPOSE/constraints/sst/mw_fusion_tpose6_{year}', nx, ny, nt)
    sst[sst == -9999.] = np.nan
    return sst, _grid_err('SST_error_tpose6_17Sto17N.bin', nx, ny)


def load_ssh_err(nx, ny, cm):
    """RADS SSH error grid, m. cm='3cm' (Jason) or '6cm' (CryoSat)."""
    return _grid_err(f'ssh_error_tpose6_17Sto17N_{cm}_in_m.bin', nx, ny)
