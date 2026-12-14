"""Shared data loaders and paths for the manuscript figures.

TPOSE-noVel (the standard TPOSE6 product) and TPOSE-Vel (TPOSE6 + TAO/TRITON
velocity assimilation) daily diagnostics, plus the TAO daily ADCP files.
"""
import os
import numpy as np
import xarray as xr
from xmitgcm import open_mdsdataset

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, 'figs')
os.makedirs(FIGS, exist_ok=True)

GRID_DIR = '/data/SO6/TPOSE_diags/tpose6/grid_6/'
TAO_DAILY = '/data/SO3/edavenport/TAO_2012to2016_daily/'
TAO_PROFILES = '/data/SO3/edavenport/tpose6/tao_profiles/'

# TPOSE-Vel state estimate: four 4-month assimilation windows (final iterations)
VEL_RUNS = [  # (data_dir, ref_date, first day kept, n days)
    ('/data/SO3/edavenport/tpose6/diags/sep2012/run_iter14/', '2012-09-01', 0, 30 + 31 + 10),  # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
    ('/data/SO3/edavenport/tpose6/diags/nov2012/run_iter20/', '2012-11-01', 10, 30 + 31 + 10),  # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
    ('/data/SO3/edavenport/tpose6/diags/jan2013/run_iter14/', '2013-01-01', 10, 31 + 28 + 10),  # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
    ('/data/SO3/edavenport/tpose6/diags/mar2013/run_iter16/', '2013-03-01', 10, 31 + 30 + 31 + 30),  # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
]
LOCS = [(190.0, '170'), (220.0, '140'), (250.0, '110')]   # TAO ADCP moorings (deg E, deg W label)


def _float_coords(ds):
    for c in ('XC', 'YC', 'Z', 'XG', 'YG'):
        if c in ds.coords:
            ds[c] = ds[c].astype(float)
    return ds


def open_tpose_vel(prefix=('diag_state',)):
    """TPOSE-Vel, Sep 2012 - Jun 2013, daily. Windows are joined end to end
    (each later window starts 10 days in, after its overlap with the previous one)."""
    itpf = 72   # 1 day of 1200 s steps
    parts = []
    for data_dir, ref, first, ndays in VEL_RUNS:
        iters = range(itpf * max(first, 1), itpf * ndays, itpf)
        parts.append(open_mdsdataset(data_dir=data_dir, grid_dir=GRID_DIR, iters=iters,
                                     prefix=list(prefix), ref_date=ref, delta_t=1200))
    return _float_coords(xr.concat(parts, dim='time'))


def open_tpose_novel(prefix=('diag_state',)):
    """TPOSE-noVel (standard TPOSE6), Sep 2012 - Jun 2013, daily."""
    offset = 10   # skip the first 10 days of each 2-month run (overlap with the previous run)
    runs = [  # (data_dir, ref_date, n days, iters per day); jul2012 supplies Sep 1-9
        ('/data/SO6/TPOSE_diags/tpose6/jul2012/diags/', '2012-06-30 12:0:0', 62, 72),
        ('/data/SO6/TPOSE_diags/tpose6/sep2012/diags_iter7_daily/', '2012-08-31 12:0:0', 61, 48),
        ('/data/SO6/TPOSE_diags/tpose6/nov2012/diags_jul2026/', '2012-10-31 12:0:0', 61, 72),
        ('/data/SO6/TPOSE_diags/tpose6/jan2013/diags_daily/', '2012-12-31 12:0:0', 59, 72),
        ('/data/SO3/averdy/TPOSE6/mar2013/diags_daily/', '2013-02-28 12:0:0', 61, 72),
        ('/data/SO3/averdy/TPOSE6/may2013/diags_daily/', '2013-04-30 12:0:0', 61, 72),
    ]
    parts = []
    for data_dir, ref, ndays, itpf in runs:
        iters = range(itpf * offset, itpf * (ndays + offset), itpf)
        parts.append(open_mdsdataset(data_dir=data_dir, grid_dir=GRID_DIR, iters=iters,
                                     prefix=list(prefix), ref_date=ref, delta_t=1440 / itpf * 60))
    ds = xr.concat(parts, dim='time')
    return _float_coords(ds.sel(time=slice('2012-09-01', '2013-06-30')))


def open_tao_adcp():
    """Daily TAO ADCP at 0N 170W/140W/110W, Sep 2012 - Jun 2013, m/s, depth negative."""
    ds = xr.merge([xr.open_dataset(f'{TAO_DAILY}ADCP_2012to2016_0N{w}W_daily.cdf')
                   for _, w in LOCS[::-1]])
    ds['depth'] = -ds.depth
    ds = ds.sel(time=slice('2012-09-01', '2013-06-30'))
    ds['u_1205'] = ds.u_1205 / 100
    ds['v_1206'] = ds.v_1206 / 100
    return ds


def model_at_tao(noVel, Vel, tao):
    """Interpolate model U/V to the TAO ADCP points; TAO gaps are copied into the model
    so model and obs statistics use the same days. Returns dict of DataArrays."""
    t = tao.rename({'depth': 'Z', 'lat': 'YC', 'lon': 'XG'})
    out = {}
    mask = ~np.isnan(t.u_1205.squeeze())
    for k, ds in (('noVel', noVel), ('Vel', Vel)):
        out[f'U_{k}'] = ds.UVEL.interp_like(t.u_1205).compute().squeeze().where(mask)
    t = t.rename({'XG': 'XC', 'YC': 'YG'})
    mask = ~np.isnan(t.v_1206.squeeze())
    for k, ds in (('noVel', noVel), ('Vel', Vel)):
        out[f'V_{k}'] = ds.VVEL.interp_like(t.v_1206).compute().squeeze().where(mask)
    out['tao'] = t      # obs with dims renamed: Z, YG, XC
    return out
