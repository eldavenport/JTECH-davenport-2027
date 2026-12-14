"""Normalized cost (chi^2 per observation) of TPOSE-noVel and TPOSE-Vel, all four windows,
split into equatorial (|lat| <= 5) and off-equatorial (5 < |lat| <= 17) observations.
Figure: misfit_cost_allwindows_byregion_noCTD.png

chi^2/obs = sum_i w_i (o_i - m_i)^2 / N, w = 1/sigma^2 (profiles: prof_*weight; SST/SSH: ECCO error
grids). Each solution is scored against the dataset it assimilated (_keep_row).

Usage: python misfit_cost.py compute   # sample all windows -> CSV in CACHE (slow)
       python misfit_cost.py           # plot from the CSV
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '8')
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import interpn
import dask
dask.config.set(scheduler='synchronous')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import common as c

CSV = f'{c.CACHE}/misfit_cost_byregion.csv'
COLS = ['window', 'solution', 'product', 'group', 'region', 'nobs', 'chi2']
NTY = {2012: 366, 2013: 365}            # days in the yearly RADS/SST files
_C = '/data/SO6/TPOSE/constraints/profiles'
_TAO = '/data/SO3/edavenport/tpose6/tao_profiles'
_SO3 = '/data/SO3/edavenport/tpose6/diags'
_SO6 = '/data/SO6/TPOSE_diags/tpose6'


def _tao(stem):                         # 2012 files carry _v2; 2013 are plain
    return lambda y: f'{_TAO}/TAO_WO_{y}_{stem}{"_v2" if y == 2012 else ""}.nc'


PROFILE_PRODUCTS = [   # one entry per obs file
    dict(group='Argo', vars=['T', 'S'], path=lambda y: f'{_C}/USGO_TP_{y}_PFL_D_w.nc', names={'T': 'Argo T', 'S': 'Argo S'}),
    dict(group='TAO', vars=['T', 'S'], path=lambda y: f'{_TAO}/TAO_WO_{y}_CTD_daily_ED.nc', names={'T': 'TAO T', 'S': 'TAO S'}),
    dict(group='CTD', vars=['T', 'S'], path=lambda y: f'{_C}/WOD_TP_{y}_CTD_OSD_w.nc', names={'T': 'WOD CTD T', 'S': 'WOD CTD S'}),
    dict(group='XBT', vars=['T'], path=lambda y: f'{_C}/WOD_TP_{y}_XBT_w.nc', names={'T': 'WOD XBT T'}),
    dict(group='XBT', vars=['T'], path=lambda y: f'{_C}/SIO_TP_{y}_XBT_w.nc', names={'T': 'SIO XBT T'}),
    dict(group='TAO', vars=['U', 'V'], path=_tao('ADCP'), names={'U': 'TAO ADCP U', 'V': 'TAO ADCP V'}),
    dict(group='TAO', vars=['U', 'V'], path=_tao('CUR'), names={'U': 'TAO CUR U', 'V': 'TAO CUR V'}),
]

WINDOWS = {   # window -> reference date, obs years, (data_dir, itPerFile, delta_t) per solution
    'sep2012': dict(ref='2012-09-01', years=[2012], runs={
        'noVel': (f'{_SO6}/sep2012/diags_iter7_daily', 48, 1800),
        'Vel':   (f'{_SO3}/sep2012/run_iter14', 72, 1200)}),   # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
    'nov2012': dict(ref='2012-11-01', years=[2012, 2013], runs={
        'noVel': (f'{_SO6}/nov2012/diags', 72, 1200),
        'Vel':   (f'{_SO3}/nov2012/run_iter20', 72, 1200)}),   # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
    'jan2013': dict(ref='2013-01-01', years=[2013], runs={
        'noVel': (f'{_SO6}/jan2013/diags_daily', 72, 1200),
        'Vel':   (f'{_SO3}/jan2013/run_iter14', 72, 1200)}),   # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
    'mar2013': dict(ref='2013-03-01', years=[2013], runs={
        'noVel': ('/data/SO3/averdy/TPOSE6/mar2013/diags_daily', 72, 1200),
        'Vel':   (f'{_SO3}/mar2013/run_iter16', 72, 1200)}),   # from TPOSE Vel https://ecco.ucsd.edu/tpose.html
}
REGIONS = ['eq', 'off']


def _region_mask(abslat, region):
    return abslat <= 5.0 if region == 'eq' else (abslat > 5.0) & (abslat <= c.LAT_LIMIT)


# ---- compute -----------------------------------------------------------------
def _prep_field(ds, var):
    """Whole model field in memory, dry cells NaN, Z ascending (for scipy interpn)."""
    fld = ds[c.FIELD[var][0]]
    xn = next(d for d in fld.dims if d in ('XC', 'XG'))
    yn = next(d for d in fld.dims if d in ('YC', 'YG'))
    arr = np.where(c.wet_mask(ds, fld).values[None], fld.values, np.nan)
    o = np.argsort(ds['Z'].values)
    return dict(arr=arr[:, o], Z=ds['Z'].values[o], Y=ds[yn].values, X=ds[xn].values,
                days=pd.to_datetime(ds['time'].values).floor('D'))


def _sample(prep, obs):
    """Linear interpolation of the field to the obs (iPROF, iDEPTH), same model day."""
    lon, lat = obs['lon'].values, obs['lat'].values
    zneg, oday = obs['depth'].values, pd.to_datetime(obs['time'].values).floor('D')
    D = zneg.size
    out = np.full((lon.size, D), np.nan)
    for di, day in enumerate(prep['days']):
        sel = np.where(oday == day)[0]
        if sel.size:
            q = np.column_stack([np.tile(zneg, sel.size), np.repeat(lat[sel], D), np.repeat(lon[sel], D)])
            out[sel] = interpn((prep['Z'], prep['Y'], prep['X']), prep['arr'][di], q,
                               bounds_error=False, fill_value=np.nan).reshape(sel.size, D)
    return out


def _good_profiles(obs):
    """Drop whole casts with any valid S < 28 psu (corrupted WOD-CTD warm-pool casts, 2013)."""
    if 'prof_S' not in obs:
        return np.ones(obs['lat'].size, bool)
    S, w = obs['prof_S'].values, obs['prof_Sweight'].values
    return np.where((S != -9999.) & (w > 0), S, np.inf).min(1) >= 28.0


def _profiles(rows, win, state):
    obs_sets = [(spec, o, _good_profiles(o)) for spec in PROFILE_PRODUCTS for y in WINDOWS[win]['years']
                if os.path.exists(spec['path'](y)) for o in [c.open_obs(spec['path'](y))]]
    acc = {}
    for r, ds in state.items():
        prep = {}
        for spec, obs, good in obs_sets:
            alat = np.abs(obs['lat'].values)
            for v in spec['vars']:
                if v not in prep:
                    prep[v] = _prep_field(ds, v)
                man = _sample(prep[v], obs)
                raw, wgt = obs[f'prof_{v}'].values, obs[f'prof_{v}weight'].values
                for region in REGIONS:
                    keep = _region_mask(alat, region) & good
                    o, m, wt = c.valid(raw, man, np.where(keep[:, None], wgt, 0.0))
                    a = acc.setdefault((r, spec['names'][v], spec['group'], region), [0.0, 0])
                    a[0] += float(np.sum(wt * (o - m) ** 2))
                    a[1] += o.size
    for (r, name, group, region), (s, n) in acc.items():
        rows.append((win, r, name, group, region, n, s / n if n else np.nan))


def _obs_at_days(model_days, byyear):
    return np.stack([byyear[t.year][:, :, (t - pd.Timestamp(f'{t.year}-01-01')).days] for t in model_days])


def _weighted(resid, w2d):
    W = np.broadcast_to(w2d[None], resid.shape)
    m = np.isfinite(resid) & np.isfinite(W)
    return float(np.sum(W[m] * resid[m] ** 2)), int(m.sum())


def _grids(rows, win, state, surf, ref):
    """SST (vs surface THETA) and SSH (RADS SLA vs ETAN anomaly), split by model-grid |YC|."""
    years = WINDOWS[win]['years']
    nx, ny = ref.sizes['XC'], ref.sizes['YC']
    wetC = (ref['hFacC'].isel(Z=0) > 0).values
    alat2d = np.broadcast_to(np.abs(ref['YC'].values)[:, None], (ny, nx))
    regw = lambda w2d, region: np.where(_region_mask(alat2d, region), w2d, np.nan)
    sst = {y: c.load_sst(nx, ny, year=y, nt=NTY[y]) for y in years}
    wsst = 1.0 / sst[years[0]][1] ** 2
    for r, ds in state.items():
        md = pd.to_datetime(ds['time'].values)
        resid = np.where(wetC[None], ds['THETA'].isel(Z=0).values, np.nan) - _obs_at_days(md, {y: sst[y][0] for y in years})
        for region in REGIONS:
            s, n = _weighted(resid, regw(wsst, region))
            rows.append((win, r, 'SST', 'Satellite', region, n, s / n if n else np.nan))
    err = {'ja': c.load_ssh_err(nx, ny, '3cm'), 'c2': c.load_ssh_err(nx, ny, '6cm')}
    rads = {y: c.load_rads(nx, ny, year=y, nt=NTY[y]) for y in years}
    for r, ds in surf.items():
        md = pd.to_datetime(ds['time'].values)
        eta = np.where(wetC[None], ds['ETAN'].values, np.nan)
        eta = eta - np.nanmean(eta, axis=0, keepdims=True)
        for region in REGIONS:
            s = n = 0
            for sat in ('ja', 'c2'):
                o = _obs_at_days(md, {y: rads[y][sat] for y in years})
                si, ni = _weighted(eta - (o - np.nanmean(o, axis=0, keepdims=True)), regw(1.0 / err[sat] ** 2, region))
                s, n = s + si, n + ni
            rows.append((win, r, 'SSH', 'Satellite', region, n, s / n if n else np.nan))


def compute():
    rows = []
    for win, w in WINDOWS.items():
        print('===', win, flush=True)
        load = lambda prefix: {r: c.load_run(r, (prefix,), ref_date=w['ref'], spec=s) for r, s in w['runs'].items()}
        state = load('diag_state')
        _profiles(rows, win, state)
        _grids(rows, win, state, load('diag_surf'), state['Vel'])
    pd.DataFrame(rows, columns=COLS).to_csv(CSV, index=False)


# ---- plot --------------------------------------------------------------------
# reporting cells: moored T/S = TAO array; velocities = ADCP + CUR; XBT = WOD (+ SIO for Vel)
CELL_OF = {'Argo T': 'Argo T', 'Argo S': 'Argo S', 'TAO T': 'Moored T', 'TAO S': 'Moored S',
           'TAO ADCP U': 'TAO U', 'TAO CUR U': 'TAO U', 'TAO ADCP V': 'TAO V', 'TAO CUR V': 'TAO V',
           'WOD XBT T': 'XBT T', 'SIO XBT T': 'XBT T', 'SST': 'SST', 'SSH': 'SSH'}
CELL_ORDER = ['Argo T', 'Argo S', 'Moored T', 'Moored S', 'TAO U', 'TAO V', 'XBT T', 'SST', 'SSH']
CELL_CAT = {'Argo T': 'Argo', 'Argo S': 'Argo', 'Moored T': 'Moored', 'Moored S': 'Moored',
            'TAO U': 'Velocity', 'TAO V': 'Velocity', 'XBT T': 'XBT', 'SST': 'SST', 'SSH': 'SSH'}
CELL_LABEL = {'TAO U': 'Moored U', 'TAO V': 'Moored V'}
GROUP_COLOR = {'Argo': '#1f77b4', 'Moored': '#17becf', 'Velocity': '#2ca02c',
               'CTD': '#9467bd', 'XBT': '#ff7f0e', 'SST': '#d62728', 'SSH': '#e377c2'}
HATCH = {'noVel': '...', 'Vel': '//'}
ROLES = ['noVel', 'Vel']
WIN_LABEL = {'sep2012': 'Sep - Dec 2012', 'nov2012': 'Nov 2012 - Feb 2013',
             'jan2013': 'Jan - Apr 2013', 'mar2013': 'Mar - Jun 2013'}
REGION_LABEL = {'total': 'all obs (|lat| ≤ 17°)', 'eq': 'equatorial (≤ 5°)', 'off': 'off-equator (5–17°)'}
REGION_STYLE = {'total': dict(alpha=1.0, linewidth=0.4, edgecolor='black'),
                'eq':    dict(alpha=0.9, linewidth=1.7, edgecolor='black'),
                'off':   dict(alpha=0.4, linewidth=1.7, edgecolor='black')}


def _keep_row(solution, product):
    """SIO XBTs were assimilated only by TPOSE-Vel, so noVel is scored on WOD XBTs alone."""
    return not (product == 'SIO XBT T' and solution == 'noVel')


def _grouped(df):
    df = df[df['product'].isin(CELL_OF) & df['solution'].isin(ROLES)].copy()
    df = df[[_keep_row(s, p) for s, p in zip(df['solution'], df['product'])]]
    df['cell'] = df['product'].map(CELL_OF)
    df['sw'] = df['chi2'] * df['nobs']
    g = df.groupby(['window', 'solution', 'cell', 'region'], as_index=False).agg(sw=('sw', 'sum'), nobs=('nobs', 'sum'))
    g['chi2'] = g['sw'] / g['nobs']
    return g


def _bars(ax, cells, getval, regions):
    """Bars per cell for regions x solutions: color = obs type, hatch = solution, alpha/edge = region."""
    x = np.arange(len(cells))
    series = [(reg, role) for reg in regions for role in ROLES]
    bw = 0.82 / len(series)
    for i, (reg, role) in enumerate(series):
        ax.bar(x + (i - (len(series) - 1) / 2) * bw, [getval(role, reg, cl) for cl in cells], bw,
               color=[GROUP_COLOR[CELL_CAT[cl]] for cl in cells], hatch=HATCH[role], **REGION_STYLE[reg])
    ax.axhline(1.0, ls='--', c='0.4', lw=1)
    ax.set_ylabel('Normalized Cost', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([CELL_LABEL.get(cl, cl) for cl in cells], rotation=55, ha='right', fontsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.margins(x=0.01)


def plot():
    df = pd.read_csv(CSV)
    g = _grouped(df)
    cells = [cl for cl in CELL_ORDER if cl in set(g['cell'])]
    tot = g.groupby(['solution', 'cell']).agg(sw=('sw', 'sum'), nobs=('nobs', 'sum'))
    ti = tot['sw'] / tot['nobs']
    gi = g.set_index(['window', 'solution', 'cell', 'region'])['chi2']
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 4, hspace=0.62, wspace=0.3)
    ax_agg = fig.add_subplot(gs[0, 0:3])     # pooled over windows and regions
    _bars(ax_agg, cells, lambda role, reg, cl: ti.get((role, cl), np.nan), ['total'])
    ax_agg.set_title('all windows and regions', fontweight='bold')
    wax = []
    for (r, c0, c1), win in zip([(1, 0, 2), (1, 2, 4), (2, 0, 2), (2, 2, 4)], WINDOWS):
        ax = fig.add_subplot(gs[r, c0:c1], sharey=ax_agg)
        _bars(ax, cells, lambda role, reg, cl, win=win: gi.get((win, role, cl, reg), np.nan), REGIONS)
        ax.set_title(WIN_LABEL[win])
        wax.append(ax)
    c.label_panels([ax_agg, *wax])
    cats = {CELL_CAT[cl] for cl in cells}
    spacer = Patch(facecolor='none', edgecolor='none', label='')
    handles = ([Patch(facecolor=col, edgecolor='k', label=gn) for gn, col in GROUP_COLOR.items() if gn in cats]
               + [spacer] + [Patch(facecolor='0.85', edgecolor='k', hatch=HATCH[r], label=r) for r in ROLES]
               + [spacer] + [Patch(facecolor='0.6', label=REGION_LABEL[rg], **REGION_STYLE[rg])
                             for rg in ('total', 'eq', 'off')])
    lax = fig.add_subplot(gs[0, 3])
    lax.axis('off')
    lax.legend(handles=handles, loc='center', frameon=False, fontsize=12, labelspacing=0.55)
    out = f'{c.FIGS}/misfit_cost_allwindows_byregion_noCTD.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote', out)


if __name__ == '__main__':
    if sys.argv[1:] == ['compute']:
        compute()
    plot()
