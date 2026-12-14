"""Eddy energy conversions in the TIW region (170-270E, 8S-12N, 0-400 m), Sep-Dec 2012.
Figure: L4_energy.png. Rows: barotropic, baroclinic, buoyancy conversion (0-120 m integrated);
columns: prior | TPOSE-noVel - prior | TPOSE-Vel - prior | zonal-mean profiles incl. control experiments.
Eddy ' = deviation from the 122-day time mean.

Usage: python energy.py compute   # time-mean means + eddy covariances per run -> CACHE/l4_<run>.nc (slow)
       python energy.py           # plot from CACHE
"""
import os
import sys
import numpy as np
import xarray as xr
import gsw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as c

matplotlib.rcParams.update({'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14,
                            'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 14})
FIG_SCALE = 0.7                        # drawn smaller (dpi raised) so text reads larger on the page
DPI = round(140 / FIG_SCALE)

GEN_LON = (170.0, 270.0)
LAT = (-8.0, 12.0)
ZMAX = -400.0
DEG_M = 111320.0
G_ACC, RHO0 = 9.81, 1035.0
RHOZ_FLOOR = 2e-3                      # |d rho/dz| floor (kg m^-4) for the baroclinic term in the mixed layer
STAG = {'XG': 'XC', 'YG': 'YC', 'Zl': 'Z', 'Zp1': 'Z', 'Zu': 'Z'}
# (label, run) shown as profiles; noVel added separately
CURATED = [('prior', 'prior'), ('θ', 'initialT'), ('u-wind', 'zonalWind'), ('θ+u', 'initialT_uwind'), ('Vel', 'Vel')]
STYLE = {'prior': dict(color='0.5', ls='--'), 'θ': dict(color='tab:green'), 'u-wind': dict(color='tab:purple'),
         'θ+u': dict(color='tab:red'), 'Vel': dict(color='k'), 'noVel': dict(color='tab:orange', ls='-.')}
RUNS = [r for _, r in CURATED] + ['noVel']


# ---- compute -----------------------------------------------------------------
def _center(ds, name):
    """C-grid field -> cell centers (half-cell linear interpolation)."""
    da = ds[name]
    for s, ctr in STAG.items():
        if s in da.dims:
            da = da.assign_coords({s: da[s].values.astype('float64')})
            tgt = ds[ctr].values.astype('float64')
            da = da.interp({s: tgt}).rename({s: ctr}).assign_coords({ctr: tgt})
    return da


def compute():
    for run in RUNS:
        ds = c.load_run(run)
        w = c.wet_mask(ds, ds['THETA'])
        C = lambda n: _center(ds, n).where(w).sel(Z=slice(0, ZMAX), YC=slice(*LAT), XC=slice(*GEN_LON))
        f = {n: C(v) for n, v in [('U', 'UVEL'), ('V', 'VVEL'), ('W', 'WVEL'), ('TH', 'THETA'), ('S', 'SALT')]}
        m = {f'{n}bar': x.mean('time') for n, x in f.items()}
        cov = lambda a, b: (f[a] * f[b]).mean('time') - m[f'{a}bar'] * m[f'{b}bar']
        out = xr.Dataset({**m, 'uv': cov('U', 'V'), 'uu': cov('U', 'U'), 'vv': cov('V', 'V'),
                          'uw': cov('U', 'W'), 'vw': cov('V', 'W'), 'wth': cov('W', 'TH'), 'wS': cov('W', 'S'),
                          'vth': cov('V', 'TH'), 'vS': cov('V', 'S')}).compute()
        out.attrs['gen_lon'] = list(GEN_LON)
        out.to_netcdf(f'{c.CACHE}/l4_{run}.nc')
        print('cached', run, flush=True)


def _l4(run):
    return xr.open_dataset(f'{c.CACHE}/l4_{run}.nc')


def _conversions(l, floor=RHOZ_FLOOR):
    """(Z, YC, XC) conversion rates, m^2 s^-3:
      barotropic KmKe = -(<u'u'>Ux + <u'v'>(Uy+Vx) + <v'v'>Vy + <u'w'>Uz + <v'w'>Vz)
      baroclinic PmPe = (g/rho0) <v'rho'> (d rho/dy)/(d rho/dz)    (mean potential density, p_ref = 0)
      buoyancy   PeKe = -(g/rho0) <w'rho'>
    rho' by linearized EOS (gsw alpha, beta on the mean state)."""
    Z, Y = l['Z'].values, l['YC'].values
    dy, dx = DEG_M, DEG_M * np.cos(np.deg2rad(l['YC']))
    U, V = l['Ubar'], l['Vbar']
    KmKe = -(l['uu'] * U.differentiate('XC') / dx + l['uv'] * (U.differentiate('YC') / dy + V.differentiate('XC') / dx)
             + l['vv'] * V.differentiate('YC') / dy + l['uw'] * U.differentiate('Z') + l['vw'] * V.differentiate('Z'))
    P = xr.DataArray(gsw.p_from_z(Z, Y.mean()), coords={'Z': l['Z']}, dims='Z')
    SA = gsw.SA_from_SP(l['Sbar'], P, np.mean(GEN_LON) - 360.0, l['YC'])
    CT = gsw.CT_from_pt(SA, l['THbar'])
    rho, alpha, beta = gsw.rho(SA, CT, P), gsw.alpha(SA, CT, P), gsw.beta(SA, CT, P)
    wrho = -rho * alpha * l['wth'] + rho * beta * l['wS']
    vrho = -rho * alpha * l['vth'] + rho * beta * l['vS']
    PeKe = -(G_ACC / RHO0) * wrho
    rho_pot = gsw.rho(SA, CT, 0.0 * P)
    rho_z = rho_pot.differentiate('Z')
    rho_z = xr.where(rho_z > -floor, -floor, rho_z)
    PmPe = (G_ACC / RHO0) * vrho * (rho_pot.differentiate('YC') / dy / rho_z)
    return KmKe, PmPe, PeKe


# ---- plot --------------------------------------------------------------------
def _integ(C):
    """0-120 m integral, x 1e6 (display units 1e-6 m^3 s^-3)."""
    return C.sel(Z=slice(0, -120)).sortby('Z').integrate('Z') * 1e6


def plot():
    titles = ['Barotropic conversion', 'Baroclinic conversion', 'Buoyancy conversion']
    conv = {r: _conversions(_l4(r)) for r in RUNS}
    maps = {r: [_integ(C).rolling(YC=5, XC=7, center=True, min_periods=1).mean() for C in conv[r]]
            for r in ('prior', 'noVel', 'Vel')}
    X, Y = maps['prior'][0]['XC'].values, maps['prior'][0]['YC'].values
    cols = [('prior', None), ('noVel', 'prior'), ('Vel', 'prior')]
    allmaps = maps['prior'] + [a - b for r in ('noVel', 'Vel') for a, b in zip(maps[r], maps['prior'])]
    vmax = 0.8 * max(float(np.nanpercentile(np.abs(a.values), 98)) for a in allmaps)

    fig, axs = plt.subplots(3, 4, figsize=(19 * FIG_SCALE, 13.75 * FIG_SCALE), sharey=True, constrained_layout=True)
    for k in range(3):
        for j, (r, ref) in enumerate(cols):
            ax = axs[k, j]
            val = maps[r][k] - (maps[ref][k] if ref else 0)
            pc = ax.pcolormesh(X, Y, val.values, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
            ax.axhline(0, color='k', lw=.4, ls=':')
            ax.set_ylim(-6, 10)
            u = _l4(r)['Ubar'].sel(Z=slice(0, -120)).mean('Z').rolling(YC=5, XC=7, center=True, min_periods=1).mean()
            lev = np.arange(-0.6, 0.61, 0.2)
            ax.contour(X, Y, u.values, levels=lev, colors='k', linewidths=.5)
            ax.contour(X, Y, u.values, levels=[0], colors='k', linewidths=1.2)   # current boundaries
        axp = axs[k, 3]
        for lab, r in CURATED + [('noVel', 'noVel')]:
            prof = _integ(conv[r][k].sel(XC=slice(*GEN_LON)).mean('XC'))   # zonal mean first (NaN-skipping)
            axp.plot(prof.values, prof['YC'].values, lw=2, label=lab, **STYLE[lab])
        axp.axvline(0, color='k', lw=.6)
        axp.axhspan(2, 6, color='0.5', alpha=.12)
        axp.set_ylim(-6, 10)
        axp.grid(alpha=.3)
        axs[k, 0].set_ylabel(f'{titles[k]}\nLat (°N)')
    fig.colorbar(pc, ax=axs[:, :3], location='bottom', shrink=.7, pad=.015, aspect=45, label='(×10⁻⁶ m³ s⁻³)')
    for j, t in enumerate(['Prior', 'noVel − Prior', 'Vel − Prior']):
        axs[0, j].set_title(t, fontsize=14)
    axs[0, 0].text(.03, .03, 'contours: mean U', transform=axs[0, 0].transAxes, ha='left', va='bottom',
                   fontsize=11, bbox=dict(fc='white', alpha=.7, lw=0, pad=2))
    axs[0, 3].legend(fontsize=11, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    for j in range(3):
        axs[-1, j].set_xlabel('Lon (°E)')
        for k in range(2):
            axs[k, j].sharex(axs[-1, j])
            axs[k, j].tick_params(labelbottom=False)
    axs[-1, 3].set_xlabel('Zonal mean (×10⁻⁶ m³ s⁻³)')
    out = f'{c.FIGS}/L4_energy.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    print('wrote', out)


if __name__ == '__main__':
    if sys.argv[1:] == ['compute']:
        compute()
    plot()
