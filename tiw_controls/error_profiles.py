"""RMSE vs depth against Argo T/S and TAO ADCP U/V (Sep-Dec 2012, |lat| <= 17).
Figure: error_and_decomp_profiles_sep2012.png
  top row:    prior, TPOSE-noVel, TPOSE-Vel
  bottom row: withheld-control experiments, as RMSE increase relative to TPOSE-Vel

Usage: python error_profiles.py compute   # sample every run at the obs -> CACHE (slow)
       python error_profiles.py           # plot from CACHE
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as c

# obs columns are read from a run's PROF_eq/*_model.nc (identical obs in every run)
OBS_FILES = {'argo': ('USGO_TP_2012_PFL_D_w', ('T', 'S')), 'tao': ('TAO_WO_2012_ADCP_v2', ('U', 'V'))}
PROF = [('argo', 'T', 'Argo θ', '°C'), ('argo', 'S', 'Argo S', 'psu'),
        ('tao', 'U', 'TAO U', 'm/s'), ('tao', 'V', 'TAO V', 'm/s')]
PRIOR, NOVEL, VEL = '#7a7a7a', '#D55E00', '#0072B2'
SOLUTIONS = [('prior', PRIOR, 'prior'), ('noVel', NOVEL, 'noVel'), ('Vel', VEL, 'Vel')]
DECOMP = [('prior', '0.5', 'prior'), ('initialT', 'tab:green', 'θ'), ('initialS', 'tab:red', 'S'),
          ('zonalWind', 'tab:purple', 'u wind'), ('theta_salt', 'tab:orange', 'θ+S'),
          ('initialT_uwind', 'tab:brown', 'θ+u wind'), ('theta_salt_uwind', 'tab:cyan', 'θ+S+u wind')]


def compute():
    for prod, (root, vars_) in OBS_FILES.items():
        obs = c.open_obs(f"{c.RUNS['initialT'][0]}/PROF_eq/{root}_model.nc")
        np.savez(f'{c.CACHE}/obs_{prod}.npz', depth=obs['depth'].values, lat=obs['lat'].values,
                 **{f'obs_{v}': obs[f'prof_{v}'].values for v in vars_},
                 **{f'w_{v}': obs[f'prof_{v}weight'].values for v in vars_})
        for run in c.RUNS:
            ds = c.load_run(run)
            for v in vars_:
                fld = ds[c.FIELD[v][0]]
                np.save(f'{c.CACHE}/model_{run}_{prod}_{v}.npy',
                        c.sample_profiles(fld, obs, mask=c.wet_mask(ds, fld)))
            print('sampled', run, prod, flush=True)


def _load(prod, var):
    o = np.load(f'{c.CACHE}/obs_{prod}.npz')
    ok = np.abs(o['lat']) <= c.LAT_LIMIT
    rm = lambda run: c.rmse_profile(o[f'obs_{var}'][ok], np.load(f'{c.CACHE}/model_{run}_{prod}_{var}.npy')[ok],
                                    o[f'w_{var}'][ok])
    return o['depth'], rm


def plot():
    fig = plt.figure(figsize=(15, 12.5), constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.18)
    sfigs = fig.subfigures(2, 1, hspace=0.06)
    top, bot = sfigs[0].subplots(1, 4), sfigs[1].subplots(1, 4)
    for ax, (prod, var, label, unit) in zip(top, PROF):
        depth, rm = _load(prod, var)
        for run, color, rlabel in SOLUTIONS:
            prior = run == 'prior'
            ax.plot(rm(run), depth, color=color, lw=1.9 if prior else 2.6, ls='--' if prior else '-',
                    label=rlabel, marker='o' if prior else ('s' if run == 'noVel' else None),
                    ms=3 if prior else 5.5, markevery=4, zorder=3)   # noVel marker shows under Vel
        ax.set_xlabel(f'RMSE ({unit})', fontsize=14)
        ax.set_xlim(left=0)
    for ax, (prod, var, label, unit) in zip(bot, PROF):
        depth, rm = _load(prod, var)
        r_vel = rm('Vel')
        for run, color, rlabel in DECOMP:
            style = dict(lw=2.3, ls='--', marker='o', ms=3, markevery=4) if run == 'prior' else dict(lw=2.2)
            ax.plot(rm(run) - r_vel, depth, color=color, label=rlabel, **style)
        ax.set_xlabel(f'RMSE increase\nvs TPOSE-Vel ({unit})', fontsize=14)
    for ax, (_, _, label, _) in zip([*top, *bot], PROF * 2):
        ax.set_title(label, fontsize=13)
        ax.set_ylim(-315, 0)
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=13)
    top[0].set_ylabel('depth (m)', fontsize=14)
    bot[0].set_ylabel('depth (m)', fontsize=14)
    lims = [ax.get_xlim() for ax in bot[2:]]                  # TAO U/V: common x-range
    for ax in bot[2:]:
        ax.set_xlim(min(l[0] for l in lims), max(l[1] for l in lims))
    h, l = top[0].get_legend_handles_labels()
    sfigs[0].legend(h, l, loc='outside lower center', ncol=len(l), fontsize=14, frameon=True, framealpha=0.9)
    h, l = bot[0].get_legend_handles_labels()
    sfigs[1].legend(h, l, loc='outside lower center', ncol=4, fontsize=12, frameon=True, framealpha=0.9)
    c.label_panels([*top, *bot], loc=(0.0, 1.02), va='bottom')
    out = f'{c.FIGS}/error_and_decomp_profiles_sep2012.png'
    fig.savefig(out, dpi=150)
    print('wrote', out)


if __name__ == '__main__':
    if sys.argv[1:] == ['compute']:
        compute()
    plot()
