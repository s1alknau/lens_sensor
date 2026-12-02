"""Plot of results/lens_sensitivity/summary.json (scripts/lens_sensitivity.py)."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'results', 'lens_sensitivity')
r = json.load(open(os.path.join(D, 'summary.json')))
TE, TM, INK, MUTED = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e'
ph = lambda k, p: 1e3*r.get(f'{k}_{p}', {}).get('phi', float('nan'))   # noqa: E731

lip = [(1, 'lip0'), (10, 'lip10'), (30, 'ref'), (45, 'lip45'), (60, 'lip60')]
naq = [(-1.0, 'naq-1e-3'), (0.0, 'ref'), (0.2, 'naq+2e-4'), (1.0, 'naq+1e-3')]

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a in ax:
    a.grid(color='#e4e3df', lw=0.6); a.set_axisbelow(True)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
x = [t for t, _ in lip]
ax[0].plot(x, [ph(k, 's') for _, k in lip], '-o', color=TE, lw=2, ms=6, label='TE')
ax[0].plot(x, [ph(k, 'p') for _, k in lip], '-o', color=TM, lw=2, ms=6, label='TM')
ax[0].set(xlabel='Lipiddicke (nm)', ylabel='Phase an D3 (mrad)',
          title='Absolute Phase vs. Lipid\n(PMMA +0,1 K: -1267 mrad)')
ax[0].legend(frameon=False)
ax[1].plot(x, [ph(k, 'p') - ph(k, 's') for _, k in lip], '-o', color=INK, lw=2, ms=6)
ax[1].set(xlabel='Lipiddicke (nm)', ylabel='TM - TE (mrad)', title='Differenzphase vs. Lipid')
xn = [d for d, _ in naq]
ax[2].plot(xn, [ph(k, 'p') - ph(k, 's') for _, k in naq], '-o', color=INK, lw=2, ms=6)
dT = ph('dT+0.1K', 'p') - ph('dT+0.1K', 's')
ax[2].axhspan(-abs(10*dT), abs(10*dT), color='#e4e3df', alpha=0.8, lw=0)
ax[2].text(-0.95, abs(10*dT) + 0.1, f'Drift bei 1 K: {10*dT:+.2f} mrad', color=MUTED, fontsize=9)
ax[2].set(xlabel='Δn Aqueous (10⁻³ RIU)', ylabel='TM - TE (mrad)',
          title='Differenzphase vs. Aqueous-Index')
fig.suptitle('Kontaktlinse 14 mm, 2D-BPM gekrümmt: Phase am D3-Querschnitt relativ zu "Gesund"',
             color=INK)
fig.tight_layout()
out = os.path.join(D, 'sensitivity.png')
fig.savefig(out, dpi=130)
print(out)
