"""Plot of results/lens_ftir/summary.json (scripts/lens_ftir_scan.py)."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'results', 'lens_ftir')
r = json.load(open(os.path.join(D, 'summary.json')))
COL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
tilts = sorted({v['tilt'] for v in r.values()})
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for a in ax:
    a.grid(color='#e4e3df', lw=0.6); a.set_axisbelow(True)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
for t, c in zip(tilts, COL):
    rows = sorted((v for v in r.values() if v['tilt'] == t), key=lambda v: v['t_aq'])
    ref = [v for v in rows if v['t_aq'] == 3.5][0]
    d = [v['t_aq'] for v in rows]
    lab = f'{t:g}° Luft ({rows[0]["th_core"]:.1f}° Kern)'
    ax[0].semilogy(d, [max(1 - v['D3']/ref['D3'], 1e-9) for v in rows], '-o', color=c, lw=2, ms=6, label=lab)
    ax[1].plot(d, [-10*np.log10(v['core_rel'])/1.4 for v in rows], '-o', color=c, lw=2, ms=6, label=lab)
ax[0].axhline(1e-3, color='#52514e', lw=1, ls='--')
ax[0].text(2.6, 1.3e-3, 'typ. Intensitätsrauschen 0,1 %', color='#52514e', fontsize=9)
ax[0].set(xlabel='Aqueous-Dicke (µm)  (+0,5 µm Mucin)', ylabel='Signalabnahme D3 vs. 3,5 µm',
          title='Frustrierte TIR: D3 reagiert auf die Filmdicke', ylim=(1e-9, 0.2))
ax[1].set(xlabel='Aqueous-Dicke (µm)', ylabel='Verlust im Kern (dB/cm)',
          title='Preis: Leitungsverlust über 14 mm')
ax[0].legend(frameon=False, fontsize=9)
ax[1].legend(frameon=False, fontsize=9)
fig.suptitle('Kontaktlinse 14 mm, 2D-BPM gekrümmt, TE: Winkel-Scan nahe dem Grenzwinkel zur Hornhaut (34° Luft)')
fig.tight_layout()
out = os.path.join(D, 'ftir_scan.png')
fig.savefig(out, dpi=130)
print(out)
