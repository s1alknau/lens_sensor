"""Plot of the rigid-lens configurations (scripts/lens_sensitivity.py, LENS_SENS_CFG=rgp/rgp28):
TM-TE differential phase at the D3 face per case, without and with the top cladding."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'results', 'lens_sensitivity')
CASES = [('naq_bot+1e-3', 'clad_naq_bot', 'Signal: n_aq unter der Linse +0,001'),
         ('prot2nm', None, 'Proteinablagerung 2 nm unten'),
         ('dT+0.1K', 'clad_dT+0.1K', 'PMMA +0,1 K'),
         ('naq_top+1e-3', 'clad_naq_top', 'Vorlinsenfilm: n +0,001'),
         ('top_thin', None, 'Vorlinsenfilm 2,5 → 0,5 µm'),
         ('top_dry', 'clad_dry', 'Vorlinsenfilm aufgerissen')]
COL = {'ohne': '#eb6834', 'mit': '#2a78d6'}
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, (cfg, title) in zip(axs, (('rgp', '20° Einkopplung'), ('rgp28', '28° Einkopplung'))):
    r = json.load(open(os.path.join(D, cfg, 'summary.json')))
    d = lambda k: abs(1e3*(r[k + '_p']['phi'] - r[k + '_s']['phi']))  # noqa: E731
    y = np.arange(len(CASES))
    a = [d(c) for c, _, _ in CASES]
    b = [d(cc) if cc else np.nan for _, cc, _ in CASES]
    ax.barh(y + 0.2, np.maximum(a, 1e-3), 0.38, color=COL['ohne'], label='ohne Abschirmung')
    ax.barh(y - 0.2, np.maximum(b, 1e-3), 0.38, color=COL['mit'], label='mit 2 µm Abschirmung (n 1,31)')
    for yi, v, w in zip(y, a, b):
        ax.text(max(v, 1e-3)*1.15, yi + 0.2, f'{v:.3g}', va='center', fontsize=8, color='#0b0b0b')
        if not np.isnan(w):
            lab = f'{w:.2g}' if w >= 1e-2 else '< 0,01 (abgeschirmt)'
            ax.text(max(w, 1e-2)*1.15, yi - 0.2, lab, va='center', fontsize=8, color='#0b0b0b')
    ax.axvline(a[0], color='#52514e', lw=1, ls='--')
    ax.set_xscale('log'); ax.set_xlim(1e-2, 2e4)
    ax.set_yticks(y, [t for _, _, t in CASES]); ax.invert_yaxis()
    ax.set(xlabel='|TM − TE| an D3 (mrad), log', title=title)
    ax.grid(axis='x', color='#e4e3df', lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axs[0].legend(frameon=False, fontsize=9, loc='lower right')
fig.suptitle('Formstabile Linse: kein Lipid unten, Vorlinsen-Tränenfilm oben — '
             'Signal (gestrichelt) gegen Störgrößen')
fig.tight_layout()
out = os.path.join(D, 'rgp_sensitivity.png')
fig.savefig(out, dpi=130)
print(out)
