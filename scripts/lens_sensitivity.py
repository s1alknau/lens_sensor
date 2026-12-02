"""Sensitivity of the contact-lens sensor to changes below the lens (2D BPM, curved lens).

Runs the 14 mm curved-lens BPM for a set of cases (reference, aqueous index changes,
lipid thickness, dry-eye scenarios, a temperature step of the PMMA core) in TE and TM,
keeps the COMPLEX field at the detector planes, and evaluates per case:

  D1 / D2  : |E|^2 integrated over the detector footprint (arc 13.39..13.95 mm from the
             facet, 50 um thick, 20 um from the tear-side / air-side surface)
             -> proxy of the power absorbed in the detector
  D3       : |E|^2 integrated over the end-fire face (160 um across the core, at 13.95 mm)
  phase    : overlap phase of the field over the D3 face relative to the reference case
             (per polarization) and the TE-TM differential phase
  pattern  : 1 - |overlap| (how much the transverse pattern changed)

The detectors are not inside the simulated lens (no perturbation); the numbers are the
light that would reach them. All runs use the same n_ref and the same y grid (the
tear-film fine zone is pinned to the reference case, Y_FINE_LO), so phase differences
are physical; with a grid that moves with the lipid thickness the TM phase picked up
grid noise of tens of mrad.

    python scripts/lens_sensitivity.py                 # run all cases (~10 min, 22 CPUs)
    python scripts/lens_sensitivity.py --eval-only     # re-evaluate saved runs
    LENS_SENS_CFG=rgp python scripts/lens_sensitivity.py   # rigid lens on the eye: no
        # lipid below, pre-lens tear film on top (--top-layers), with/without a 2 um
        # n = 1.31 cladding on top; plot: scripts/plot_lens_rgp.py
"""
import argparse
import concurrent.futures as cf
import contextlib
import io
import json
import os
import sys
import time

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')        # one thread per BPM worker

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# configuration (env LENS_SENS_CFG, inherited by the worker processes):
#   base = 850 nm, 20 deg tilt in air;  l940 = 940 nm;  t28 = 28 deg tilt in air (18.4 deg in the core; 35 deg would let the
#   divergent beam tunnel through the aqueous into the cornea, critical angle 68 deg)
#   rgp / rgp28 = rigid lens on the eye (literature): no lipid under the lens, a thick
#   post-lens aqueous film (10-100 um -> semi-infinite for the evanescent field), the
#   pre-lens tear film (aqueous + lipid) on top instead of air; 20 / 28 deg tilt
CONFIGS = {'base': (850.0, 20.0), 'l940': (940.0, 20.0), 't28': (850.0, 28.0),
           'rgp': (850.0, 20.0), 'rgp28': (850.0, 28.0)}
CFG = os.environ.get('LENS_SENS_CFG', 'base')
LAM, TILT = CONFIGS[CFG]
OUT = os.path.join(ROOT, 'results', 'lens_sensitivity', '' if CFG == 'base' else CFG)
BASE = ['--geometry', 'lens', '--curved', '--length-um', '14000', '--vcsel-tilt', f'{TILT:g}',
        '--lambda-nm', f'{LAM:g}']


def _indices():
    import math
    from common.physics import n_at, tear_index_at
    n_wg = float(np.real(n_at('pmma', LAM)))
    n_aq = float(np.real(tear_index_at(1.336, LAM)))     # Gesund, as run_simulation
    th = math.asin(math.sin(math.radians(TILT))/n_wg)
    return n_aq, n_wg, n_wg*math.cos(th)


N_AQ, N_WG, N_REF = _indices()       # aqueous, PMMA, BPM reference index of this config
DNDT = -1.2e-4                       # PMMA thermo-optic coefficient, 1/K

# detector geometry (kontaktlinse/config.py), BPM coordinates: y = 0 tear-side surface
X_DET = (13390.0, 13950.0)           # arc distance of D1/D2 from the facet, um
X_D3 = 13950.0
BANDS = {'D1': (20.0, 70.0), 'D2': (180.0, 230.0), 'D3': (45.0, 205.0)}
Y_FINE_LO = -4.53                    # fine-grid start of the reference (yb - 0.5)
PLANES = list(np.arange(X_DET[0], X_DET[1] + 0.1, 10.0))

CASES = {                            # name: (extra args, description[, reference case])
    'ref':        ([], 'Gesund (Referenz)'),
    'naq+1e-3':   (['--n-aqueous', f'{N_AQ + 1e-3:.10f}'], 'n_aq +0.001'),
    'naq-1e-3':   (['--n-aqueous', f'{N_AQ - 1e-3:.10f}'], 'n_aq -0.001'),
    'naq+2e-4':   (['--n-aqueous', f'{N_AQ + 2e-4:.10f}'], 'n_aq +0.0002 (Osmolaritaet)'),
    'lip0':       (['--t-lipid', '0.001'], 'Lipid 1 nm'),
    'lip10':      (['--t-lipid', '0.010'], 'Lipid 10 nm'),
    'lip45':      (['--t-lipid', '0.045'], 'Lipid 45 nm'),
    'lip60':      (['--t-lipid', '0.060'], 'Lipid 60 nm'),
    'DED':        (['--scenario', 'DED'], 'Szenario DED'),
    'Hyperosm':   (['--scenario', 'Hyperosmolar'], 'Szenario Hyperosmolar'),
    'dT+0.1K':    (['--wg-n', f'{N_WG + 0.1*DNDT:.10f}'], 'PMMA +0.1 K'),
}

RGP = CFG.startswith('rgp')
TOP_FINE_HI = 5.5                    # rgp: fine zone above the core, um (>= top stack + 0.5)
Y_TOP_HI = 12.0                      # rgp: domain top above the core, um (pinned)


def _bot(n):                         # post-lens film: no lipid, aqueous down to the PML
    v = f'{n:.10f}'
    return ['--t-lipid', '0', '--n-aqueous', v, '--n-mucin', v, '--n-cornea', v]


def _top(film_um=2.5, n_film=None, lipid=True, clad=False):
    L = (['Clad:2:1.31'] if clad else []) + ([f'Tear:{film_um:g}:{n_film or N_AQ:.10f}']
                                             if film_um else [])
    L += ['Lipid:0.05:lipid'] if (lipid and film_um) else []
    return ['--top-layers', ','.join(L) if L else 'none']


if RGP:
    _dT = ['--wg-n', f'{N_WG + 0.1*DNDT:.10f}']
    CASES = {
        'ref':          (_bot(N_AQ) + _top(), 'RGP: unten Aqueous, oben Tränenfilm 2,5 um + Lipid'),
        'naq_bot+1e-3': (_bot(N_AQ + 1e-3) + _top(), 'unten n_aq +0,001'),
        'naq_top+1e-3': (_bot(N_AQ) + _top(n_film=N_AQ + 1e-3), 'oben (Vorlinsenfilm) n +0,001'),
        'top_thin':     (_bot(N_AQ) + _top(film_um=0.5), 'Vorlinsenfilm 0,5 um (Verdunstung)'),
        'top_dry':      (_bot(N_AQ) + _top(film_um=0), 'Vorlinsenfilm aufgerissen (Luft)'),
        'prot2nm':      (_bot(N_AQ) + _top() + ['--t-lipid', '0.002', '--n-lipid', '1.45'],
                         'Proteinablagerung 2 nm (n 1,45) unten'),
        'dT+0.1K':      (_bot(N_AQ) + _top() + _dT, 'PMMA +0,1 K'),
        'clad_ref':     (_bot(N_AQ) + _top(clad=True), 'mit 2 um Abschirmschicht n 1,31 oben',
                         'clad_ref'),
        'clad_naq_bot': (_bot(N_AQ + 1e-3) + _top(clad=True), 'Abschirmung: unten n_aq +0,001',
                         'clad_ref'),
        'clad_naq_top': (_bot(N_AQ) + _top(n_film=N_AQ + 1e-3, clad=True),
                         'Abschirmung: oben n +0,001', 'clad_ref'),
        'clad_dry':     (_bot(N_AQ) + _top(film_um=0, clad=True),
                         'Abschirmung: Vorlinsenfilm aufgerissen', 'clad_ref'),
        'clad_dT+0.1K': (_bot(N_AQ) + _top(clad=True) + _dT, 'Abschirmung: PMMA +0,1 K',
                         'clad_ref'),
    }


def ref_of(case):
    return CASES[case][2] if len(CASES[case]) > 2 else 'ref'


def argv_of(case, pol):
    return BASE + ['--polarization', pol, '--bpm-n-ref', f'{N_REF:.12f}'] + CASES[case][0]


def run_case(job):
    case, pol = job
    sys.modules.setdefault('cupy', None)
    import run_bpm
    from common import bpm as B
    _gg = B.graded_grid

    def fixed_grid(lo, hi, segs, *aa, **kw):      # same nodes for every case: the fine
        segs = [(Y_FINE_LO, segs[0][1])] + list(segs[1:])   # tear-film zone is pinned
        if RGP:                                   # and (rgp) the pre-lens film zone + top
            t = segs[1][0] + 0.5
            segs[1] = (t - 0.5, t + TOP_FINE_HI)
            hi = t + Y_TOP_HI
        return _gg(lo, hi, segs, *aa, **kw)
    B.graded_grid = fixed_grid
    a = run_bpm.build_parser().parse_args(argv_of(case, pol))
    with contextlib.redirect_stdout(io.StringIO()):
        c = run_bpm.prepare(a, quiet=True)
    bp = c['bp']
    r = bp.propagate(c['u0'], 14000.0, dx_um=a.bpm_dx_um, rec_dx_um=50.0,
                     regions=c['regions'], save_field=False, field_planes_um=PLANES,
                     progress=False, intensity='E')
    xs = sorted(r['fields'])
    U = np.array([r['fields'][x] for x in xs])
    I = np.array([bp.e_intensity(u) for u in U])
    out = os.path.join(OUT, f'{case}_{pol}.npz')
    np.savez(out, x_planes=np.array(xs), y=c['y'], w=bp.w_real, U=U.astype(np.complex64),
             I=I.astype(np.float32), eps=bp.eps, x_rec=r['x_um'], P_total=r['P_total'],
             P_core=r['P_region']['core'], P_tear=r['P_region']['tear'],
             eta=c['eta'], n_ref=c['n_ref'], runtime_s=r['runtime_s'])
    return case, pol, r['runtime_s']


def band(y, lo, hi):
    return (y >= lo) & (y < hi)


def evaluate():
    res = {}
    for pol in ('s', 'p'):
        for case in CASES:
            f = os.path.join(OUT, f'{case}_{pol}.npz')
            fr = os.path.join(OUT, f'{ref_of(case)}_{pol}.npz')
            if not (os.path.exists(f) and os.path.exists(fr)):
                continue
            ref = np.load(fr)
            d = np.load(f)
            y, w, x = d['y'], d['w'], d['x_planes']
            det = {}
            for k in ('D1', 'D2'):
                m = band(y, *BANDS[k])
                det[k] = float(np.trapezoid((d['I'][:, m]*w[m]).sum(1), x))
            i3 = int(np.argmin(abs(x - X_D3)))
            m3 = band(y, *BANDS['D3'])
            det['D3'] = float((d['I'][i3, m3]*w[m3]).sum())
            # overlap with the reference on the D3 face (same grid -> plain sum; lipid
            # cases with an older, moved grid -> interpolate)
            u = d['U'][i3].astype(complex)
            ur = ref['U'][i3].astype(complex)
            if len(d['y']) != len(ref['y']) or not np.allclose(d['y'], ref['y']):
                u = (np.interp(ref['y'], y, u.real) + 1j*np.interp(ref['y'], y, u.imag))
            yr, wr = ref['y'], ref['w']
            mr = band(yr, *BANDS['D3'])
            ov = (np.conj(ur[mr])*u[mr]*wr[mr]).sum()
            nrm = np.sqrt((abs(ur[mr])**2*wr[mr]).sum()*(abs(u[mr])**2*wr[mr]).sum())
            # whole-core overlap phase (all modes) for comparison
            mc = band(yr, 0.0, 250.0)
            ovc = (np.conj(ur[mc])*u[mc]*wr[mc]).sum()
            res[(case, pol)] = dict(**det, phi=float(np.angle(ov)), pattern=float(1 - abs(ov)/nrm),
                                   phi_core=float(np.angle(ovc)),
                                   P_core=float(d['P_core'][-1]), tear_ratio=float(
                                       np.mean(d['P_tear']/np.maximum(d['P_core'], 1e-300))))
    return res


def report(res):
    lines = []
    hdr = (f'{"Fall":10s} {"pol":3s} {"D1":>9s} {"D2":>9s} {"D3":>9s} {"dD1/D1":>9s} '
           f'{"dD2/D2":>9s} {"dD3/D3":>9s} {"d(D1/D2)":>9s} {"phi D3":>9s} {"phi core":>9s} '
           f'{"pattern":>9s}')
    lines.append(hdr)
    for pol in ('s', 'p'):
        for case in CASES:
            if (case, pol) not in res or (ref_of(case), pol) not in res:
                continue
            r, r0 = res[(case, pol)], res[(ref_of(case), pol)]
            q = (r['D1']/r['D2'])/(r0['D1']/r0['D2']) - 1
            lines.append(f'{case:10s} {"TE" if pol == "s" else "TM":3s} {r["D1"]:9.4f} {r["D2"]:9.4f} '
                         f'{r["D3"]:9.4f} {r["D1"]/r0["D1"] - 1:+9.2e} {r["D2"]/r0["D2"] - 1:+9.2e} '
                         f'{r["D3"]/r0["D3"] - 1:+9.2e} {q:+9.2e} {1e3*r["phi"]:+9.2f} '
                         f'{1e3*r["phi_core"]:+9.2f} {r["pattern"]:9.2e}')
    lines.append('')
    lines.append('Differential phase TM - TE on the D3 face (mrad), and per 0.001 RIU / per K:')
    for case in CASES:
        if (case, 's') in res and (case, 'p') in res:
            dphi = res[(case, 'p')]['phi'] - res[(case, 's')]['phi']
            lines.append(f'  {case:10s} {1e3*dphi:+9.3f}   ({CASES[case][1]})')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--workers', type=int, default=18)
    ap.add_argument('--cases', nargs='*', default=None)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    if not a.eval_only:
        jobs = [(c, p) for c in (a.cases or CASES) for p in ('s', 'p')]
        t0 = time.time()
        with cf.ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
            for case, pol, rt in ex.map(run_case, jobs):
                print(f'  done {case:10s} {pol}  BPM {rt:.0f} s  ({time.time() - t0:.0f} s)',
                      flush=True)
    res = evaluate()
    txt = report(res)
    print(txt)
    with open(os.path.join(OUT, 'summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write(txt + '\n')
    with open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8') as fh:
        json.dump({f'{k[0]}_{k[1]}': v for k, v in res.items()}, fh, indent=1)


if __name__ == '__main__':
    main()
