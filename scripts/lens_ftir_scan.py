"""Frustrated total internal reflection in the contact lens: angle x aqueous-thickness scan.

Above the cornea's critical angle the guided light cannot tunnel; near and below it
(steep coupling, core angle >~ 19 deg incl. the beam divergence) part of every
tear-side reflection tunnels through the low-index aqueous film into the cornea. The
tunnelled fraction falls ~exp(-2 gamma d) with the film thickness d, so the light left
at the detectors depends on the aqueous THICKNESS, which the phase readout cannot see.

Per case (curved lens, 14 mm, TE, Gesund layers with --t-aqueous varied):
  P_core(x)  power left in the core along the lens (laser = 1)
  D1, D2, D3 detector footprints as in scripts/lens_sensitivity.py

    python scripts/lens_ftir_scan.py            # ~15 min on 22 CPUs
    python scripts/lens_ftir_scan.py --eval-only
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
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'scripts')):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(ROOT, 'results', 'lens_ftir')
TILTS = (20.0, 26.0, 29.0, 32.0, 35.0)          # in air; cornea critical ~34 deg
T_AQ = (3.5, 2.5, 1.5, 0.8)                     # aqueous thickness, um
X_DET = (13390.0, 13950.0)
X_D3 = 13950.0
BANDS = {'D1': (20.0, 70.0), 'D2': (180.0, 230.0), 'D3': (45.0, 205.0)}
PLANES = list(np.arange(X_DET[0], X_DET[1] + 0.1, 10.0))
Y_FINE_LO = -4.53


def run_case(job):
    tilt, taq = job
    sys.modules.setdefault('cupy', None)
    import run_bpm
    from common import bpm as B
    _gg = B.graded_grid

    def fixed_grid(lo, hi, segs, *aa, **kw):
        return _gg(lo, hi, [(Y_FINE_LO, segs[0][1])] + list(segs[1:]), *aa, **kw)
    B.graded_grid = fixed_grid
    argv = ['--geometry', 'lens', '--curved', '--length-um', '14000', '--vcsel-tilt',
            f'{tilt:g}', '--t-aqueous', f'{taq:g}', '--polarization', 's']
    a = run_bpm.build_parser().parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        c = run_bpm.prepare(a, quiet=True)
    bp = c['bp']
    r = bp.propagate(c['u0'], 14000.0, dx_um=a.bpm_dx_um, rec_dx_um=10.0,
                     regions=c['regions'], save_field=False, field_planes_um=PLANES,
                     progress=False, intensity='E')
    xs = sorted(r['fields'])
    I = np.array([bp.e_intensity(r['fields'][x]) for x in xs])
    det = {}
    for k in ('D1', 'D2'):
        m = (c['y'] >= BANDS[k][0]) & (c['y'] < BANDS[k][1])
        det[k] = float(np.trapezoid((I[:, m]*bp.w_real[m]).sum(1), xs))
    m = (c['y'] >= BANDS['D3'][0]) & (c['y'] < BANDS['D3'][1])
    det['D3'] = float((I[int(np.argmin(abs(np.array(xs) - X_D3)))][m]*bp.w_real[m]).sum())
    np.savez(os.path.join(OUT, f't{tilt:g}_aq{taq:g}.npz'), x=r['x_um'], P_total=r['P_total'],
             P_core=r['P_region']['core'], P_tear=r['P_region']['tear'],
             P_cornea=r['P_region']['cornea'], eta=c['eta'], th_core=c['th_core'],
             **{k: v for k, v in det.items()})
    return tilt, taq, r['runtime_s']


def evaluate():
    res = {}
    for tilt in TILTS:
        for taq in T_AQ:
            f = os.path.join(OUT, f't{tilt:g}_aq{taq:g}.npz')
            if not os.path.exists(f):
                continue
            d = np.load(f)
            res[f'{tilt:g}_{taq:g}'] = dict(
                tilt=tilt, t_aq=taq, th_core=float(np.degrees(d['th_core'])), eta=float(d['eta']),
                core_end=float(d['P_core'][-1]), core_rel=float(d['P_core'][-1]/d['P_core'][0]),
                D1=float(d['D1']), D2=float(d['D2']), D3=float(d['D3']))
    return res


def report(res):
    L = [f'{"tilt":>5s} {"core":>6s} {"t_aq":>5s} {"in core at 14 mm":>17s} {"loss dB/cm":>10s} '
         f'{"D3":>8s} {"D1/D2":>7s} {"dD3 vs 3.5um":>12s}']
    for tilt in TILTS:
        ref = res.get(f'{tilt:g}_3.5')
        for taq in T_AQ:
            r = res.get(f'{tilt:g}_{taq:g}')
            if not r:
                continue
            db = -10*np.log10(max(r['core_rel'], 1e-300))/1.4
            rel = r['D3']/ref['D3'] - 1 if ref else np.nan
            L.append(f'{tilt:5.0f} {r["th_core"]:6.2f} {taq:5.1f} {r["core_rel"]:17.4e} {db:10.3f} '
                     f'{r["D3"]:8.4f} {r["D1"]/r["D2"]:7.3f} {rel:+12.3e}')
    return '\n'.join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--workers', type=int, default=20)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    if not a.eval_only:
        jobs = [(t, d) for t in TILTS for d in T_AQ]
        t0 = time.time()
        with cf.ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
            for tilt, taq, rt in ex.map(run_case, jobs):
                print(f'  done tilt {tilt:g} aq {taq:g}  BPM {rt:.0f} s ({time.time() - t0:.0f} s)',
                      flush=True)
    res = evaluate()
    txt = report(res)
    print(txt)
    open(os.path.join(OUT, 'summary.txt'), 'w', encoding='utf-8').write(txt + '\n')
    json.dump(res, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
