"""Show BPM / hybrid results on the real, curved lens.

All solvers (BPM, 2D FDTD, Meep, mode solver) compute the bent lens as a straight guide:
x = R theta along the lens, u = y - t_wg/2 across it (u > 0 outside / air side, u < 0
towards tear film and eye), with the bend in eps_eq = eps (1 + u/R)^2. This is a change
of coordinates, so every computed point (x, y) is one point of the real lens:

    theta = x / R,   r = R + u        (R = bend radius of the core centre)
    X = r sin(theta - theta_c),   Y = r cos(theta - theta_c) - R

r = R + u (not the exact R e^(u/R)) because the layers were placed at u = r - R in
the computation; with it every layer boundary lands at its physical radius.

Field values carry over unchanged, phase included: TE (Ez) is invariant under the
mapping. TM: H is invariant and E_phys = (r/R) E_mapped (gradient scales with R/r,
eps_phys = eps_eq (R/r)^2), so |E|^2 is multiplied by (r/R)^2 (at most ~3 % across
the 250 um core). Power through a cross-section is the same in both pictures.

    python -m common.curved_view results/bpm_validation/hybrid_curved_x400_L250_tilt20_dx40.npz
    python -m common.curved_view run.npz --x-range 380 660 --y-range -8 6 --log
    python -m common.curved_view hybrid.npz --phase          (complex FDTD field, if stored)

--phase shows the phase of the FDTD field with the fast carrier exp(i kx x) taken out
(kx estimated from the field itself), so phase fronts, the tilt of the zig-zag waves and
the scattered wave of a bead become visible; the full phase is that plus kx x.

Without --exaggerate the zoom panel stretches the transverse direction so the thin
layers are visible; the curvature at the window centre stays true (see to_lens).
"""
import argparse
import math
import os

import numpy as np


def to_lens(x_um, y_um, R_um, t_wg_um, x_c_um=0.0, exaggerate=1.0, y_c_um=None):
    """Computed coordinates (x along the lens, y across, core = 0..t_wg) -> real lens
    coordinates (X, Y) in um. Broadcasts x against y (pass x[:, None], y[None, :] for a
    mesh). The arc is centred at x_c (X = 0 there, Y = 0 on the core centre at x_c),
    convex upwards (air on top, eye below).

    exaggerate s > 1 stretches only the transverse distance around the depth y_c:
    r = R + (y_c - t_wg/2) + s (y - y_c). The radius at y_c and the curvature stay true."""
    x = np.asarray(x_um, dtype=float)
    y = np.asarray(y_um, dtype=float)
    yc = t_wg_um/2.0 if y_c_um is None else float(y_c_um)
    r = R_um + (yc - t_wg_um/2.0) + exaggerate*(y - yc)
    th = (x - x_c_um)/R_um
    return r*np.sin(th), r*np.cos(th) - R_um


def from_lens(X_um, Y_um, R_um, t_wg_um, x_c_um=0.0):
    """Inverse of to_lens (no exaggeration): real lens point -> computed (x, y)."""
    X = np.asarray(X_um, dtype=float)
    Yc = np.asarray(Y_um, dtype=float) + R_um
    r = np.hypot(X, Yc)
    return x_c_um + R_um*np.arctan2(X, Yc), r - R_um + t_wg_um/2.0


def intensity_factor(y_um, R_um, t_wg_um, pol):
    """Factor from computed |E|^2 to physical |E|^2: 1 for TE, (r/R)^2 for TM."""
    y = np.asarray(y_um, dtype=float)
    if str(pol).lower() not in ('p', 'tm'):
        return np.ones_like(y)
    return ((R_um + y - t_wg_um/2.0)/R_um)**2


def _block_reduce(a, axis, n, how='max'):
    """Reduce `a` along `axis` to about n samples (block max keeps thin peaks)."""
    m = a.shape[axis]
    if m <= n:
        return a, np.arange(m)
    k = int(math.ceil(m/n))
    cut = (m//k)*k
    a = np.moveaxis(a, axis, 0)[:cut]
    a = a.reshape(cut//k, k, *a.shape[1:])
    a = a.max(1) if how == 'max' else a.mean(1)
    idx = np.arange(cut//k)*k + k//2
    return np.moveaxis(a, 0, axis), idx


def _edges(v):
    """Cell edges around sample positions v (for pcolormesh with shading='flat')."""
    v = np.asarray(v, dtype=float)
    if len(v) < 2:
        return np.r_[v - 0.5, v + 0.5]
    m = 0.5*(v[1:] + v[:-1])
    return np.r_[2*v[0] - m[0], m, 2*v[-1] - m[-1]]


def load(path):
    """Read a run_bpm / run_hybrid npz into one dict of what the views need."""
    d = np.load(path)
    f = d.files
    out = dict(R=float(d['curved_R_um']), t=float(d['t_wg_um']), yb=float(d['stack_bottom_um']),
               pol=str(d['pol']), tilt=float(d['tilt_deg']), lam=float(d['lam_nm']), path=path)
    if 'bpm_I' in f:                       # hybrid file
        out['bpm'] = (d['bpm_x_um'], d['bpm_y_um'], d['bpm_I'])
        out['fdtd'] = (d['fdtd_x_um'], d['fdtd_y_um'], d['fdtd_I'])
        if 'fdtd_E' in f:
            out['fdtd_E'] = d['fdtd_E']
        if 'ret_I' in f:
            out['ret'] = (d['ret_x_um'], d['bpm_y_um'], d['ret_I'])
        if 'bead_x_um' in f and np.isfinite(float(d['bead_x_um'])):
            out['bead_x'] = float(d['bead_x_um'])
    else:
        out['bpm'] = (d['x_um'], d['y_um'], d['I'])
    if out['R'] <= 0:
        raise SystemExit(f'{path}: flat run (curved_R_um = 0), nothing to bend')
    return out


def _crop(x, y, I, xr, yr, nx, ny):
    mx = (x >= xr[0]) & (x <= xr[1])
    my = (y >= yr[0]) & (y <= yr[1])
    if not mx.any() or not my.any():
        return None
    x, y, I = x[mx], y[my], np.asarray(I[np.ix_(mx, my)], dtype=float)
    I, iy = _block_reduce(I, 1, ny)
    y = y[iy]
    I, ix = _block_reduce(I, 0, nx, how='mean')
    return x[ix], y, I


def view_map(R_um, t_wg_um, x_range, y_range, exaggerate=1.0):
    """Mapping used by one panel: to_lens centred on the window, shifted so that
    Y = 0 is the back surface of the core (y = 0, core / tear-film boundary) at the
    window centre and X = x at the window centre (X ~ x along the lens, as a chord).
    With exaggeration the Y axis is in stretched units (ticks show um)."""
    xc, yc = 0.5*(x_range[0] + x_range[1]), 0.5*(y_range[0] + y_range[1])
    mp = dict(R_um=R_um, t_wg_um=t_wg_um, x_c_um=xc, exaggerate=exaggerate, y_c_um=yc)
    Y0 = to_lens(xc, 0.0, **mp)[1]

    def f(x, y):
        X, Y = to_lens(x, y, **mp)
        return X + xc, Y - Y0
    return f


def draw(ax, run, x_range=None, y_range=None, exaggerate=1.0, log=False, phase=False,
         nx=900, ny=500, cmap='inferno', vmax=None):
    """Draw one curved view into a matplotlib axis. Returns the last QuadMesh."""
    R, t, yb, pol = run['R'], run['t'], run['yb'], run['pol']
    xb, yB, _ = run['bpm']
    xr = (float(xb[0]), float(xb[-1])) if x_range is None else x_range
    yr = (float(yB[0]), float(yB[-1])) if y_range is None else y_range
    tl = view_map(R, t, xr, yr, exaggerate)
    layers = []
    if phase:
        if 'fdtd_E' not in run:
            raise SystemExit('--phase needs a hybrid file with the complex FDTD field (fdtd_E)')
        xf, yf, _ = run['fdtd']
        E = run['fdtd_E']
        mx, my = (xf >= xr[0]) & (xf <= xr[1]), (yf >= yr[0]) & (yf <= yr[1])
        # remove the carrier exp(i kx x) (period ~0.6 um, would hide everything else):
        # kx from the phase advance between neighbouring columns, weighted by |E|^2
        Ew = E[mx]
        kx = np.angle(np.sum(Ew[1:]*np.conj(Ew[:-1])))/float(xf[1] - xf[0])
        env = Ew[:, my]*np.exp(-1j*kx*xf[mx])[:, None]
        ph = np.angle(env)
        I = np.abs(env)**2
        ph[I < 1e-6*I.max()] = np.nan          # no meaningful phase where there is no field
        layers.append((xf[mx], yf[my], ph, 'phase'))
        carrier = abs(kx)*run['lam']*1e-3/(2*np.pi)
    else:
        layers.append(run['bpm'] + ('I',))
        if 'ret' in run:
            layers.append(run['ret'] + ('I',))
        if 'fdtd' in run:
            layers.append(run['fdtd'] + ('I',))
    data = []
    for x, y, A, kind in layers:
        if kind == 'phase':
            c = (x, y, A)             # no block averaging of a phase map
            if len(x) > 3*nx or len(y) > 3*ny:
                c = (x[::max(1, len(x)//nx)], y[::max(1, len(y)//ny)],
                     A[::max(1, len(x)//nx), ::max(1, len(y)//ny)])
        else:
            c = _crop(x, y, A, xr, yr, nx, ny)
            if c is None:
                continue
            c = (c[0], c[1], c[2]*intensity_factor(c[1], R, t, pol)[None, :])
        data.append((c, kind))
    if not data:
        raise SystemExit('nothing in the chosen x / y range')
    if not phase and vmax is None:
        vmax = max(float(c[2].max()) for c, _ in data)
    qm = None
    for (x, y, A), kind in data:
        X, Y = tl(_edges(x)[:, None], _edges(y)[None, :])
        if kind == 'phase':
            ax.set_facecolor('0.8')
            qm = ax.pcolormesh(X, Y, np.ma.masked_invalid(A), cmap='twilight', vmin=-np.pi, vmax=np.pi,
                               shading='flat', rasterized=True)
        else:
            if log:
                A = np.log10(np.maximum(A/vmax, 1e-6))
                qm = ax.pcolormesh(X, Y, A, cmap=cmap, vmin=-6, vmax=0, shading='flat',
                                   rasterized=True)
            else:
                qm = ax.pcolormesh(X, Y, A, cmap=cmap, vmin=0, vmax=vmax, shading='flat',
                                   rasterized=True)
    # layer boundaries (core top/bottom, tear film / cornea) and the FDTD window
    xs = np.linspace(xr[0], xr[1], 400)
    for yy, ls in ((t, '-'), (0.0, '-'), (yb, '--')):
        if yr[0] <= yy <= yr[1]:
            X, Y = tl(xs, yy)
            ax.plot(X, Y, ls, color='w', lw=0.6, alpha=0.7)
    if 'fdtd' in run and not phase:
        xf, yf, _ = run['fdtd']
        a, b = max(xf[0], xr[0]), min(xf[-1], xr[1])
        c0, c1 = max(yf[0], yr[0]), min(yf[-1], yr[1])
        if a < b and c0 < c1:
            xx = np.linspace(a, b, 200)
            px = np.r_[xx, np.full(50, b), xx[::-1], np.full(50, a)]
            py = np.r_[np.full(200, c0), np.linspace(c0, c1, 50), np.full(200, c1),
                       np.linspace(c1, c0, 50)]
            X, Y = tl(px, py)
            ax.plot(X, Y, color='c', lw=0.8, label='FDTD window')
    if 'bead_x' in run and xr[0] <= run['bead_x'] <= xr[1]:
        X, Y = tl(run['bead_x'], -0.25)
        ax.plot(X, Y, 'o', mfc='none', mec='lime', ms=8, label='bead')
    ax.set_aspect('equal')
    ax.set_xlabel('X along the chord [um] (= x at the window centre)')
    if exaggerate == 1:
        ax.set_ylabel('Y [um] (0 = back surface of the core)')
    else:
        from matplotlib.ticker import FuncFormatter, MultipleLocator
        h = (yr[1] - yr[0])/5.0
        e = 10.0**math.floor(math.log10(h))
        step = min((m*e for m in (1, 2, 5, 10) if m*e >= h), default=h)
        ax.yaxis.set_major_locator(MultipleLocator(step*exaggerate))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v/exaggerate:g}'))
        ax.set_ylabel(f'Y [um, stretched x{exaggerate:g}]')
    note = '' if exaggerate == 1 else f', transverse x{exaggerate:g}'
    if phase:
        note += f', phase without the carrier (n_eff {carrier:.4f}); grey: |E|^2 < 1e-6 max'
    ax.set_title(f'x = {xr[0]:.0f}..{xr[1]:.0f} um on the lens (R = {R/1000:g} mm){note}',
                 fontsize=9)
    return qm


def auto_exaggerate(x_range, y_range, target=0.25):
    """Transverse stretch so the y window is ~`target` of the window length."""
    L = x_range[1] - x_range[0]
    h = y_range[1] - y_range[0]
    return max(1.0, round(target*L/h))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('npz', help='run_bpm or run_hybrid result (curved lens)')
    p.add_argument('--out', help='png (default: next to the npz, *_curved.png)')
    p.add_argument('--x-range', nargs=2, type=float, help='zoom window along the lens [um]')
    p.add_argument('--y-range', nargs=2, type=float,
                   help='zoom window across [um] (core = 0..t_wg, tear film < 0); '
                        'default: tear film +-6 um')
    p.add_argument('--exaggerate', type=float, help='transverse stretch of the zoom panel')
    p.add_argument('--log', action='store_true', help='log10 |E|^2 (6 decades)')
    p.add_argument('--phase', action='store_true',
                   help='zoom panel shows the phase of the complex FDTD field')
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run = load(a.npz)
    xb = run['bpm'][0]
    xr = tuple(a.x_range) if a.x_range else (float(xb[0]), float(xb[-1]))
    yr = tuple(a.y_range) if a.y_range else (run['yb'] - 6.0, 6.0)
    if a.phase and not a.x_range and 'fdtd' in run:
        xf = run['fdtd'][0]
        xr = (float(xf[0]), min(float(xf[0]) + 20.0, float(xf[-1])))
    s = a.exaggerate or auto_exaggerate(xr, yr)
    fig, ax = plt.subplots(2, 1, figsize=(12, 9))
    qm = draw(ax[0], run, log=a.log)
    fig.colorbar(qm, ax=ax[0], shrink=0.8,
                 label='log10 |E|^2 / max' if a.log else '|E|^2 (physical)')
    if a.x_range:                         # mark the zoom window in the overview
        for xx in xr:
            yB = run['bpm'][1]
            X, Y = view_map(run['R'], run['t'], (float(xb[0]), float(xb[-1])),
                            (float(yB[0]), float(yB[-1])))(np.array([xx, xx]),
                                                           np.array([yB[0], yB[-1]]))
            ax[0].plot(X, Y, 'y:', lw=1)
    qm = draw(ax[1], run, x_range=xr, y_range=yr, exaggerate=s, log=a.log, phase=a.phase)
    fig.colorbar(qm, ax=ax[1], shrink=0.8,
                 label='phase [rad]' if a.phase else
                 ('log10 |E|^2 / max' if a.log else '|E|^2 (physical)'))
    h, lb = ax[1].get_legend_handles_labels()
    if h:
        ax[1].legend(fontsize=8, loc='upper right')
    fig.suptitle(f'{os.path.basename(a.npz)}: {"TM" if run["pol"] == "p" else "TE"}, '
                 f'tilt {run["tilt"]:g} deg, {run["lam"]:g} nm', fontsize=10)
    fig.tight_layout()
    out = a.out or os.path.splitext(a.npz)[0] + ('_curved_phase.png' if a.phase else '_curved.png')
    fig.savefig(out, dpi=130)
    print('saved', out)
    return out


if __name__ == '__main__':
    main()
