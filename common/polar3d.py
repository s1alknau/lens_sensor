"""3D field in the lens from 2D BPM runs: rotational (angular-momentum) decomposition
about the source.

Why it is exact
---------------
A planar layer stack (layers in y) is unchanged by any rotation about an axis along y;
a stack of concentric spherical shells (the curved lens, conformal mapping as in
common/bpm.py) is unchanged by any rotation about an axis through the sphere centre.
Take that axis through the source point S (the VCSEL waist, x = x_c on the central
line). With the azimuth alpha about it (alpha = 0: +x, the lens direction; alpha > 0
towards +z) the scalar field separates exactly:

    psi(s, y, alpha) = sum_m psi_m(s, y) exp(i m alpha)

s = distance from S along the lens (flat: polar radius; sphere: geodesic, the arc on
the core-centre sphere). Each psi_m solves a 2D problem in (s, y), i.e. the existing 2D
BPM with x -> s and the y-uniform extra term

    d_eps_m(s) = -(m^2 - 1/4) / (k0 rho(s))^2,    rho = s (flat), R sin(s/R) (sphere)

(in the mapped coordinates the factor (r/R)^2 of the conformal mapping cancels the r
in rho exactly, so the term does not depend on y), and

    psi_m = w_m / sqrt(rho(s) r/R),      r = R + y - t_wg/2  (flat: r/R = 1)

where w_m is the BPM field. Derivation: Helmholtz in cylindrical (flat) or spherical
(sphere) coordinates about the axis; substituting psi = w/sqrt(...) removes the first
derivatives and leaves -(m^2 - 1/4)/rho^2 (the 1/(4r^2) of the sphere is already part of
the 2D polar operator that the mapping represents).
Approximations: scalar (TM: polarisation mixing ~ (m/k0 rho)^2), one-way BPM per m, the
lens rim is ignored (the facet is only met near S, the far rim beyond the sensor).

Near the source the 3D field is the separable one (2D BPM x lateral Gaussian beam),
which is used to start the decomposition at s = s0 (tens of um, where the coupling
has had no effect yet): psi on the circle s = s0 -> FFT over alpha -> psi_m(s0, y).

Far from the source psi_m differ only by constant phases (d_eps_m -> 0), so each
direction alpha carries the 2D solution along its own ray:

    psi(s, y, alpha) ~= u2D(s, y) exp(i kb s) h(s, alpha)          ("fast" method)

with h the lateral beam profile in polar form. Lines of equal tear-film hit are then
circles around the source (geodesic circles on the sphere), not straight lines x =
const as in the separable z model. mode_sum() is the reference, fast_field() the cheap
form; validate_* in tests/test_polar3d.py compare both.
"""
import math

import numpy as np


# ---------------------------------------------------------------------------- geometry
def rho_of(s_um, R_um=None):
    """Distance from the rotation axis on the reference surface (flat: s)."""
    s = np.asarray(s_um, dtype=float)
    return s if not R_um else R_um*np.sin(s/R_um)


def geodesic(x_um, z_um, R_um=None, x_c_um=0.0):
    """Lens-surface coordinates (x along the central line, z lateral, geodesic on the
    sphere) -> (s, alpha) about the source at x_c."""
    x = np.asarray(x_um, dtype=float) - x_c_um
    z = np.asarray(z_um, dtype=float)
    if not R_um:
        return np.hypot(x, z), np.arctan2(z, x)
    a, b = x/R_um, z/R_um                       # legs of a right spherical triangle
    s = R_um*np.arccos(np.clip(np.cos(a)*np.cos(b), -1, 1))
    return s, np.arctan2(np.tan(b), np.sin(a))


def lens_point(s_um, alpha, R_um=None, x_c_um=0.0):
    """Inverse of geodesic(): (s, alpha) -> lens-surface (x, z)."""
    s = np.asarray(s_um, dtype=float)
    al = np.asarray(alpha, dtype=float)
    if not R_um:
        return x_c_um + s*np.cos(al), s*np.sin(al)
    c = s/R_um
    b = np.arcsin(np.clip(np.sin(c)*np.sin(al), -1, 1))
    a = np.arctan2(np.sin(c)*np.cos(al), np.cos(c))   # tan a = tan c cos(alpha)
    return x_c_um + R_um*a, R_um*b


def r_over_R(y_um, t_wg_um, R_um=None):
    y = np.asarray(y_um, dtype=float)
    return np.ones_like(y) if not R_um else 1.0 + (y - t_wg_um/2.0)/R_um


# ----------------------------------------------------------------- lateral Gaussian beam
class Lateral:
    """Lateral (z) Gaussian beam of the VCSEL inside the lens, paraxial with kb (the
    same model as bpm.z_beam_width): waist w0z a distance d before the facet in air,
    q = n_ref (d - i zR_air) at the facet, then free (flat) or great-circle ABCD
    (sphere). Normalised so that int |h|^2 dz = 1 (h carries no exp(i kb x))."""

    def __init__(self, lam_nm, n_ref, waist_z_um, distance_um=0.0, R_um=None):
        self.lam = lam_nm/1000.0
        self.kb = 2*math.pi/self.lam*n_ref
        zr = math.pi*waist_z_um**2/self.lam
        self.q_in = n_ref*complex(float(distance_um), -zr)
        self.R = R_um
        self.norm = (math.sqrt(math.pi/2.0)*waist_z_um)**-0.5

    def abcd(self, x_um):
        x = np.asarray(x_um, dtype=float)
        if not self.R:
            return np.ones_like(x), x, np.zeros_like(x)
        a = np.cos(x/self.R)
        return a, self.R*np.sin(x/self.R), -np.sin(x/self.R)/self.R

    def q(self, x_um):
        a, b, c = self.abcd(x_um)
        return (a*self.q_in + b)/(c*self.q_in + a)

    def h(self, x_um, z_um):
        """Lateral factor at (x, z) (lens-surface coordinates)."""
        a, b, _ = self.abcd(x_um)
        q = self.q(x_um)
        return self.norm/np.sqrt(a + b/self.q_in)*np.exp(1j*self.kb*np.asarray(z_um)**2/(2*q))

    def h_polar(self, s_um, alpha):
        """Lateral factor in polar form about the source (fast method): h at x = s, with
        the lateral arc l = rho(s) alpha, minus the phase kb l^2/(2 q_point) that the
        polar distance s already contains (q_point = s flat, R tan(s/R) sphere)."""
        s = np.asarray(s_um, dtype=float)
        ell = rho_of(s, self.R)*np.asarray(alpha, dtype=float)
        qpt = s if not self.R else self.R*np.tan(s/self.R)
        qpt = np.where(qpt == 0, np.inf, qpt)                    # at the source itself
        return self.h(s, ell)*np.exp(-1j*self.kb*ell**2/(2*qpt))


# ----------------------------------------------------------------- mode decomposition
def alpha_grid(n=2048):
    return 2*np.pi*np.arange(n)/n - np.pi


def arc_input(bp, planes, s0_um, alpha, lateral, t_wg_um, R_um=None, x_c_um=0.0):
    """Separable 3D field on the circle s = s0 about the source: psi(alpha, y) =
    u2D(x, y) exp(i kb x) h(x, z) at the lens point (x, z) of (s0, alpha).
    planes: dict {x: complex u(y)} of the 2D BPM around x = s0 (linear interpolation in
    x between them; outside their x range the field is taken as 0).
    Returns (idx, psi): the alpha indices with field and psi on those rows only."""
    xs = np.array(sorted(planes))
    U = np.array([planes[k] for k in xs])
    x, z = lens_point(s0_um, alpha, R_um, x_c_um)
    idx = np.nonzero((x >= xs[0] - 1e-9) & (x <= xs[-1] + 1e-9))[0]
    psi = np.zeros((len(idx), bp.N), dtype=np.complex128)
    for r, i in enumerate(idx):
        j = int(np.clip(np.searchsorted(xs, x[i]) - 1, 0, len(xs) - 2))
        f = (x[i] - xs[j])/(xs[j + 1] - xs[j])
        u = (1 - f)*U[j] + f*U[j + 1]
        psi[r] = u*np.exp(1j*bp.kb*x[i])*lateral.h(x[i], z[i])
    return idx, psi


def project_modes(psi, alpha, n_alpha, m_max=400, tol=1e-5):
    """Rows psi(alpha_k, y) (zero on all other rows of a uniform grid of n_alpha points
    over 2 pi) -> {m: psi_m(y)} with psi = sum_m psi_m exp(i m alpha), |m| <= m_max,
    modes below tol of the largest dropped."""
    m = np.arange(-m_max, m_max + 1)
    E = np.exp(-1j*np.outer(m, np.asarray(alpha)))/n_alpha
    C = E @ psi
    amp = np.abs(C).max(1)
    if amp[0] > tol*amp.max() or amp[-1] > tol*amp.max():
        raise ValueError('m_max too small for this field')
    return {int(mm): C[k] for k, mm in enumerate(m) if amp[k] > tol*amp.max()}


def run_mode(bp, m, w0, s0_um, planes_um, dx_um, R_um=None, x_c_um=0.0, y_keep=None):
    """Propagate one rotational mode m from s0 with d_eps_m(s); returns {s: w(y)}."""
    k0 = bp.k0
    planes = sorted(float(p) for p in planes_um)
    out = {}
    w = np.asarray(w0, dtype=np.complex128).copy()
    s = float(s0_um)
    sel = slice(None) if y_keep is None else y_keep
    while planes and planes[0] <= s + 1e-9:
        out[planes.pop(0)] = w[sel].copy()
    try:
        while planes:
            h = min(dx_um, planes[0] - s) if planes[0] - s > 1e-9 else dx_um
            sm = s + 0.5*h - x_c_um
            bp.set_eps_shift(-(m*m - 0.25)/(k0*float(rho_of(sm, R_um)))**2)
            w = bp.step(w, h)
            s += h
            while planes and planes[0] <= s + 1e-9:
                out[planes.pop(0)] = w[sel].copy()
    finally:
        bp.set_eps_shift(0.0)
    return out


def start_fields(bp, modes, s0_um, t_wg_um, R_um=None, x_c_um=0.0):
    """psi_m(s0, y) -> BPM start fields w_m = psi_m sqrt(rho r/R) exp(-i kb s0)."""
    f = np.sqrt(float(rho_of(s0_um - x_c_um, R_um))*r_over_R(bp.y, t_wg_um, R_um))
    return {m: p*f*np.exp(-1j*bp.kb*s0_um) for m, p in modes.items()}


def synthesize(bp, W, s_um, alpha, t_wg_um, R_um=None, x_c_um=0.0, y_idx=None):
    """sum over m at one s: W = {m: w_m(y)} -> psi(alpha, y) (3D field)."""
    y = bp.y if y_idx is None else bp.y[y_idx]
    f = np.sqrt(float(rho_of(s_um - x_c_um, R_um))*r_over_R(y, t_wg_um, R_um))
    psi = np.zeros((len(alpha), len(y)), dtype=np.complex128)
    for m, w in W.items():
        psi += np.exp(1j*m*np.asarray(alpha))[:, None]*w[None, :]
    return psi*np.exp(1j*bp.kb*s_um)/f[None, :]


def fast_field(bp, u2d, s_um, alpha, lateral, t_wg_um=0.0, y_um=None):
    """Fast method at one s: psi = u2D(s, y) exp(i kb s) h_polar(s, alpha) / sqrt(r/R)
    (the last factor, sphere only, is the 3D <-> 2D-polar amplitude relation across
    the shell, at most ~1 % over the core; y_um = the y of u2d if it is a subset)."""
    y = bp.y if y_um is None else np.asarray(y_um)
    f = 1.0/np.sqrt(r_over_R(y, t_wg_um, lateral.R))
    return (lateral.h_polar(s_um, np.asarray(alpha))[:, None]*(np.asarray(u2d)*f)[None, :]
            *np.exp(1j*bp.kb*s_um))


def intensity_map(I_probe_of_s, x_um, z_um, lateral, x_c_um=0.0, model='polar',
                  y_um=None, t_wg_um=0.0):
    """3D |E|^2 at one depth on the lens surface grid (x, z) [1/um^2 per W of laser,
    with the 2D intensity in 1/um per W], from the 2D BPM intensity I(s) at that depth
    (callable, e.g. np.interp on the stored probe line).

    model 'polar'    : I2D(s) |h_polar(s, alpha)|^2 with (s, alpha) about the source
                       (validated against the exact rotational mode sum),
          'separable': I2D(x) |h(x, z)|^2, the earlier z model (straight hit lines).
    y_um: depth of the line (sphere: |E|^2 / (r/R), see fast_field)."""
    X, Z = np.meshgrid(np.asarray(x_um, float), np.asarray(z_um, float), indexing='ij')
    if model == 'separable':
        return I_probe_of_s(X)*np.abs(lateral.h(X - x_c_um, Z))**2
    s, al = geodesic(X, Z, lateral.R, x_c_um)
    f = 1.0 if y_um is None else 1.0/float(r_over_R(y_um, t_wg_um, lateral.R))
    return f*I_probe_of_s(s + x_c_um)*np.abs(lateral.h_polar(s, al))**2


# ------------------------------------------------------------ parallel runs on the lens
_W = {}


def _init_worker(argv):
    import os
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    sys.modules.setdefault('cupy', None)          # BPM is CPU only; no GPU per worker
    import contextlib
    import io
    import run_bpm
    a = run_bpm.build_parser().parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        _W['c'] = run_bpm.prepare(a, quiet=True)


def _work(job):
    m, w0, s0, planes, dx, R, x_c, y_keep = job
    return m, run_mode(_W['c']['bp'], m, w0, s0, planes, dx, R, x_c, y_keep)


def run_modes_parallel(argv, W0, s0_um, planes_um, dx_um, R_um=None, x_c_um=0.0,
                       y_keep=None, workers=None, progress=True):
    """run_mode for all m in W0 in worker processes, each building the BPM from the
    run_bpm command line `argv`. Modes +m and -m share the operator: if their start
    fields agree, -m is not propagated again. Returns {m: {s: w(y)}}."""
    import concurrent.futures as cf
    import os
    import time
    jobs, mirror = [], {}
    for m in sorted(W0, key=abs):
        if m < 0 and -m in W0 and np.allclose(W0[m], W0[-m], rtol=0,
                                               atol=1e-9*np.abs(W0[-m]).max()):
            mirror[m] = -m
            continue
        jobs.append((m, W0[m], s0_um, list(planes_um), dx_um, R_um, x_c_um, y_keep))
    workers = workers or max(1, min(len(jobs), 12, (os.cpu_count() or 2) - 2))
    for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'                       # inherited by the workers: 1 thread each
    out, t0 = {}, time.time()
    with cf.ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(list(argv),)) as ex:
        for k, (m, r) in enumerate(ex.map(_work, jobs)):
            out[m] = r
            if progress and (k + 1) % max(1, len(jobs)//10) == 0:
                print(f'  [modes] {k + 1}/{len(jobs)} ({time.time() - t0:.0f} s)', flush=True)
    for m, mm in mirror.items():
        out[m] = out[mm]
    return out
