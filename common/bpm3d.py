"""3D beam propagation through the contact lens (Phase 3), on the GPU.

Field u(y, z) along x (BPM convention exp(+i(kb x - w t))), y = depth (layers, the
steep zig-zag of the beam), z = lateral direction in the lens surface.

Each step dx is split (the y and z operators act on different coordinates and commute;
only the thin z screen couples them):

1. y: the WIDE-ANGLE Pade step of the 2D BPM (common.bpm.BPM2D, same tridiagonal
   operator, same layers/curvature/polarization/absorption, same graded y grid),
   applied to every z line.
2. z: paraxial Crank-Nicolson diffraction (1 - i dx/(4kb) d2/dz2) u+ = (1 + ...) u on a
   uniform z grid with a complex-stretched PML at both ends. The beam spreads in z only
   at small angles (VCSEL divergence ~3.6 deg), so paraxial is exact enough.
3. z screen (optional): the spherical lens shape in z, eps(y)(1 - z^2/R^2) (geodesic
   convergence on the sphere, as common.bpm.z_beam_width), as the phase factor
   exp(i k0^2 eps(y) (g(z) - 1) dx / (2 kb)).

The tridiagonal systems have the same matrix for all lines of a batch, so they are
factored once (Thomas, complex128 on the host) and a CUDA kernel runs one line per
thread in place: memory = one complex64 field array (Ny x Nz) plus small vectors.

Power = sum |u|^2 w_y w_z (TE; TM |Hz|^2 Re(1/eps)), i.e. the 2D power integrated over z.
"""
import math
import time

import numpy as np

from common.bpm import BPM2D

try:
    import cupy as cp
except ImportError:                                  # pragma: no cover
    cp = None

_SRC = r'''
#include <cupy/complex.cuh>
typedef complex<float> cf;
typedef complex<REAL> cd;
// One tridiagonal line per thread, in place:  optional matvec v = (lo, d, up) u,
// then optional Thomas solve with precomputed a (sub), cp (c'), im (1/m), and a scale.
// Element i of line t sits at u[t*ls + i*es].
extern "C" __global__ void tri_line(cf* u, const int n, const int nl, const long long ls,
        const long long es, const int do_mv, const cd* lo, const cd* d, const cd* up,
        const int do_sv, const cd* a, const cd* cpr, const cd* im, const cd scale) {
    int t = blockDim.x*blockIdx.x + threadIdx.x;
    if (t >= nl) return;
    cf* p = u + (long long)t*ls;
    if (do_mv && !do_sv) {                         // matvec only
        cd prev = 0.0, cur = (cd)p[0];
        for (int i = 0; i < n; i++) {
            cd nxt = (i + 1 < n) ? (cd)p[(long long)(i + 1)*es] : cd(0.0);
            cd v = d[i]*cur;
            if (i > 0) v += lo[i]*prev;
            if (i + 1 < n) v += up[i]*nxt;
            p[(long long)i*es] = (cf)(v*scale);
            prev = cur; cur = nxt;
        }
        return;
    }
    if (!do_sv) return;
    // forward sweep (with the matvec fused: v_i from the ORIGINAL u_{i-1}, u_i, u_{i+1})
    cd dp = 0.0, prev = 0.0, cur = (cd)p[0];
    for (int i = 0; i < n; i++) {
        cd v;
        if (do_mv) {
            cd nxt = (i + 1 < n) ? (cd)p[(long long)(i + 1)*es] : cd(0.0);
            v = d[i]*cur;
            if (i > 0) v += lo[i]*prev;
            if (i + 1 < n) v += up[i]*nxt;
            prev = cur; cur = nxt;
        } else {
            v = (cd)p[(long long)i*es];
        }
        v *= scale;
        dp = (i == 0) ? v*im[0] : (v - a[i]*dp)*im[i];
        p[(long long)i*es] = (cf)dp;
    }
    cd x = dp;
    for (int i = n - 2; i >= 0; i--) {
        x = (cd)p[(long long)i*es] - cpr[i]*x;
        p[(long long)i*es] = (cf)x;
    }
}
// Crank-Nicolson factor without the explicit (X - rp) u product (which cancels badly in
// single precision): u <- scale*(u + delta*(X - rm)^-1 u). Thomas factors a, cpr, im of
// (X - rm); w = scratch with the same indexing as u.
extern "C" __global__ void tri_cn(cf* u, cf* w, const int n, const int nl, const long long ls,
        const long long es, const cd* a, const cd* cpr, const cd* im, const cd delta,
        const cd scale) {
    int t = blockDim.x*blockIdx.x + threadIdx.x;
    if (t >= nl) return;
    cf* p = u + (long long)t*ls;
    cf* q = w + (long long)t*ls;
    cd dp = 0.0;
    for (int i = 0; i < n; i++) {
        cd v = (cd)p[(long long)i*es];
        dp = (i == 0) ? v*im[0] : (v - a[i]*dp)*im[i];
        q[(long long)i*es] = (cf)dp;
    }
    cd x = dp;
    p[(long long)(n - 1)*es] = (cf)(scale*((cd)p[(long long)(n - 1)*es] + delta*x));
    for (int i = n - 2; i >= 0; i--) {
        x = (cd)q[(long long)i*es] - cpr[i]*x;
        p[(long long)i*es] = (cf)(scale*((cd)p[(long long)i*es] + delta*x));
    }
}
// u[j, k] *= exp(i c ay[j] gz[k]),  ay complex (eps(y)), gz real (g(z) - 1)
extern "C" __global__ void screen(cf* u, const int ny, const int nz, const cd* ay,
                                  const REAL* gz, const REAL c) {
    long long t = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    if (t >= (long long)ny*nz) return;
    int j = (int)(t / nz), k = (int)(t % nz);
    cd ph = cd(0.0, c*gz[k])*ay[j];
    u[t] = (cf)((cd)u[t]*exp(ph));
}
'''


def _thomas(lo, d, up):
    """Precompute Thomas factors for the tridiagonal matrix (lo[i] multiplies x[i-1],
    up[i] multiplies x[i+1]): returns (a, c', 1/m) as complex128."""
    n = len(d)
    a = np.zeros(n, np.complex128); a[1:] = lo[1:]
    cpr = np.zeros(n, np.complex128); im = np.zeros(n, np.complex128)
    m = d[0]; im[0] = 1/m; cpr[0] = up[0]/m
    for i in range(1, n):
        m = d[i] - a[i]*cpr[i - 1]
        im[i] = 1/m
        cpr[i] = (up[i]/m) if i < n - 1 else 0.0
    return a, cpr, im


class BPM3D:
    """3D BPM: y grid / eps(y) / polarization / Pade order exactly as BPM2D, plus a
    uniform z grid of spacing dz_um over [-z_half_um, z_half_um] (PML of pml_z_um inside).
    R_z_um: spherical shell in z (None = flat)."""

    def __init__(self, y_um, eps_of_y, lam_nm, pol='s', n_ref=1.48, pml=(2.0, 2.0, 3.0),
                 pade=1, z_half_um=1200.0, dz_um=1.0, pml_z_um=100.0, R_z_um=None,
                 precision='single', dx_z_um=2.0):
        if cp is None:
            raise RuntimeError('BPM3D needs CuPy (GPU)')
        self.b2 = BPM2D(y_um, eps_of_y, lam_nm, pol=pol, n_ref=n_ref, pml=pml, pade=pade)
        b = self.b2
        self.y, self.k0, self.kb, self.pol, self.n_ref = b.y, b.k0, b.kb, b.pol, b.n_ref
        nz = int(round(2*z_half_um/dz_um)) + 1
        self.z = np.linspace(-z_half_um, z_half_um, nz)
        self.dz = float(self.z[1] - self.z[0])
        # z operator: d2/dz2 / kb^2 with PML, from a homogeneous BPM2D (eps = n_ref^2)
        bz = BPM2D(self.z, lambda zz: np.full(np.shape(zz), n_ref**2 + 0j), lam_nm, pol='s',
                   n_ref=n_ref, pml=(pml_z_um, pml_z_um, 3.0), pade=1)
        self.bz = bz
        self.w_z = bz.w_real*np.where(bz.pml_mask, 0.0, 1.0)
        self.inside_z = ~bz.pml_mask
        self.Ny, self.Nz = len(self.y), nz
        self.R_z = R_z_um
        self.dx_z = float(dx_z_um)       # z step (y and z operators commute -> exact)
        self._w = None                   # transposed work array for the z lines
        self._xacc = 0.0
        # single: complex64 arithmetic in the kernels (laptop GPUs: FP64 at 1/32..1/64 rate)
        self._real = 'float' if precision == 'single' else 'double'
        self._cdt = cp.complex64 if precision == 'single' else cp.complex128
        self._rdt = cp.float32 if precision == 'single' else cp.float64
        self._k = cp.RawModule(code='#define REAL ' + self._real + chr(10) + _SRC)
        self._tri = self._k.get_function('tri_line')
        self._scr = self._k.get_function('screen')
        self._cn = self._k.get_function('tri_cn')
        self._dx = None

    # ------------------------------------------------------------------ factors
    def _prepare(self, dx_um):
        b = self.b2
        b._prepare(dx_um)                                # Pade roots for this dx
        g = lambda v: cp.asarray(np.asarray(v, np.complex128), dtype=self._cdt)
        X = (b.X_lo, b.X_d, b.X_up)
        self._ysteps = []
        self._ycn = None
        if len(b._rm) == len(b._rp):                    # factor form u + (rm-rp)(X-rm)^-1 u
            lo = np.concatenate([[0], X[0]]); up = np.concatenate([X[2], [0]])
            self._ycn = [(tuple(g(v) for v in _thomas(lo, X[1] - b._rm[k], up)),
                          complex(b._rm[k] - b._rp[k]), complex(b._c) if k == 0 else 1.0 + 0j)
                         for k in range(len(b._rm))]
        nfac = max(len(b._rm), len(b._rp))
        for k in range(nfac):
            mv = None; sv = None
            if k < len(b._rp):
                lo = np.concatenate([[0], X[0]]); up = np.concatenate([X[2], [0]])
                mv = (g(lo), g(X[1] - b._rp[k]), g(up))
            if k < len(b._rm):
                lo = np.concatenate([[0], X[0]]); up = np.concatenate([X[2], [0]])
                sv = tuple(g(v) for v in _thomas(lo, X[1] - b._rm[k], up))
            self._ysteps.append((mv, sv, complex(b._c) if k == 0 else 1.0 + 0j))
        # z: (1 - i s/4 Xz) u+ = (1 + i s/4 Xz) u,  s = kb dx
        bz = self.bz
        self._nz_every = max(1, int(round(self.dx_z/dx_um)))
        s = self.kb*dx_um*self._nz_every
        lo = np.concatenate([[0], bz.X_lo]); up = np.concatenate([bz.X_up, [0]])
        self._zmv = (g(0.25j*s*lo), g(1 + 0.25j*s*bz.X_d), g(0.25j*s*up))
        self._zsv = tuple(g(v) for v in _thomas(-0.25j*s*lo, 1 - 0.25j*s*bz.X_d, -0.25j*s*up))
        # screen
        if self.R_z:
            self._ay = cp.asarray(b.eps.astype(np.complex128), dtype=self._cdt)
            self._gz = cp.asarray(-(self.z/float(self.R_z))**2, dtype=self._rdt)
            self._sc = self.k0**2*dx_um*self._nz_every/(2*self.kb)
        self._dx = dx_um

    def _run_tri(self, u, n, nl, ls, es, mv, sv, scale):
        z = cp.zeros(1, self._cdt)
        args = (u, np.int32(n), np.int32(nl), np.int64(ls), np.int64(es),
                np.int32(mv is not None), *(mv if mv is not None else (z, z, z)),
                np.int32(sv is not None), *(sv if sv is not None else (z, z, z)),
                (np.complex64 if self._real == 'float' else np.complex128)(scale))
        bs = 128
        self._tri(((nl + bs - 1)//bs,), (bs,), args)

    def step(self, u, dx_um):
        """One step in place; u is a cupy complex64 array (Ny, Nz)."""
        if self._dx != dx_um:
            self._prepare(dx_um)
        Ny, Nz = self.Ny, self.Nz
        if self._ycn is not None:                        # y lines: thread per z column
            w = self._work()
            ct = np.complex64 if self._real == 'float' else np.complex128
            bs = 128
            for th, delta, sc in self._ycn:
                self._cn((((Nz + bs - 1)//bs),), (bs,), (u, w, np.int32(Ny), np.int32(Nz),
                         np.int64(1), np.int64(Nz), *th, ct(delta), ct(sc)))
        else:
            for mv, sv, sc in self._ysteps:
                self._run_tri(u, Ny, Nz, 1, Nz, mv, sv, sc)
        self._ycount = getattr(self, '_ycount', 0) + 1
        if self._ycount % self._nz_every == 0:
            self.z_step(u)
        return u

    def _work(self):
        if self._w is None:
            self._w = cp.empty((self.Nz, self.Ny), dtype=cp.complex64)
        return self._w

    def z_step(self, u):
        """z diffraction (and the z screen) over nz_every*dx, on a transposed copy so that
        neighbouring threads (y rows) read neighbouring memory."""
        Ny, Nz = self.Ny, self.Nz
        w = self._work()
        cp.copyto(w, u.T)
        self._run_tri(w, Nz, Ny, 1, Ny, self._zmv, self._zsv, 1.0)
        cp.copyto(u, w.T)
        if self.R_z:
            n = Ny*Nz; bs = 256
            self._scr(((n + bs - 1)//bs,), (bs,), (u, np.int32(Ny), np.int32(Nz), self._ay,
                                                    self._gz, (np.float32 if self._real == 'float' else np.float64)(self._sc)))

    # --------------------------------------------------------------- diagnostics
    def power_y(self, u):
        """Power per y node, integrated over z (numpy, length Ny)."""
        wz = cp.asarray(self.w_z, dtype=cp.float32)
        I = (cp.abs(u)**2*wz[None, :]).sum(1)          # (no cuBLAS needed)
        I = cp.asnumpy(I)
        if self.pol == 'p':
            I = I*np.real(1.0/self.b2.eps)
        return I*self.b2.w_real

    def z_profile(self, u, y_lo, y_hi):
        """Power density along z within y_lo <= y < y_hi (numpy, length Nz)."""
        m = (self.y >= y_lo) & (self.y < y_hi)
        wy = self.b2.w_real*m
        if self.pol == 'p':
            wy = wy*np.real(1.0/self.b2.eps)
        return cp.asnumpy((cp.asarray(wy, dtype=cp.float32)[:, None]*cp.abs(u)**2).sum(0))

    def axis_field(self, u, z0=0.0):
        """Complex field u(y, z0) (numpy)."""
        k = int(np.argmin(abs(self.z - z0)))
        return cp.asnumpy(u[:, k]).astype(np.complex128)

    def propagate(self, u0, length_um, dx_um=0.1, rec_dx_um=5.0, regions=None,
                  probes_um=(), x0_um=0.0, progress=True, field_planes_um=()):
        """Propagate u0 (numpy or cupy, Ny x Nz). Records every rec_dx_um: total power,
        power per y region, the on-axis |E|^2 profile (z = 0, as BPM2D.e_intensity), the
        on-axis |E|^2 at the probe depths, and the z profile of the core and tear powers
        (by region name). field_planes_um: x where the complex field (numpy) is kept."""
        u = cp.asarray(u0, dtype=cp.complex64)
        u = cp.ascontiguousarray(u)
        n_steps = int(round(length_um/dx_um)); every = max(1, int(round(rec_dx_um/dx_um)))
        regions = regions or {}
        masks = {k: (self.y >= a) & (self.y < bb) for k, (a, bb) in regions.items()}
        inside_y = ~self.b2.pml_mask
        rec = dict(x_um=[], P_total=[], P_region={k: [] for k in masks}, I_axis=[],
                   I_probe=[], zprof={k: [] for k in masks})
        planes = sorted(float(p) for p in field_planes_um); fields = {}

        def record(x):
            py = self.power_y(u)
            rec['x_um'].append(x)
            rec['P_total'].append(float(py[inside_y].sum()))
            for k, m in masks.items():
                rec['P_region'][k].append(float(py[m].sum()))
                rec['zprof'][k].append(self.z_profile(u, *regions[k]).astype(np.float32))
            ua = self.axis_field(u)
            Ia = self.b2.e_intensity(ua)
            rec['I_axis'].append(Ia.astype(np.float32))
            if probes_um:
                rec['I_probe'].append(np.interp(probes_um, self.y, Ia))

        record(x0_um)
        t0 = time.time(); last = t0
        for n in range(1, n_steps + 1):
            self.step(u, dx_um)
            x = x0_um + n*dx_um
            while planes and x >= planes[0] - 1e-9:
                fields[planes.pop(0)] = cp.asnumpy(u)
            if n % every == 0 or n == n_steps:
                record(x)
            if progress and time.time() - last > 30:
                last = time.time()
                print(f'  [BPM3D] x = {x:9.1f} / {x0_um + length_um:.1f} um ({100*n/n_steps:5.1f} %, '
                      f'{last - t0:6.0f} s, ETA {(last - t0)*(n_steps - n)/n:6.0f} s)', flush=True)
        cp.cuda.Stream.null.synchronize()
        out = dict(x_um=np.asarray(rec['x_um']), P_total=np.asarray(rec['P_total']),
                   P_region={k: np.asarray(v) for k, v in rec['P_region'].items()},
                   zprof={k: np.asarray(v) for k, v in rec['zprof'].items()},
                   I_axis=np.asarray(rec['I_axis']), y_um=self.y, z_um=self.z,
                   runtime_s=time.time() - t0, fields=fields, u_end=u)
        if probes_um:
            out['I_probe'] = np.asarray(rec['I_probe']); out['probes_um'] = np.asarray(probes_um)
        return out


def z_gaussian(z_um, lam_nm, waist_um, distance_um=0.0, n_med=1.0):
    """Normalized (int |g|^2 dz = 1) Gaussian profile in z of a beam with waist waist_um,
    distance_um after the waist in a medium n_med (complex, with its phase curvature)."""
    lam = lam_nm/1000.0
    zR = math.pi*waist_um**2*n_med/lam
    q = distance_um - 1j*zR                       # BPM convention exp(+i k x): q* of the usual
    g = np.exp(1j*math.pi*n_med*z_um**2/(lam*q))     # -> exp(-z^2/w^2) at the waist
    dz = np.gradient(z_um)
    return g/np.sqrt((np.abs(g)**2*dz).sum())
