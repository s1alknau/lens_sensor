"""Checks of the 3D field from 2D BPM runs by rotational mode decomposition
(common/polar3d.py), ~1 min.

1. Geometry: geodesic() and lens_point() are inverse (flat and sphere); on the sphere
   the geodesic distance obeys the spherical Pythagoras cos(s/R) = cos(x/R) cos(z/R).
2. Homogeneous medium: the rotational mode sum (2D BPM per m with
   d_eps = -(m^2 - 1/4)/(k0 rho)^2) reproduces the analytic 3D Gaussian beam on the
   circle s = 100 um (< 1 %), conserves the power, and the fast polar form agrees.
3. intensity_map: on the axis (z = 0) polar and separable models agree (flat), and the
   polar hit lines are circles about the source: I(s) is constant along them.

    python -m pytest tests/test_polar3d.py -q      (or: python tests/test_polar3d.py)
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common.bpm import BPM2D  # noqa: E402
from common import polar3d as P  # noqa: E402


def test_geometry():
    rng = np.random.default_rng(1)
    x = rng.uniform(10, 14000, 200)
    z = rng.uniform(-2000, 2000, 200)
    for R in (None, 8300.0):
        s, al = P.geodesic(x, z, R)
        x2, z2 = P.lens_point(s, al, R)
        assert np.allclose(x2, x, atol=1e-6) and np.allclose(z2, z, atol=1e-6), R
    s, _ = P.geodesic(x, z, 8300.0)
    assert np.allclose(np.cos(s/8300), np.cos(x/8300)*np.cos(z/8300), atol=1e-12)
    assert np.allclose(P.rho_of(1000.0, 8300.0), 8300*np.sin(1000/8300))


def test_homogeneous_gaussian():
    lam, n, w0 = 850.0, 1.48, 3.0
    y = np.arange(-25.0, 25.0001, 0.08)
    bp = BPM2D(y, lambda yy: np.full(np.shape(yy), n**2 + 0j), lam, pol='s', n_ref=n,
               pml=(4, 4, 3), pade=1)
    lat = P.Lateral(lam, n, w0)
    laty = P.Lateral(lam, n, w0)
    s0, s1 = 20.0, 100.0
    al = P.alpha_grid(2048)
    planes = {float(x): laty.h(x, y) for x in np.arange(14.0, s0 + 0.5, 0.05)}
    ia, psi0 = P.arc_input(bp, planes, s0, al, lat, 0.0)
    modes = P.project_modes(psi0, al[ia], len(al), m_max=200, tol=1e-5)
    W0 = P.start_fields(bp, modes, s0, 0.0)
    res = {}
    for m in sorted(modes):
        if -m in res:                          # symmetric source: +-m identical
            res[m] = res[-m]
            continue
        res[m] = P.run_mode(bp, m, W0[m], s0, [s1], 0.1)
    sel = np.abs(al) < 0.6
    psi = P.synthesize(bp, {m: r[s1] for m, r in res.items()}, s1, al[sel], 0.0)
    x, z = P.lens_point(s1, al[sel])
    ana = np.array([laty.h(xi, y)*np.exp(1j*bp.kb*xi)*lat.h(xi, zi) for xi, zi in zip(x, z)])
    fast = P.fast_field(bp, laty.h(s1, y), s1, al[sel], lat)
    inner = np.abs(y) < 18
    err = np.linalg.norm((psi - ana)[:, inner])/np.linalg.norm(ana[:, inner])
    errf = np.linalg.norm((psi - fast)[:, inner])/np.linalg.norm(psi[:, inner])
    P_m = (np.abs(psi[:, inner])**2).sum()*0.08*s1*(al[1] - al[0])
    assert err < 0.01, err
    assert errf < 0.01, errf
    assert abs(P_m - 1) < 0.01, P_m


def test_intensity_map():
    lat = P.Lateral(850.0, 1.44, 3.0, 0.0, 8300.0)
    latf = P.Lateral(850.0, 1.44, 3.0)
    xs = np.linspace(0, 8000, 4001)
    I = 1 + 0.5*np.cos(2*np.pi*xs/37.0)
    f = lambda s: np.interp(s, xs, I)  # noqa: E731
    xg, zg = np.linspace(500, 7000, 14), np.array([0.0])
    a = P.intensity_map(f, xg, zg, latf, model='polar')
    b = P.intensity_map(f, xg, zg, latf, model='separable')
    assert np.allclose(a, b, rtol=1e-9)
    # along a geodesic circle (constant s) the 2D factor is the same
    s = 6000.0
    al = np.linspace(-0.05, 0.05, 11)
    x, z = P.lens_point(s, al, 8300.0)
    M = np.array([P.intensity_map(f, [xi], [zi], lat)[0, 0] for xi, zi in zip(x, z)])
    h2 = np.abs(lat.h_polar(s, al))**2
    assert np.allclose(M/h2, f(s), rtol=1e-6)


if __name__ == '__main__':
    for fn in (test_geometry, test_homogeneous_gaussian, test_intensity_map):
        fn(); print('OK', fn.__name__)
