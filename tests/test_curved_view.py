"""Checks of the back-mapping from the computed (straight) lens to the real, curved one
(common/curved_view.py), < 10 s.

1. to_lens / from_lens are inverse; the core centre lies on a circle of radius R, every
   layer boundary y at radius R + y - t/2, and arc length along it is x (r/R).
2. Transverse exaggeration keeps the radius and curvature at the reference depth y_c.
3. TM |E|^2 gets (r/R)^2, TE nothing.
4. A synthetic hybrid result is drawn (overview, zoom, phase) without errors.

    python -m pytest tests/test_curved_view.py -q      (or: python tests/test_curved_view.py)
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common.curved_view import (to_lens, from_lens, intensity_factor, draw,  # noqa: E402
                                view_map)

R, T = 8300.0, 250.0


def test_geometry():
    x = np.linspace(0, 14000, 57)[:, None]
    y = np.array([-4.03, 0.0, 125.0, 250.0])[None, :]
    X, Y = to_lens(x, y, R, T, x_c_um=7000.0)
    r = np.hypot(X, Y + R)
    assert np.allclose(r, R + y - T/2, atol=1e-9)
    xb, yb = from_lens(X, Y, R, T, x_c_um=7000.0)
    assert np.allclose(xb, np.broadcast_to(x, xb.shape), atol=1e-8)
    assert np.allclose(yb, np.broadcast_to(y, yb.shape), atol=1e-8)
    # arc length on the core centre = x, on a layer at radius r: x r/R
    th = np.unwrap(np.arctan2(X[:, 2], Y[:, 2] + R))
    assert np.allclose(R*(th - th[0]), x[:, 0] - x[0, 0], atol=1e-8)
    # the whole 14 mm lens spans 14000/8300 rad, apex (x_c) at the top
    assert abs(Y[28, 2]) < 1e-9 and abs(X[28, 2]) < 1e-9 and abs(Y[0, 2] - R*(np.cos(7000/R) - 1)) < 1e-6   # sag 2.78 mm


def test_exaggeration():
    x = np.linspace(-500, 500, 11)
    yc = -2.0
    X1, Y1 = to_lens(x, yc, R, T, y_c_um=yc, exaggerate=1.0)
    X5, Y5 = to_lens(x, yc, R, T, y_c_um=yc, exaggerate=20.0)
    assert np.allclose(X1, X5) and np.allclose(Y1, Y5)        # reference depth unchanged
    _, Ya = to_lens(0.0, yc + 1.0, R, T, y_c_um=yc, exaggerate=20.0)
    _, Yb = to_lens(0.0, yc, R, T, y_c_um=yc, exaggerate=20.0)
    assert abs((Ya - Yb) - 20.0) < 1e-9
    f = view_map(R, T, (380.0, 660.0), (-10.0, 6.0), 4.0)
    X0, Y0 = f(520.0, 0.0)
    assert abs(X0 - 520.0) < 1e-9 and abs(Y0) < 1e-9


def test_tm_factor():
    y = np.array([0.0, 125.0, 250.0])
    assert np.allclose(intensity_factor(y, R, T, 's'), 1.0)
    f = intensity_factor(y, R, T, 'p')
    assert np.allclose(f, ((R + y - T/2)/R)**2) and f[0] < 1 < f[2] and abs(f[1] - 1) < 1e-12


def test_draw_synthetic():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xb, yB = np.linspace(0, 700, 141), np.linspace(-12, 257, 2000)
    I = np.exp(-((yB[None, :] - 125 + 0.2*(xb[:, None] - 350))/30)**2)
    xf, yf = np.linspace(400, 460, 300), np.linspace(-10, 20, 400)
    E = np.exp(1j*12*xf[:, None])*np.exp(-np.abs(yf[None, :])/0.5 * (yf[None, :] < 0))
    run = dict(R=R, t=T, yb=-4.03, pol='p', tilt=20.0, lam=850.0, path='synthetic',
               bpm=(xb, yB, I.astype(np.float32)), fdtd=(xf, yf, np.abs(E)**2),
               fdtd_E=E.astype(np.complex64), bead_x=430.0)
    fig, ax = plt.subplots(3, 1)
    assert draw(ax[0], run, log=True) is not None
    assert draw(ax[1], run, x_range=(380, 480), y_range=(-10, 6), exaggerate=5) is not None
    assert draw(ax[2], run, x_range=(400, 420), y_range=(-6, 4), exaggerate=2,
                phase=True) is not None
    plt.close(fig)


if __name__ == '__main__':
    for f in (test_geometry, test_exaggeration, test_tm_factor, test_draw_synthetic):
        f(); print('OK', f.__name__)
