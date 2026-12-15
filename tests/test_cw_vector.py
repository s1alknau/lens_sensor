"""--cw-vector (3D, method full): the steady-state complex amplitude of all three E
components is kept on their own Yee grids. Checks (small slab waveguide, ~30 s on a GPU):

1. The main component from --cw-vector equals the existing Ez_cw phase data.
2. Squaring each component on its own grid and mapping the smooth intensity onto the Ez
   grid (planar_3d/cw_vector.to_grid) reproduces the solver's independently
   accumulated time-averaged intensity Iavg = <Ex^2 + Ey^2 + Ez^2> = 1/2 sum |E_c|^2
   (core and water, < 0.5 %).
3. Averaging the complex amplitude itself onto cell centres would NOT: a travelling wave
   loses cos(k dx/2) per averaged axis, which is why the data stay on the Yee grids.

    python tests/test_cw_vector.py
"""
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT,):
    if p not in sys.path:
        sys.path.insert(0, p)


def _run(tmp):
    """Run the case (working directory tmp for the stream files) and return the loaded
    volume data; the result files the run writes to <repo>/results are removed again."""
    import contextlib
    import io
    import time
    import run_simulation as rs
    argv = ['-g', 'planar', '-d', '3', '-m', 'full', '--wg-n', '1.598', '--wg-thickness-um', '2.5',
            '--layers', 'Water:2:1.339', '--n-cornea', '1.339', '--no-bead', '--length-um', '6',
            '--vcsel-waist', '1', '--lz-um', '3', '--air', '1.5', '--resolution-nm', '60',
            '--cw-vector']
    t0 = time.time()
    cwd = os.getcwd()
    os.makedirs(os.path.join(tmp, 'results'), exist_ok=True)
    os.chdir(tmp)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rs.main(argv)
    finally:
        os.chdir(cwd)
    new = [f for f in glob.glob(os.path.join(ROOT, 'results', 'planar3d_*'))
           if os.path.isfile(f) and os.path.getmtime(f) >= t0 - 1]
    try:
        vol = [f for f in new if f.endswith('_vol3d.npz')]
        assert vol, 'no volume file written'
        with np.load(vol[0]) as z:
            return {k: z[k] for k in z.files}
    finally:
        for f in new:
            os.remove(f)


def test_cw_vector():
    import tempfile
    from planar_3d import cw_vector as E
    with tempfile.TemporaryDirectory() as tmp:
        d = _run(tmp)
        V = {c: d[f'E{c}_cwvec'] for c in 'xyz'}
        nx, ny, nzm = d['Ez_cw'].shape[1:]          # Ez grid: (Nx, Ny, Nz-1)
        assert V['z'].shape == (nx, ny, nzm)
        assert V['x'].shape == (nx - 1, ny, nzm + 1) and V['y'].shape == (nx, ny - 1, nzm + 1)
        cw = d['Ez_cw']; n = cw.shape[0]
        Ez = (2.0/n)*np.tensordot(np.exp(-2j*np.pi*np.arange(n)/n), cw.astype(np.float64),
                                  axes=(0, 0))
        assert np.linalg.norm(V['z'] - Ez)/np.linalg.norm(Ez) < 1e-5
        I = d['Iavg']
        S = 0.5*E.sq(V)
        dx = float(d['dx_um']); y = float(d['y0_um']) + np.arange(ny)*dx
        xs = slice(int(0.4*nx), int(0.85*nx))
        for m in ((y > 0.2) & (y < 2.3), (y > -1.8) & (y < -0.3)):
            r = float(I[xs][:, m].mean()/S[xs][:, m].mean())
            assert abs(r - 1) < 5e-3, r
        # amplitude averaging onto cell centres loses intensity (why it is not done)
        core = (y > 0.2) & (y < 2.3)
        ezc = 0.5*(V['z'][1:] + V['z'][:-1])            # x neighbours only
        lost = float((np.abs(ezc[xs][:, core])**2).mean()/(np.abs(V['z'][xs][:, core])**2).mean())
        assert lost < 0.97, lost


if __name__ == '__main__':
    test_cw_vector(); print('OK test_cw_vector')
