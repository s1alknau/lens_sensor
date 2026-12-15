"""Helpers for the --cw-vector data (Ex_cwvec, Ey_cwvec, Ez_cwvec in *_vol3d.npz).

Each component's steady-state complex amplitude is stored on its own Yee grid:
  Ex (Nx-1, Ny, Nz), Ey (Nx, Ny-1, Nz), Ez (Nx, Ny, Nz-1)  [Ez = same grid as Ez_cw].
To combine them, square each component on its own grid first and only then map the
smooth intensity onto a common grid. Averaging the complex amplitude of a travelling
wave over neighbouring cells would lose the factor cos(k dx / 2) (about 8 % intensity
at 50 nm in polystyrene).

Time-averaged intensity: <E^2> = 1/2 * sq(E)  (matches the solver's Iavg).
Scattered field: sq(diff(E_with_bead, E_reference)).
"""
import numpy as np


def load_cw_vector(npz):
    """Dict {'x','y','z'} of complex amplitudes from a loaded *_vol3d.npz, or None."""
    if all(f'E{c}_cwvec' in npz for c in 'xyz'):
        return {c: np.asarray(npz[f'E{c}_cwvec']) for c in 'xyz'}
    return None


def to_grid(S, tshape):
    """Bring a SQUARED (smooth) field |E_c|^2 from its Yee grid onto tshape: an axis one
    cell longer -> mean of neighbours; one shorter -> mean of neighbours, edges copied."""
    for ax in range(3):
        n, t = S.shape[ax], tshape[ax]
        if n == t:
            continue
        a = [slice(None)]*3
        b = [slice(None)]*3
        a[ax] = slice(None, -1)
        b[ax] = slice(1, None)
        mid = 0.5*(S[tuple(a)] + S[tuple(b)])
        if n == t + 1:
            S = mid
        else:
            f = [slice(None)]*3
            last = [slice(None)]*3
            f[ax] = slice(0, 1)
            last[ax] = slice(-1, None)
            S = np.concatenate([S[tuple(f)], mid, S[tuple(last)]], axis=ax)
    return S


def sq(E):
    """sum_c |E_c|^2 on the Ez grid (each component squared on its own grid, then
    mapped). A plain array (single component) is just |E|^2."""
    if not isinstance(E, dict):
        return np.abs(E)**2
    t = E['z'].shape
    return sum(to_grid(np.abs(E[c])**2, t) for c in 'xyz')


def diff(A, B):
    """Complex difference (e.g. with bead minus reference), per component."""
    return {c: A[c] - B[c] for c in A} if isinstance(A, dict) else A - B
