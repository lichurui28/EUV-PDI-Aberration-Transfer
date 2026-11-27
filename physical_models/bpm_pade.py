"""
3D semi-vector one-way model WITHOUT operator splitting:
  ∂z Ex = i k [√(1+X) − 1] Ex ,  X = [∂x((1/ε)∂x(ε·)) + ∂y² + k²(ε−1)] / k²
solved with a rotated Padé expansion (Milinazzo et al. 1997); each Padé factor is a sparse 2D solve (LU reused).
Same physics content as pinhole_common.propagate_wa, but wide-angle accurate inside the metal skin layer.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from pinhole_common import Pinhole, zernike_fit, k0


def build_X(P, wall_pol=True, absorb=150.0):
    eps, h = P.eps, P.dx
    N = eps.shape[0]
    # x-direction (axis 0) operator, per column y
    lo = np.zeros_like(eps); up = np.zeros_like(eps); di = np.zeros_like(eps)
    if wall_pol:
        em, ep = eps[:-1], eps[1:]; w = 2.0 / (em + ep)
        up[:-1] = w * ep; lo[1:] = w * em; di[:-1] -= w * em; di[1:] -= w * ep
        di[0] -= 1; di[-1] -= 1
    else:
        up[:-1] = 1; lo[1:] = 1; di[:] = -2
    idx = np.arange(N * N).reshape(N, N)
    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r.ravel()); cols.append(c.ravel()); vals.append(v.ravel())
    add(idx, idx, di / h ** 2)
    add(idx[:-1], idx[1:], up[:-1] / h ** 2)
    add(idx[1:], idx[:-1], lo[1:] / h ** 2)
    # y-direction plain Laplacian
    add(idx, idx, np.full((N, N), -2 / h ** 2, complex))
    add(idx[:, :-1], idx[:, 1:], np.full((N, N - 1), 1 / h ** 2, complex))
    add(idx[:, 1:], idx[:, :-1], np.full((N, N - 1), 1 / h ** 2, complex))
    # potential + lateral absorber
    x = P.x; half = x.max()
    ex = np.clip((np.abs(x) - (half - absorb)) / absorb, 0, 1)
    edge = ex[:, None] ** 2 + ex[None, :] ** 2
    add(idx, idx, k0 ** 2 * (eps - 1) + 1j * k0 ** 2 * 0.5 * edge)
    X = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N * N, N * N))
    return X / k0 ** 2


def propagate_pade(P, U, wall_pol=True, order=4, rot=np.pi / 4, dzs=1.0):
    X = build_X(P, wall_pol)
    N = U.shape[0]
    I = sp.identity(N * N, format="csc")
    m = order; j = np.arange(1, m + 1)
    a = 2 / (2 * m + 1) * np.sin(j * np.pi / (2 * m + 1)) ** 2
    b = np.cos(j * np.pi / (2 * m + 1)) ** 2
    g = np.exp(-1j * rot) - 1
    C0 = np.exp(1j * rot / 2) * (1 + np.sum(a * g / (1 + b * g))) - 1
    A = a * np.exp(-1j * rot / 2) / (1 + b * g) ** 2
    B = b * np.exp(-1j * rot) / (1 + b * g)
    q = 1j * k0 * dzs
    facs = []
    for Aj, Bj in zip(A, B):
        cL = Bj - q * Aj / 2; cR = Bj + q * Aj / 2
        facs.append((spl.splu((I + cL * X).tocsc()), (I + cR * X).tocsr()))
    ph0 = np.exp(q * C0)
    e = U.astype(complex).ravel()
    for _ in range(int(round(P.t / dzs))):
        for lu, R in facs:
            e = lu.solve(R @ e)
        e = e * ph0
    return e.reshape(N, N)


def propagate_pade_batch(P, Us, wall_pol=True, order=4, rot=np.pi / 4, dzs=1.0):
    """same as propagate_pade, but for a list of incident fields (LU factorised once)"""
    X = build_X(P, wall_pol)
    N = Us[0].shape[0]
    I = sp.identity(N * N, format="csc")
    m = order; j = np.arange(1, m + 1)
    a = 2 / (2 * m + 1) * np.sin(j * np.pi / (2 * m + 1)) ** 2
    b = np.cos(j * np.pi / (2 * m + 1)) ** 2
    g = np.exp(-1j * rot) - 1
    C0 = np.exp(1j * rot / 2) * (1 + np.sum(a * g / (1 + b * g))) - 1
    A = a * np.exp(-1j * rot / 2) / (1 + b * g) ** 2
    B = b * np.exp(-1j * rot) / (1 + b * g)
    q = 1j * k0 * dzs
    facs = [(spl.splu((I + (Bj - q * Aj / 2) * X).tocsc()), (I + (Bj + q * Aj / 2) * X).tocsr())
            for Aj, Bj in zip(A, B)]
    ph0 = np.exp(q * C0)
    E = np.stack([U.astype(complex).ravel() for U in Us], 1)
    for _ in range(int(round(P.t / dzs))):
        for lu, R in facs:
            E = lu.solve(R @ E)
        E = E * ph0
    return [E[:, i].reshape(N, N) for i in range(E.shape[1])]
