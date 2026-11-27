"""
半矢量波导模型（SV-BPM）：把 EUV 针孔当作一段有损中空波导，计算偏振诱导的各向异性。

x 偏振光在膜内满足半矢量波动方程（近轴，参考折射率 1）：
    2ik ∂z Ex + Px Ex + ∂y² Ex + k²(ε−1) Ex = 0
    Px Ex = ∂x[ (1/ε) ∂x(ε Ex) ]      ← 偏振项：在电场垂直于侧壁处保证 D 法向连续
    标量模型：Px Ex = ∂x² Ex           ← 把这一项换回标量，偏振各向异性就完全消失

    Px − ∂x² = ∂x[(∂x ln ε) Ex]：只在 ε 有跃变、且电场有法向分量的侧壁（x=±a）上不为零，
    物理上就是侧壁上的束缚面电荷 σ = ε0(1−1/ε)·D_n —— 一圈 cosφ 分布的偶极层。

三个偏振机制可以独立开关：
    focus : 聚焦时 Ex 角谱的 Richards–Wolf 因子  ½(1+cosθ) − ½(1−cosθ)cos2φ
    wall  : 侧壁束缚电荷（上式的偏振项）
    rad   : 出射口径的矢量辐射因子 |E|² ∝ cos²φ + cos²θ sin²φ（只影响强度，不影响相位）
"""
import numpy as np
from math import factorial

lam = 46.8
k0 = 2 * np.pi / lam
NA_in, NA_fit = 0.25, 0.20


# ---------------- Zernike (Noll) ----------------
NOLL = {1: (0, 0), 2: (1, 1), 3: (1, -1), 4: (2, 0), 5: (2, -2), 6: (2, 2), 7: (3, -1), 8: (3, 1),
        9: (3, -3), 10: (3, 3), 11: (4, 0), 12: (4, 2), 13: (4, -2), 14: (4, 4), 15: (4, -4)}


def zern(j, r, th):
    n, m = NOLL[j]
    am = abs(m)
    R = sum((-1) ** s * factorial(n - s) / (factorial(s) * factorial((n + am) // 2 - s) * factorial((n - am) // 2 - s))
            * r ** (n - 2 * s) for s in range((n - am) // 2 + 1))
    if m == 0:
        return np.sqrt(n + 1) * R
    return np.sqrt(2 * (n + 1)) * R * (np.cos(am * th) if m > 0 else np.sin(am * th))


# ---------------- batched tridiagonal solver ----------------
def thomas(a, b, c, d):
    """solve along axis 0; a,b,c,d shape (N, M). a[0], c[-1] unused."""
    n = b.shape[0]
    cp = np.empty_like(b); dp = np.empty_like(d)
    cp[0] = c[0] / b[0]; dp[0] = d[0] / b[0]
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    x = np.empty_like(d)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


class Pinhole:
    def __init__(self, d=195.0, t=150.0, n=0.7748, kk=0.4498, e=1.0, half=420.0, dx=3.0, dz_step=1.0, sub=6):
        self.d, self.t, self.e = d, t, e
        self.eps_w = (n + 1j * kk) ** 2
        self.x = np.arange(-half, half + 1e-9, dx)
        self.dx, self.h = dx, dz_step
        N = len(self.x)
        # sub-pixel averaged hole fraction (conformal-like)
        o = (np.arange(sub) + 0.5) / sub - 0.5
        X, Y = np.meshgrid(self.x, self.x, indexing="ij")  # axis0 = x, axis1 = y
        ax, ay = d / 2 / np.sqrt(e), d / 2 * np.sqrt(e)
        frac = np.zeros_like(X)
        for ox in o:
            for oy in o:
                frac += ((X + ox * dx) / ax) ** 2 + ((Y + oy * dx) / ay) ** 2 <= 1
        frac /= sub * sub
        self.eps = frac * 1.0 + (1 - frac) * self.eps_w
        self.X, self.Y = X, Y

    # ----- incident focused field at entrance plane -----
    def incident(self, W=None, dz=0.0, focus_pol=True, Nin=41, apod_w=None, aa=True, ss=9):
        # aa=True（2026-10-29 起默认）：光瞳边缘的平面波按其采样格落在光瞳内的面积加权（ss×ss 子采样）。
        #   硬边方格采样（aa=False，旧库）只有 90° 对称，会把 m 与 m±4 混在一起，
        #   造成 sin/cos 伙伴不等、Δm≠0 伪影和约 0.02 mλ 的本征 Z14。
        M = (Nin - 1) // 2
        if aa:
            I, J = np.meshgrid(np.arange(-M - 1, M + 2), np.arange(-M - 1, M + 2), indexing="ij")
            o = (np.arange(ss) + 0.5) / ss - 0.5; wgt = np.zeros(I.shape)
            for u in o:
                for v in o:
                    wgt += (I + u) ** 2 + (J + v) ** 2 <= M ** 2
            wgt /= ss * ss; m = wgt > 0
        else:
            I, J = np.meshgrid(np.arange(-M, M + 1), np.arange(-M, M + 1), indexing="ij")
            m = I ** 2 + J ** 2 <= M ** 2; wgt = m.astype(float)
        SX, SY = NA_in * I / M, NA_in * J / M
        sx, sy = SX[m], SY[m]
        st = np.minimum(np.hypot(sx, sy), NA_in); ct = np.sqrt(1 - st ** 2); ph = np.arctan2(sy, sx)
        A = wgt[m].astype(complex) / np.sqrt(ct)  # aplanatic × 边缘面积权重
        if apod_w is not None:                       # Gaussian pupil fill (Lumerical 'fill lens'=0)
            A *= np.exp(-(st / NA_in / apod_w) ** 2)
        if focus_pol:
            A *= 0.5 * (1 + ct) - 0.5 * (1 - ct) * np.cos(2 * ph)
        if W is not None:
            A *= np.exp(2j * np.pi * W(st / NA_in, ph))
        A *= np.exp(-1j * k0 * ct * dz)          # focus located at z = dz
        Ex = np.exp(1j * k0 * np.outer(self.x, SX[m]))  # (N, P)
        Ey = np.exp(1j * k0 * np.outer(self.x, SY[m]))
        U = (Ex * A) @ Ey.T
        return U / np.abs(U).max()

    # ----- propagate through film -----
    def propagate(self, U, wall_pol=True):
        eps, dx, h = self.eps, self.dx, self.h
        V = k0 ** 2 * (eps - 1)
        r = 1j * h / (4 * k0)

        def ops_x():
            # coefficients of Px along axis0 (x), for every column (y)
            if wall_pol:
                em, ep = eps[:-1], eps[1:]
                w = 2.0 / (em + ep)                      # 1/eps at i+1/2
                lo = np.zeros_like(eps); up = np.zeros_like(eps); di = np.zeros_like(eps)
                up[:-1] = w * ep / dx ** 2               # coeff of E[i+1] in row i
                di[:-1] -= w * em / dx ** 2
                lo[1:] = w * em / dx ** 2                # coeff of E[i-1] in row i
                di[1:] -= w * ep / dx ** 2
            else:
                lo = np.full(eps.shape, 1 / dx ** 2, complex); up = lo.copy(); di = -2 * lo
            return lo, di + V / 2, up

        def ops_y():
            lo = np.full(eps.shape, 1 / dx ** 2, complex); up = lo.copy(); di = -2 * lo + V / 2
            return lo, di, up

        lx, dxx, ux = ops_x()
        ly, dyy, uy = ops_y()

        def apply(lo, di, up, E, axis):
            if axis == 0:
                out = di * E
                out[:-1] += up[:-1] * E[1:]
                out[1:] += lo[1:] * E[:-1]
            else:
                out = di * E
                out[:, :-1] += up[:, :-1] * E[:, 1:]
                out[:, 1:] += lo[:, 1:] * E[:, :-1]
            return out

        E = U.astype(complex)
        nsteps = int(round(self.t / h))
        for _ in range(nsteps):
            # paraxial: dE/dz = (i/2k) L E  ->  Crank-Nicolson / Peaceman-Rachford ADI
            rhs = E + r * apply(ly, dyy, uy, E, 1)
            E = thomas(-r * lx, 1 - r * dxx, -r * ux, rhs)
            rhs = E + r * apply(lx, dxx, ux, E, 0)
            E = thomas((-r * ly).T, (1 - r * dyy).T, (-r * uy).T, rhs.T).T
        return E

    # ----- wide-angle split-step: exact free-space step + wall/polarization step -----
    def propagate_wa(self, U, wall_pol=True, exact_film=True):
        """exact_film: 膜内相位/衰减用精确的 exp(ik(√ε−1)h)，而不是近轴的 k(ε−1)/2
        （近轴版本会把 150 nm Cr 的透射泄漏高估约 5 倍）"""
        eps, dx, h = self.eps, self.dx, self.h
        N = eps.shape[0]
        kx = 2 * np.pi * np.fft.fftfreq(N, dx)
        KX, KY = np.meshgrid(kx, kx, indexing="ij")
        kz = np.sqrt((k0 ** 2 - KX ** 2 - KY ** 2).astype(complex))
        half = np.exp(1j * (kz - k0) * h / 2)
        V = k0 ** 2 * (eps - 1)
        if exact_film:
            film = np.exp(1j * k0 * (np.sqrt(eps) - 1) * h)
            V = np.zeros_like(eps)
        # Q = Px - Dxx (zero in uniform regions) + V, tridiagonal along x
        lo = np.zeros_like(eps); up = np.zeros_like(eps); di = V.copy()
        if wall_pol:
            em, ep = eps[:-1], eps[1:]
            w = 2.0 / (em + ep)
            up[:-1] += w * ep / dx ** 2 - 1 / dx ** 2
            di[:-1] += -w * em / dx ** 2 + 1 / dx ** 2
            lo[1:] += w * em / dx ** 2 - 1 / dx ** 2
            di[1:] += -w * ep / dx ** 2 + 1 / dx ** 2
        r = 1j * h / (4 * k0)

        def apply(E):
            out = di * E
            out[:-1] += up[:-1] * E[1:]
            out[1:] += lo[1:] * E[:-1]
            return out
        E = U.astype(complex)
        for _ in range(int(round(self.t / h))):
            E = np.fft.ifft2(np.fft.fft2(E) * half)
            if exact_film:
                E = E * film
            if wall_pol or not exact_film:
                E = thomas(-r * lo, 1 - r * di, -r * up, E + r * apply(E))
            E = np.fft.ifft2(np.fft.fft2(E) * half)
        return E

    # ----- far field -----
    def farfield(self, E, Nf=61, NA=NA_fit, mask_R=None):
        if mask_R is not None:
            E = E * (np.hypot(self.X, self.Y) <= mask_R)
        M = (Nf - 1) // 2
        g = NA * np.arange(-M, M + 1) / M
        Mx = np.exp(-1j * k0 * np.outer(g, self.x))
        F = Mx @ E @ Mx.T   # F[i,j] at (sx=g_i, sy=g_j)
        SX, SY = np.meshgrid(g, g, indexing="ij")
        return SX, SY, F


def zernike_fit(SX, SY, F, NA=NA_fit, nmax=15):
    m = SX ** 2 + SY ** 2 <= NA ** 2 * (1 + 1e-9)
    r = np.hypot(SX[m], SY[m]) / NA; th = np.arctan2(SY[m], SX[m])
    c0 = F[SX.shape[0] // 2, SX.shape[1] // 2]
    ph = np.angle(F[m] / c0) / (2 * np.pi)
    Z = np.stack([zern(j, r, th) for j in range(1, nmax + 1)], 1)
    c, *_ = np.linalg.lstsq(Z, ph, rcond=None)
    return c * 1e3   # mλ, index 0 -> Z1


def Axy(SX, SY, F, rad_pol=True, thetas=np.radians([4, 7, 10, 12, 14.5])):
    """(Iy - Ix)/(Iy + Ix) along x- and y- cuts."""
    I = np.abs(F) ** 2
    if rad_pol:
        st = np.hypot(SX, SY); ct2 = 1 - st ** 2; ph = np.arctan2(SY, SX)
        I = I * (np.cos(ph) ** 2 + ct2 * np.sin(ph) ** 2)
    g = SX[:, 0]
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((g, g), I)
    out = []
    for th in thetas:
        s = np.sin(th)
        Ix = 0.5 * (f([s, 0])[0] + f([-s, 0])[0]); Iy = 0.5 * (f([0, s])[0] + f([0, -s])[0])
        out.append((Iy - Ix) / (Iy + Ix))
    return np.array(out)
