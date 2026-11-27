# 薄屏 H1 的半解析解（正文约定，输出 results/thin_H1.npy；H2、T 严格为 0，不需要算）：圆孔核绕光轴旋转对称 → 按角向阶数 m 严格分块，用 Hankel 型积分 + 高斯求积计算，无网格
import numpy as np, json, sys
from scipy.special import jv
NA = 0.25; a = 97.5/46.8                                  # 孔半径（波长）
NM = {4:(2,0),5:(2,2),6:(2,2),7:(3,1),8:(3,1),9:(3,3),10:(3,3),11:(4,0),12:(4,2),13:(4,2),14:(4,4),15:(4,4)}
def R(n, m, r):
    from math import factorial as F
    return sum((-1)**s*F(n-s)/(F(s)*F((n+m)//2-s)*F((n-m)//2-s))*r**(n-2*s) for s in range((n-m)//2+1))
Nn = lambda n, m: np.sqrt(n+1) if m == 0 else np.sqrt(2*(n+1))
def H1(nf, nr):
    xf, wf = np.polynomial.legendre.leggauss(nf); f = NA*(xf+1)/2; wf = wf*NA/2; rho = f/NA
    xr, wr = np.polynomial.legendre.leggauss(nr); r = a*(xr+1)/2; wr = wr*a/2
    K = lambda m: (2*np.pi)**2*(jv(m, 2*np.pi*np.outer(f, r))*(wr*r)) @ jv(m, 2*np.pi*np.outer(r, f))*(wf*f)
    P0 = K(0) @ np.ones(nf)
    H = np.zeros((15, 12)); cache = {}
    for j in range(4, 16):
        n, m = NM[j]
        if m not in cache: cache[m] = K(m)
        g = cache[m] @ (Nn(n, m)*R(n, m, rho)) / P0       # 输出相位的径向函数（波），角向因子与输入相同
        for k in range(4, 16):
            nk, mk = NM[k]
            if mk != m or (k % 2) != (j % 2) and m != 0: continue   # 同 m 且同为 cos 或同为 sin
            Zk = Nn(nk, mk)*R(nk, mk, rho)
            H[k-1, j-4] = np.sum(wf/NA*rho*g*Zk)/np.sum(wf/NA*rho*Zk*Zk)
    return H
import os
H80, H320 = H1(80, 80), H1(320, 320)
print('求积收敛：80 与 320 节点最大差', np.abs(H80 - H320).max())
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'); os.makedirs(RES, exist_ok=True)
np.save(os.path.join(RES, 'thin_H1.npy'), H320)
print('薄屏 H1 对角：', {j: round(float(H320[j-1, j-4]), 5) for j in range(4, 16)})
