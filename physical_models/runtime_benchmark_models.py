"""计算耗时评估：薄屏、标量 BPM、半矢量 BPM 各算一个基准算例（d = 195 nm、t = 150 nm、Δz = 0、零注入）。
与 FDTD 的耗时（runtime_benchmark_fdtd.lsf 的输出）一起填进论文的 Table computational_cost。

用法（放在 physical_models 文件夹里运行）：
    python runtime_benchmark_models.py              # 线程数 = 本机全部核
    python runtime_benchmark_models.py --threads 1  # 单线程
PyCharm：直接点运行。

计时分段：
    grid      针孔网格与介电常数（亚像素平均）
    factor    组装算符并做 4 个 Padé 因子的稀疏 LU 分解（仅 BPM）
    incident  聚焦入射场
    propagate 膜内传播（BPM：150 步；薄屏：乘孔的透过函数）
    far+fit   远场投影 + Zernike 拟合
另外单独给出 thin_screen_h1.py 半解析一次算出全部 H1 的耗时（H2、T 为 0）。
"""
import os, sys, argparse, platform, time, json

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=0)       # 0 = 全部核
ap.add_argument("--out", default=os.path.join("results", "bench_models.json"))
args = ap.parse_args()
NCPU = os.cpu_count() or 1
NTH = args.threads if args.threads > 0 else NCPU
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = str(NTH)                             # 必须在 import numpy 之前设置

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, scipy, scipy.sparse as sp, scipy.sparse.linalg as spl
from bpm_pade import build_X
from pinhole_common import Pinhole, zernike_fit, k0

GEOM = dict(n=0.71, kk=0.28, t=150, d=195, dx=3)         # 与 bpm_transfer_library.py / intrinsic.py 相同
NA = 0.25; NF = 81
tic = time.perf_counter


def factorize(P, wall_pol, order=4, rot=np.pi / 4, dzs=1.0):
    """与 bpm_pade.propagate_pade_batch 的前半部分相同，拆出来单独计时。"""
    X = build_X(P, wall_pol)
    I = sp.identity(X.shape[0], format="csc")
    m = order; j = np.arange(1, m + 1)
    a = 2 / (2 * m + 1) * np.sin(j * np.pi / (2 * m + 1)) ** 2
    b = np.cos(j * np.pi / (2 * m + 1)) ** 2
    g = np.exp(-1j * rot) - 1
    C0 = np.exp(1j * rot / 2) * (1 + np.sum(a * g / (1 + b * g))) - 1
    A = a * np.exp(-1j * rot / 2) / (1 + b * g) ** 2
    B = b * np.exp(-1j * rot) / (1 + b * g)
    q = 1j * k0 * dzs
    facs = [(spl.splu((I + (Bj - q * Aj / 2) * X).tocsc()), (I + (Bj + q * Aj / 2) * X).tocsr()) for Aj, Bj in zip(A, B)]
    return facs, np.exp(q * C0), int(round(P.t / dzs))


def march(facs, ph0, nsteps, U):
    e = U.astype(complex).ravel()
    for _ in range(nsteps):
        for lu, R in facs:
            e = lu.solve(R @ e)
        e = e * ph0
    return e.reshape(U.shape)


res = dict(machine=dict(platform=platform.platform(), processor=platform.processor(), cpu_count=NCPU,
                        threads_used=NTH, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
           geometry=GEOM, methods={})
print(f"机器：{res['machine']['platform']}，{NCPU} 核，本次线程数 {NTH}")

# ---------- 薄屏 ----------
t0 = tic(); P = Pinhole(**GEOM)
tr = ((P.eps - P.eps_w) / (1 - P.eps_w)).real               # 孔内 1、孔外 0（不透明屏）
t1 = tic(); U = P.incident(dz=0, focus_pol=False)
t2 = tic(); E = U * tr
t3 = tic(); c = zernike_fit(*P.farfield(E, Nf=NF, NA=NA), NA=NA)
t4 = tic()
st = {"grid": t1 - t0, "incident": t2 - t1, "propagate": t3 - t2, "far+fit": t4 - t3}
ns_h = {}
exec(open(os.path.join(HERE, "thin_screen_h1.py"), encoding="utf-8").read().split("import os")[0], ns_h)  # 只取函数，不存盘
th0 = tic(); H = ns_h["H1"](320, 320); th = tic() - th0
res["methods"]["thin screen"] = dict(stages_s=st, total_s=sum(st.values()), hankel_full_H1_s=th,
                                     check=dict(Z6=float(c[5]), Z12=float(c[11])))

# ---------- 标量 BPM、半矢量 BPM ----------
for name, (FOCUS, WALL) in {"scalar BPM": (False, False), "semi-vectorial BPM": (True, True)}.items():
    t0 = tic(); P = Pinhole(**GEOM)
    t1 = tic(); facs, ph0, ns = factorize(P, WALL)
    t2 = tic(); U = P.incident(dz=0, focus_pol=FOCUS)
    t3 = tic(); E = march(facs, ph0, ns, U)
    t4 = tic(); c = zernike_fit(*P.farfield(E, Nf=NF, NA=NA), NA=NA)
    t5 = tic()
    st = {"grid": t1 - t0, "factor": t2 - t1, "incident": t3 - t2, "propagate": t4 - t3, "far+fit": t5 - t4}
    res["methods"][name] = dict(stages_s=st, total_s=sum(st.values()), unknowns=int(P.eps.size), steps=ns,
                                check=dict(Z6=float(c[5]), Z12=float(c[11])))

for name, r in res["methods"].items():
    print(f"[{name}] 总计 {r['total_s']:.2f} s：" + "，".join(f"{k} {v:.2f}" for k, v in r["stages_s"].items()))
    print(f"    检查 Z6 = {r['check']['Z6']:.4f}，Z12 = {r['check']['Z12']:.4f} mλ")
print(f"[thin screen] Hankel 半解析一次算出全部 H1：{res['methods']['thin screen']['hankel_full_H1_s']:.2f} s")
print("（应为：薄屏、标量 Z6 = Z12 = 0；半矢量 Z6 ≈ 0.176，Z12 ≈ 0.078）")
os.makedirs(os.path.dirname(os.path.join(HERE, args.out)), exist_ok=True)
json.dump(res, open(os.path.join(HERE, args.out), "w"), indent=1, ensure_ascii=False)
print("已写入", os.path.join(HERE, args.out))
