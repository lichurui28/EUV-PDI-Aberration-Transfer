"""模型库：零注入 + 12 个模式各 ±12 mλ + 66 个模式对四角（共 289 个算例），用于提取 H1、H2、T。

用法：python bpm_transfer_library.py 配置名
  配置名（正文名称 = 内部名称）：
    semivectorial = full   照明矢量因子 + 侧壁项（正文 semi-vectorial BPM）
    scalar        = iso    都关（正文 scalar BPM）
    focusing      = illum  只开照明矢量因子（正文 vectorial focusing only）
    sidewall      = wall   只开侧壁项（正文 sidewall term only）
输出：results/lib_<内部名称>.json；每算完一批就保存，中断后重新运行同一命令会从断点继续。
符号：脚本约定（光瞳乘 exp(−i2πW)，与 FDTD 的 LSF 一致）；transfer_coefficients.load() 读出的 H1 已换成正文约定。
"""
import os, sys, json, time, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from bpm_pade import propagate_pade_batch
from pinhole_common import Pinhole, zernike_fit, zern

CFG = {"full": (True, True), "illum": (True, False), "iso": (False, False), "wall": (False, True)}
ALIAS = {"semivectorial": "full", "scalar": "iso", "focusing": "illum", "sidewall": "wall"}  # 正文名称 → 内部名称
cfg = sys.argv[1] if len(sys.argv) > 1 else "full"
cfg = ALIAS.get(cfg, cfg)
FOCUS, WALL = CFG[cfg]
CHUNK = int(os.environ.get("CHUNK", 32))          # 每批算例数：内存不够可调小（每批约 30 MB/算例）
NA = 0.25; c = 12.0; MODES = list(range(4, 16))
OUT = os.path.join(HERE, "results", f"lib_{cfg}.json"); os.makedirs(os.path.dirname(OUT), exist_ok=True)

P = Pinhole(n=0.71, kk=0.28, t=150, d=195, dx=3)
W = lambda cs: (lambda r, th: -sum(v * 1e-3 * zern(j, r, th) for j, v in cs.items()))
lib = [{}]
for j in MODES:
    lib += [{j: c}, {j: -c}]
pairs = list(itertools.combinations(MODES, 2))
for i, j in pairs:
    lib += [{i: c, j: c}, {i: -c, j: -c}, {i: c, j: -c}, {i: -c, j: c}]

A = json.load(open(OUT))["A"] if os.path.exists(OUT) else []
print(f"[{cfg}] 照明矢量因子={FOCUS} 侧壁项={WALL}；共 {len(lib)} 例，已有 {len(A)} 例", flush=True)
t0 = time.time(); n0 = len(A)
while len(A) < len(lib):
    chunk = lib[len(A):len(A) + CHUNK]
    Us = [P.incident(dz=0, W=None if not cs else W(cs), focus_pol=FOCUS) for cs in chunk]
    Es = propagate_pade_batch(P, Us, WALL)
    A += [list(zernike_fit(*P.farfield(E, Nf=81, NA=NA), NA=NA)) for E in Es]
    json.dump(dict(cfg=cfg, focus_pol=FOCUS, wall_pol=WALL, aa=True, MODES=MODES, c=c, pairs=pairs,
                   cases=[{str(k): v for k, v in cs.items()} for cs in lib[:len(A)]], A=A), open(OUT, "w"))
    el = time.time() - t0; done = len(A) - n0
    print(f"[{cfg}] {len(A)}/{len(lib)}  已用 {el/60:.1f} min，预计还需 {el/done*(len(lib)-len(A))/60:.0f} min", flush=True)
print(f"[{cfg}] 完成 → {OUT}", flush=True)
