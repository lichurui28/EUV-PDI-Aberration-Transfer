"""本征像差（零注入）在 Δz = −200、0、+200 nm 的四种配置。输出 results/intrinsic.json，键里的 Δz 用 FDTD 约定（模型内部 dz = −Δz）。"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from bpm_pade import propagate_pade_batch
from pinhole_common import Pinhole, zernike_fit
NA = 0.25; out = {}
P = Pinhole(n=0.71, kk=0.28, t=150, d=195, dx=3)
for wall in (False, True):
    keys, Us = [], []
    for fp in (False, True):
        for dz in (-200, 0, 200):
            keys.append((fp, dz)); Us.append(P.incident(dz=-dz, focus_pol=fp))
    for (fp, dz), E in zip(keys, propagate_pade_batch(P, Us, wall)):
        name = {(False, False): "iso", (True, False): "illum", (False, True): "wall", (True, True): "full"}[(fp, wall)]
        out[f"{name}_dz{dz}"] = list(zernike_fit(*P.farfield(E, Nf=81, NA=NA), NA=NA))
        print(name, dz, "Z6 %.4f Z11 %.4f Z12 %.4f Z14 %.4f" % tuple(out[f"{name}_dz{dz}"][k-1] for k in (6, 11, 12, 14)), flush=True)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "intrinsic.json"), "w"))
