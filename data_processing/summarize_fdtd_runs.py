"""
把一个文件夹里所有 v8/v9 格式的 .mat 汇总成一张 CSV（我需要的就是这张表）。

用法:  改好下面 DATA_DIRS / OUT_CSV 后，直接  python summarize_fdtd_runs.py
      （也可以命令行传路径：python summarize_fdtd_runs.py <文件夹或 .mat ...>）
依赖:  numpy, h5py, scipy

每行：文件名 + 元数据（d, t, dz, n, k, pol, scalar, 注入模式/系数 …，有就记）
     + farfield_Ex 相位在 NA<=NA_FIT（默认 0.25）内的 Noll Z1–Z15（mλ，与汇报相同的定义）+ 拟合残差
     + 远场 x/y 不对称 A_xy=(Iy-Ix)/(Iy+Ix) 在 θ=4,7,10,12,14.5° + T_raw
     + 第二个 CSV：远场角向分解 W0(s)、W2(s)（像散的真实径向函数，不经 Zernike 投影）
     + 监视器裁剪测试：用近场 Ex 自己做远场（nf_full = 全监视器，nf_crop400 = 裁到 ±400 nm），
       给出 Z5/Z6/Z11/Z12/Z14 —— 两者差别大的项不可信
"""
import sys, os, glob, csv
import numpy as np
from math import factorial

# ============================ 只需要改这里 ============================
# Default paths are relative to the repository root (raw .mat files are not deposited).
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 要汇总的文件夹（可以写多个；会读取每个文件夹里所有 .mat，不进子文件夹）
DATA_DIRS = [
    os.path.join(REPO, "raw_fdtd_output"),    # ← 放 LSF 脚本输出的 .mat 的文件夹
]
# 输出的 CSV 路径
OUT_CSV = os.path.join(REPO, "results", "fdtd_runs_summary.csv")
# 远场角向分解（每个算例的 W0(s)、W2(s) 径向曲线）输出到这里
OUT_RADIAL = os.path.join(REPO, "results", "fdtd_runs_radial.csv")
# Zernike 拟合口径（远场方向余弦半径）。与 task1 / 以前所有汇报一致：0.25
NA_FIT = 0.25
# =====================================================================

NOLL = {1:(0,0),2:(1,1),3:(1,-1),4:(2,0),5:(2,-2),6:(2,2),7:(3,-1),8:(3,1),9:(3,-3),10:(3,3),
        11:(4,0),12:(4,2),13:(4,-2),14:(4,4),15:(4,-4)}
def zern(j, r, th):
    n, m = NOLL[j]; am = abs(m)
    R = sum((-1)**s*factorial(n-s)/(factorial(s)*factorial((n+am)//2-s)*factorial((n-am)//2-s))*r**(n-2*s)
            for s in range((n-am)//2+1))
    if m == 0: return np.sqrt(n+1)*R
    return np.sqrt(2*(n+1))*R*(np.cos(am*th) if m > 0 else np.sin(am*th))

META = ["d_target","thickness","delta_z","focus_z","n_mat","k_mat","use_pec","use_scalar","pol_ang",
        "noll_inj","c_signed","i_set","noll_j","c_rms","inj_sign","signed_input_mlambda","block_id",
        "monitor_half_fixed","T_raw","is_intrinsic","no_film","mesh_div","dx_fixed",
        "cap_n","cap_k","cap_t","cap_pos","ell_e","fine_span","ref_code",
        "job_id","outer_ratio","mesh_acc","mon_gap","pad_xy","margin_lambda","shutoff_min","npw_mult","npw_used"]
# ↑ 2026-10-21：补上 v12 以后脚本记录的数值设置（精细区、平面波数、job 编号等）。
#   旧版只记到 no_film，v16 的检查算例（平面波数 ×3、精细区 960）会和正式算例分不开。

def load(path):
    try:
        import h5py
        f = h5py.File(path, "r")
        def get(k):
            v = f[k][()]
            if v.dtype.names and "real" in v.dtype.names:
                v = v["real"] + 1j*v["imag"]
            v = np.squeeze(v)
            return v.T if v.ndim == 2 else v          # MATLAB v7.3 is column-major
        keys = list(f.keys())
    except OSError:
        from scipy.io import loadmat
        f = loadmat(path); keys = [k for k in f if not k.startswith("__")]
        get = lambda k: np.squeeze(f[k])
    return keys, get

def analyse(path):
    keys, get = load(path)
    row = {"file": os.path.basename(path)}
    for k in META:
        if k in keys:
            v = np.ravel(get(k))
            if v.size == 1: row[k] = float(np.real(v[0]))
    ux, uy = np.ravel(get("ux")), np.ravel(get("uy"))
    FEx = get("farfield_Ex")
    # 偏振不是 0° 时，用共偏振分量 E_co = Ex cosα + Ey sinα 做分析（Zernike 仍在实验室坐标系）
    alpha = np.radians(row.get("pol_ang", 0.0) or 0.0)
    if abs(alpha) > 1e-9 and "farfield_Ey" in keys:
        FEx = FEx*np.cos(alpha) + get("farfield_Ey")*np.sin(alpha)
    UX, UY = np.meshgrid(ux, uy, indexing="ij")
    NA = NA_FIT
    m = UX**2+UY**2 <= NA**2*(1+1e-9)
    r = np.hypot(UX[m], UY[m])/NA; th = np.arctan2(UY[m], UX[m])
    i0 = np.unravel_index(np.argmin(UX**2+UY**2), UX.shape)
    ph = np.angle(FEx[m]/FEx[i0])/(2*np.pi)
    Z = np.stack([zern(j, r, th) for j in range(1, 16)], 1)
    c, *_ = np.linalg.lstsq(Z, ph, rcond=None)
    for j in range(1, 16): row[f"Z{j}"] = c[j-1]*1e3
    row["RMS4"] = np.sqrt(np.sum((c[4:15]*1e3)**2))
    row["fit_resid_mlam"] = np.sqrt(np.mean((ph-Z@c)**2))*1e3
    I = np.abs(FEx)**2
    for k in ("farfield_Ey", "farfield_Ez"):
        if k in keys: I = I + np.abs(get(k))**2
    from scipy.interpolate import RegularGridInterpolator
    fI = RegularGridInterpolator((ux, uy), I)
    for tdeg in (4, 7, 10, 12, 14.5):
        s = np.sin(np.radians(tdeg))
        Ix = 0.5*(fI([s, 0])[0]+fI([-s, 0])[0]); Iy = 0.5*(fI([0, s])[0]+fI([0, -s])[0])
        row[f"Axy_{tdeg}"] = (Iy-Ix)/(Iy+Ix)
    # ---- 监视器裁剪测试：用近场 Ex 重做远场，半宽 400 nm（原始 600 nm）----
    if all(k in keys for k in ("Ex", "x", "y", "lambda0")):
        Ex = get("Ex"); x = np.ravel(get("x")); y = np.ravel(get("y"))
        if abs(alpha) > 1e-9 and "Ey" in keys:
            Ex = Ex*np.cos(alpha) + get("Ey")*np.sin(alpha)
        lam = float(np.ravel(get("lambda0"))[0]); kk = 2*np.pi/lam
        wx, wy = np.gradient(x), np.gradient(y)
        gg = np.linspace(-NA, NA, 81); GX, GY = np.meshgrid(gg, gg, indexing="ij")
        mm = GX**2+GY**2 <= NA**2*(1+1e-9)
        rr = np.hypot(GX[mm], GY[mm])/NA; tt = np.arctan2(GY[mm], GX[mm])
        ZZ = np.stack([zern(j, rr, tt) for j in range(1, 16)], 1)
        for half in (None, 400e-9):
            sel_x = np.ones_like(x, bool) if half is None else np.abs(x) <= half
            sel_y = np.ones_like(y, bool) if half is None else np.abs(y) <= half
            Mx = np.exp(-1j*kk*np.outer(gg, x[sel_x]))*wx[sel_x]
            My = np.exp(-1j*kk*np.outer(gg, y[sel_y]))*wy[sel_y]
            F = Mx @ Ex[np.ix_(sel_x, sel_y)] @ My.T
            ph = np.angle(F[mm]/F[40, 40])/(2*np.pi)
            cc, *_ = np.linalg.lstsq(ZZ, ph, rcond=None)
            tag = "nf_full" if half is None else "nf_crop400"
            for j in (5, 6, 11, 12, 14):
                row[f"{tag}_Z{j}"] = cc[j-1]*1e3
    # ---- 远场角向分解：F(s,φ) = F0(s) + F2(s) cos2φ + ... ----
    from scipy.interpolate import RegularGridInterpolator as RGI
    fr = RGI((ux, uy), FEx.real); fi = RGI((ux, uy), FEx.imag)
    phis = np.linspace(0, 2*np.pi, 181)[:-1]
    radial = []
    for sv in np.round(np.arange(0.01, 0.2501, 0.01), 3):
        pts = np.stack([sv*np.cos(phis), sv*np.sin(phis)], 1)
        Fp = fr(pts) + 1j*fi(pts)
        F0 = Fp.mean(); F2c = 2*(Fp*np.cos(2*phis)).mean(); F2s = 2*(Fp*np.sin(2*phis)).mean()
        F4c = 2*(Fp*np.cos(4*phis)).mean()
        radial.append({"file": row["file"], "s": sv,
                       "W0_mlam": np.angle(F0/FEx[i0])/(2*np.pi)*1e3,      # 轴对称相位（含离焦/球差）
                       "W2c_mlam": np.imag(F2c/F0)/(2*np.pi)*1e3,           # cos2φ 相位 = 像散的径向函数
                       "A2c": np.real(F2c/F0),                               # cos2φ 振幅（强度各向异性）
                       "W2s_mlam": np.imag(F2s/F0)/(2*np.pi)*1e3,           # sin2φ（应≈0，除非偏振 45°）
                       "W4c_mlam": np.imag(F4c/F0)/(2*np.pi)*1e3})
    row["_radial"] = radial
    return row

if __name__ == "__main__":
    files = []
    targets = sys.argv[1:] if len(sys.argv) > 1 else DATA_DIRS
    for a in targets:
        if not os.path.exists(a):
            print("路径不存在，跳过:", a); continue
        files += sorted(glob.glob(os.path.join(a, "*.mat"))) if os.path.isdir(a) else [a]
    rows = []
    for p in files:
        try:
            rows.append(analyse(p)); print("ok  ", os.path.basename(p))
        except Exception as e:
            print("FAIL", os.path.basename(p), e)
    cols = ["file"] + [k for k in META if any(k in r for r in rows)] + \
           [f"Z{j}" for j in range(1, 16)] + ["RMS4", "fit_resid_mlam"] + [f"Axy_{t}" for t in (4, 7, 10, 12, 14.5)] + \
           [f"{tag}_Z{j}" for tag in ("nf_full", "nf_crop400") for j in (5, 6, 11, 12, 14)]
    out = OUT_CSV if len(sys.argv) <= 1 else "pdi_runs_summary.csv"
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, "") for k in cols})
    print(f"\nwrote {out}  ({len(rows)} rows)")
    out_r = OUT_RADIAL if len(sys.argv) <= 1 else "pdi_runs_radial.csv"
    rcols = ["file", "s", "W0_mlam", "W2c_mlam", "A2c", "W2s_mlam", "W4c_mlam"]
    with open(out_r, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=rcols); w.writeheader()
        for r in rows:
            for q in r.get("_radial", []): w.writerow(q)
    print(f"wrote {out_r}")
