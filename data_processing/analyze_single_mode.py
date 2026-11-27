"""
多幅度 H1 / H2 统一重算（第 3 节用）
================================================================================
主数据：v16（Z4–Z15 × ±12 / ±25 / ±50 / ±100 全部重跑，监视器 600 nm，同一批次同一个零注入基准）。
旧批次 v8 / v9b / v15 / refcheck 以及检查算例（v8 Block 3 与 v16 Block E 的监视器 800 nm、平面波数 ×3、
精细区 960 nm）只用来对照，写进"对照"一节和 reproducibility.csv。对基准结构 Cr d195 t150 dz0 pol0 算：

  1. 每个幅度 h 的 H1、H2（式 (5)）——正文约定：H1 已反号，H2 不变（停车场第 0 条）；
  2. 用全部幅度拟合 奇部 = H1·c + H3·c³ (+ H5·c⁵)，偶部 = H2·c² + H4·c⁴ (+ H6·c⁶)，
     给出外推到 c → 0 的 H1₀、H2₀，以及每个幅度下高阶项占的比例 H(h)/H₀ − 1；
  3. 展开的适用范围：用 ±12 的 H1、H2 预测其他幅度的 Δb，误差 = ‖真值 − 预测‖/‖真值‖（输出 Z4–Z15），
     并插值出误差达到 5%、10% 时的幅度；
  4. 检查：C2v 对称禁戒项的最大残差；跨批次基准；npw_used 是否一致；拟合残差；透过率随幅度的变化。

每个算例按"批次@监视器半宽[_设置]"分组（如 v16@600、v16@800、v16@600_npw3、v8@600、v8@800），
偶部基准一律用同组的零注入（v15 → refcheck，v9b → v8，同一监视器、同一设置）。

用法：
    python analyze_single_mode.py  <summary1.csv> <summary2.csv> ...      （或改下面的 CSV_IN）
输入 CSV 由 summarize_fdtd_runs.py 生成（每个批次一个也行，混在一起也行）。
依赖：numpy
"""
import csv, os, re, sys
from collections import defaultdict
import numpy as np

# ============================ 只需要改这里 ============================
# Default paths are relative to the repository root.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_IN = [
    os.path.join(REPO, "data", "fdtd_summaries", "single_mode_amplitude_scan_summary.csv"),
    # 旧批次（v8 / v9b / v15 / refcheck）只用于对照，未随仓库公开；有的话可以加在这里
]
OUT_DIR = os.path.join(REPO, "results", "single_mode")
# 按文件名识别批次（从上往下，第一个匹配的生效）；不匹配的行不用
BATCH_RULES = [
    ("v16", r"_v16_"),
    ("v15", r"_v15_"),
    ("refcheck", r"refcheck|_REF\d{8}_"),     # refcheck 的文件名是 euv_PDItheory_REF20261019_…
    ("v8", r"_v8_"),
    ("v9", r"_v9_b4_"),           # v9b 里只用 Z4 ±50
]
# 每个批次的偶部基准用哪个批次的零注入
BASE_OF = {"v16": "v16", "v15": "refcheck", "refcheck": "refcheck", "v8": "v8", "v9": "v8"}
# 主值只取这些组（从左往右优先）；其他组只用来对照。想用旧数据补缺时可加 "v15@600"、"v8@600" 等
PRIMARY = ["v16@600"]
REF_AMP = 12            # 用这个幅度的 H1、H2 预测其他幅度（3.4 节"适用范围"）
PAPER_SIGN = -1         # 正文约定：c_正文 = −c_脚本 → 奇部（H1、H3、H5）反号；偶部不变
# =====================================================================

NZ = 15
OUT_K = list(range(4, 16))          # 误差范数统计的输出项 Z4–Z15
# C2v（x 偏振 + 圆孔）下各 Zernike 的对称类：(x→−x 的宇称, y→−y 的宇称)
CLS = {1: (1, 1), 2: (-1, 1), 3: (1, -1), 4: (1, 1), 5: (-1, -1), 6: (1, 1), 7: (1, -1), 8: (-1, 1),
       9: (1, -1), 10: (-1, 1), 11: (1, 1), 12: (1, 1), 13: (-1, -1), 14: (1, 1), 15: (-1, -1)}


def _f(r, k, default=None):
    try:
        return float(r.get(k, ""))
    except (TypeError, ValueError):
        return default


def batch_of(fname):
    for name, pat in BATCH_RULES:
        if re.search(pat, fname):
            return name
    return None


def injection(r):
    """返回 (Noll j, 脚本约定的系数 mλ)；零注入返回 (0, 0)"""
    if _f(r, "signed_input_mlambda") is not None:                 # v8 格式
        j, c = int(_f(r, "noll_j", 0) or 0), _f(r, "signed_input_mlambda", 0.0)
    else:                                                           # v9 以后：noll_inj + c_signed（λ）
        j, c = int(_f(r, "noll_inj", 0) or 0), 1e3 * (_f(r, "c_signed", 0.0) or 0.0)
    if abs(c) < 1e-9:                                               # 零注入（refcheck 记为 noll_inj = −1、c = 0）
        return 0, 0.0
    if j < 0:                                                       # 多模式注入（v13 之类），不用
        return None
    return j, c


def is_baseline_structure(r):
    """基准结构（监视器、精细区、平面波数不在这里筛，放进分组标签）"""
    ok = (abs((_f(r, "d_target", 195e-9) or 0) - 195e-9) < 1e-10 and
          abs((_f(r, "thickness", 150e-9) or 0) - 150e-9) < 1e-10 and
          abs(_f(r, "delta_z", 0.0) or 0.0) < 1e-10 and
          abs((_f(r, "n_mat", 0.71) or 0) - 0.71) < 1e-6 and abs((_f(r, "k_mat", 0.28) or 0) - 0.28) < 1e-6 and
          abs(_f(r, "pol_ang", 0.0) or 0.0) < 1e-6 and
          not (_f(r, "use_pec", 0) or 0) and not (_f(r, "use_scalar", 0) or 0) and
          abs((_f(r, "ell_e", 1.0) or 1.0) - 1.0) < 1e-9 and
          int(_f(r, "mesh_div", 12) or 12) == 12)
    if "no_film" in r and (_f(r, "no_film", 0) or 0):
        ok = False
    return ok


def load(paths):
    rows = []
    for p in paths:
        if not os.path.exists(p):
            print("  找不到，跳过：", p)
            continue
        with open(p, encoding="utf-8-sig") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def collect(rows):
    base = defaultdict(list)      # batch -> [(file, b, T, resid, npw)]
    inj = defaultdict(dict)       # (j, |c|, sign) -> {batch: rec}
    dup_diff = []
    for r in rows:
        f = r["file"]
        b = batch_of(f)
        if b is None or not is_baseline_structure(r):
            continue
        # 设置优先读 CSV 列；旧版 summarize_fdtd_runs.py 没有这些列时，从 v16 的文件名后缀（_mon600_fs960_npw3）读
        #   注意 v8 文件名里的 "_fs0_" 是另一个开关，不是精细区，所以只认 3–4 位数的 _fsNNN
        mm = re.search(r"_mon(\d+)", f); mf = re.search(r"_fs(\d{3,4})(?=[_.])", f); mn = re.search(r"_npw(\d+)", f)
        mon = _f(r, "monitor_half_fixed"); mon = round(1e9 * mon) if mon else (int(mm.group(1)) if mm else 600)
        fs = _f(r, "fine_span"); fs = round(1e9 * fs) if fs else (int(mf.group(1)) if mf else 640)
        npw = _f(r, "npw_mult"); npw = npw if npw is not None else (float(mn.group(1)) if mn else 0)
        b = b + "@" + str(mon)
        if fs != 640: b += f"_fs{fs}"
        if npw: b += f"_npw{npw:g}"
        jc = injection(r)
        if jc is None:
            continue
        j, c = jc
        vec = np.array([float(r[f"Z{i}"]) for i in range(1, NZ + 1)])
        rec = dict(batch=b, file=f, b=vec, T=_f(r, "T_raw"), resid=_f(r, "fit_resid_mlam"), npw=_f(r, "npw_used"))
        if j == 0:
            base[b].append(rec)
            continue
        key = (j, round(abs(c), 6), int(np.sign(c)))
        if b in inj[key]:                                # 同批次重复（v8 b2 与 H1pm50）：应逐位一致
            dup_diff.append((key, inj[key][b]["file"], f, float(np.max(np.abs(inj[key][b]["b"] - vec)))))
            continue
        inj[key][b] = rec
    return base, inj, dup_diff


def baseline(base, batch):
    name, rest = batch.split("@", 1)
    src = BASE_OF.get(name, name) + "@" + rest            # 同一监视器、同一设置
    cand = base.get(src, [])
    note = "" if src == batch else f"偶部基准取自 {src}"
    if not cand:
        return None, f"⚠ {batch} 没有同设置的零注入基准 {src}，偶部不算"
    if len(cand) > 1:
        spread = max(np.max(np.abs(c["b"] - cand[0]["b"])) for c in cand)
        note += f"（{src} 有 {len(cand)} 个零注入，最大差 {spread:.2e} mλ，取第一个）"
    return cand[0], note


def fit_series(cs, y, power0):
    """y(c) = Σ_m p_m c^(power0 + 2m)；点数 2–3 用两项，≥ 4 用三项（最小二乘）"""
    cs = np.asarray(cs, float); y = np.asarray(y, float)
    nt = 1 if len(cs) == 1 else (2 if len(cs) <= 3 else 3)
    A = np.stack([cs ** (power0 + 2 * m) for m in range(nt)], 1)
    p, *_ = np.linalg.lstsq(A, y, rcond=None)
    return p


def interp_amp(cs, errs, level):
    """按 E ∝ c^p 求误差达到 level 的幅度。范围内：相邻两点对数插值；范围外：用最近一段的 p 外推（标"外推"）；
    只有一个点：假设 p = 2（截断误差的主项，见 2.5 节），标"p=2"。"""
    pts = [(c, e) for c, e in zip(cs, errs) if e > 0]
    if not pts:
        return "—"
    if len(pts) == 1:
        c1, e1 = pts[0]
        return f"≈{c1 * (level / e1) ** 0.5:.0f}（p=2）"
    for (c1, e1), (c2, e2) in zip(pts, pts[1:]):
        if e1 <= level <= e2:
            p = np.log(e2 / e1) / np.log(c2 / c1)
            return f"{c1 * (level / e1) ** (1 / p):.0f}"
    (c1, e1), (c2, e2) = (pts[0], pts[1]) if level < pts[0][1] else (pts[-2], pts[-1])
    p = np.log(e2 / e1) / np.log(c2 / c1)
    if p <= 0:
        return "—"
    return f"≈{c1 * (level / e1) ** (1 / p):.0f}（外推）"


def main(paths):
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load(paths)
    base, inj, dups = collect(rows)
    log = []
    P = lambda s="": (print(s), log.append(s))

    P("# 多幅度 H1 / H2 重算结果\n")
    P(f"输入：{len(rows)} 行；基准结构的零注入：" + "，".join(f"{k} {len(v)} 个" for k, v in base.items()))
    for key, f1, f2, d in dups:
        P(f"- 重复算例 Z{key[0]} {key[2] * key[1]:+g}：{f1} 与 {f2} 最大差 {d:.2e} mλ")

    # ---------- 1. 每个 (j, h) 的奇部、偶部 ----------
    amps = sorted({k[1] for k in inj})
    modes = sorted({k[0] for k in inj})
    odd = {}; even = {}; meta = {}; repro = []
    rank = lambda b: PRIMARY.index(b) if b in PRIMARY else len(PRIMARY)
    for j in modes:
        for h in amps:
            both = sorted(set(inj.get((j, h, 1), {})) & set(inj.get((j, h, -1), {})), key=rank)
            if not both:
                if (j, h, 1) in inj or (j, h, -1) in inj:
                    P(f"- ⚠ Z{j} ±{h:g} 没有同一批次的 + 和 − 成对，未使用")
                continue
            per = {}
            for b in both:                                   # 每个批次各自算奇部、偶部（偶部用本批次基准）
                p, m = inj[(j, h, 1)][b], inj[(j, h, -1)][b]
                b0, note = baseline(base, b)
                o = PAPER_SIGN * (p["b"] - m["b"]) / 2           # 正文约定
                e = (p["b"] + m["b"] - 2 * b0["b"]) / 2 if b0 is not None else None
                per[b] = dict(odd=o, even=e, b0=b0, p=p, m=m, note=note)
            b = both[0]
            if b not in PRIMARY:
                continue                                     # 没有主值组的数据：不进主表
            odd[(j, h)] = per[b]["odd"]
            if per[b]["even"] is not None:
                even[(j, h)] = per[b]["even"]
            meta[(j, h)] = dict(batch=b, note=per[b]["note"], b0=per[b]["b0"], p=per[b]["p"], m=per[b]["m"],
                                others=both[1:])
            for b2 in both[1:]:
                repro.append((j, h, b, b2, per[b], per[b2]))

    P("\n## 数据覆盖（批次）\n")
    P("| 模式 | " + " | ".join(f"±{h:g}" for h in amps) + " |")
    P("|---|" + "---|" * len(amps))
    for j in modes:
        P(f"| Z{j} | " + " | ".join((meta[(j, h)]["batch"] + "".join(f"（+{o}）" for o in meta[(j, h)]["others"]))
                                    if (j, h) in meta else "—" for h in amps) + " |")
    P("（括号内为同一点的其他批次，只用于复现性检查）")
    notes = sorted({(m["batch"], m["note"]) for m in meta.values() if m["note"]})
    for b, n in notes:
        P(f"- {b}：{n}")

    # ---------- 复现性：同一 (模式, 幅度) 在不同批次的结果 ----------
    if repro:
        P("\n## 对照：主值组与其他组（旧批次、监视器 800 nm、平面波数 ×3、精细区 960 nm）\n")
        P("raw = 原始系数 b(±h) 在 Z2–Z15 上的最大差（含本征值的批次漂移）；奇部、偶部 = 扣除各自批次零注入后的最大差（mλ）；")
        P("主元素 = 该输入下 |奇部| 最大的输出项与 |偶部| 最大的输出项的相对差。\n")
        P("| 输入 | 主值批次 | 对照批次 | raw 最大差 | 奇部最大差 | 偶部最大差 | 主 H1 元素 | 相对差 | 对角 H1 相对差 | 主 H2 元素 | 相对差 |")
        P("|---|---|---|---|---|---|---|---|---|---|---|")
        rep_rows = []
        for j, h, b1, b2, r1, r2 in repro:
            raw = max(np.max(np.abs(r1["p"]["b"] - r2["p"]["b"])[1:]), np.max(np.abs(r1["m"]["b"] - r2["m"]["b"])[1:]))   # 不含 Z1（平移）
            do = np.max(np.abs(r1["odd"] - r2["odd"])[1:])
            de = np.max(np.abs(r1["even"] - r2["even"])[1:]) if r1["even"] is not None and r2["even"] is not None else np.nan
            k1 = int(np.argmax(np.abs(r1["odd"][3:]))) + 3          # 主元素只在 Z4–Z15 里找
            rel1 = r2["odd"][k1] / r1["odd"][k1] - 1
            reld = r2["odd"][j - 1] / r1["odd"][j - 1] - 1      # 对角元 Zj→Zj
            if r1["even"] is not None and r2["even"] is not None:
                k2 = int(np.argmax(np.abs(r1["even"][3:]))) + 3
                rel2 = r2["even"][k2] / r1["even"][k2] - 1; e_lab = f"Z{j}→Z{k2 + 1}"
            else:
                rel2 = np.nan; e_lab = "—"
            P(f"| Z{j} ±{h:g} | {b1} | {b2} | {raw:.1e} | {do:.1e} | {de:.1e} | Z{j}→Z{k1 + 1} | {rel1 * 100:+.2f}% | {reld * 100:+.1f}% | "
              f"{e_lab} | {rel2 * 100:+.2f}% |")
            rep_rows.append([f"Z{j}", h, b1, b2, raw, do, de, f"Z{k1 + 1}", rel1, reld, e_lab, rel2])
        with open(os.path.join(OUT_DIR, "reproducibility.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["in", "h", "主值批次", "对照批次", "raw最大差", "奇部最大差", "偶部最大差", "主H1输出", "H1相对差",
                        "对角H1相对差", "主H2元素", "H2相对差"])
            w.writerows(rep_rows)
        P("\n判读：同设置的旧批次（如 v8@600）奇部、偶部最大差 ≲ 0.002 mλ（refcheck 水平）即视为复现；"
          "不同设置（@800、_npw3、_fs960）的差就是该数值参数带来的变化，判据见 v12：主要元素 < 2% 可忽略。")

    # ---------- 2. 每个幅度的 H1、H2 + 拟合 ----------
    H1 = {}; H2 = {}; fit1 = {}; fit2 = {}
    for (j, h), v in odd.items():
        H1[(j, h)] = v / h
    for (j, h), v in even.items():
        H2[(j, h)] = v / h ** 2
    for j in modes:
        hs = [h for h in amps if (j, h) in odd]
        if hs:
            Y = np.array([odd[(j, h)] for h in hs])
            fit1[j] = (hs, np.array([fit_series(hs, Y[:, k], 1) for k in range(NZ)]))
        hs = [h for h in amps if (j, h) in even]
        if hs:
            Y = np.array([even[(j, h)] for h in hs])
            fit2[j] = (hs, np.array([fit_series(hs, Y[:, k], 2) for k in range(NZ)]))

    def write_table(path, H, fit, scale):
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["in", "out"] + [f"H@{h:g}" for h in amps] + ["H_0(外推)"] +
                       [f"高阶占比@{h:g}" for h in amps] + [f"|输出|@{h:g} (mλ)" for h in amps])
            for j in modes:
                if j not in fit:
                    continue
                hs, coef = fit[j]
                for k in range(1, NZ + 1):
                    vals = [H.get((j, h), [np.nan] * NZ)[k - 1] if (j, h) in H else np.nan for h in amps]
                    h0 = coef[k - 1, 0]
                    share = [(v / h0 - 1) if np.isfinite(v) and abs(h0) > 0 else np.nan for v in vals]
                    outs = [abs(v) * h ** scale if np.isfinite(v) else np.nan for v, h in zip(vals, amps)]
                    w.writerow([f"Z{j}", f"Z{k}"] + [f"{x:.6e}" if np.isfinite(x) else "" for x in vals] +
                               [f"{h0:.6e}"] + [f"{x:+.4f}" if np.isfinite(x) else "" for x in share] +
                               [f"{x:.4f}" if np.isfinite(x) else "" for x in outs])

    write_table(os.path.join(OUT_DIR, "H1_by_amplitude.csv"), H1, fit1, 1)
    write_table(os.path.join(OUT_DIR, "H2_by_amplitude.csv"), H2, fit2, 2)

    # 正文用的矩阵：h = REF_AMP（缺的模式用最小可用幅度），行 = 输出 Z1–Z15，列 = 输入
    for name, H, unit in (("H1", H1, "无量纲，正文约定"), ("H2", H2, "1/mλ")):
        with open(os.path.join(OUT_DIR, f"{name}_matrix_h{REF_AMP}.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            used = {j: min([h for h in amps if (j, h) in H], key=lambda h: abs(h - REF_AMP), default=None) for j in modes}
            w.writerow([f"{name}（{unit}）：行 = 输出，列 = 输入；括号内为所用幅度"] +
                       [f"in Z{j} (h={used[j]:g})" if used[j] else f"in Z{j}" for j in modes])
            for k in range(1, NZ + 1):
                w.writerow([f"out Z{k}"] + [f"{H[(j, used[j])][k - 1]:.6e}" if used[j] else "" for j in modes])

    # 屏幕上列出主要元素（与 v15 记录第 3、4 节同一组）
    want1 = [(4, 4), (4, 6), (4, 11), (5, 5), (5, 13), (6, 4), (6, 6), (6, 12), (7, 7), (7, 9), (8, 8), (8, 10),
             (9, 9), (10, 10), (11, 4), (11, 11), (12, 6), (12, 12), (13, 5), (13, 13), (14, 14), (15, 15)]
    want2 = [(4, 4), (5, 14), (6, 14), (7, 6), (8, 6), (7, 4), (8, 4), (9, 4), (10, 4), (11, 4), (14, 4), (15, 4),
             (9, 6), (14, 6)]
    for title, H, fit, want, sc, unit in (("一阶 H1（正文约定，×10⁻³）", H1, fit1, want1, 1e3, ""),
                                          ("二阶 H2（×10⁻⁵ /mλ）", H2, fit2, want2, 1e5, "")):
        P(f"\n## {title}\n")
        P("| 输入→输出 | " + " | ".join(f"@{h:g}" for h in amps) + " | 外推 c→0 | " +
          " | ".join(f"高阶占比 @{h:g}" for h in amps) + " |")
        P("|---|" + "---|" * (2 * len(amps) + 1))
        for j, k in want:
            if j not in fit:
                continue
            vals = [H[(j, h)][k - 1] if (j, h) in H else np.nan for h in amps]
            h0 = fit[j][1][k - 1, 0]
            P(f"| Z{j}→Z{k} | " + " | ".join(f"{v * sc:.2f}" if np.isfinite(v) else "—" for v in vals) +
              f" | {h0 * sc:.2f} | " +
              " | ".join(f"{(v / h0 - 1) * 100:+.1f}%" if np.isfinite(v) and h0 else "—" for v in vals) + " |")

    # ---------- 3. 展开的适用范围 ----------
    P(f"\n## 展开的适用范围：用 ±{REF_AMP} 的 H1、H2 预测其他幅度（输出 Z4–Z15）\n")
    P("误差 = ‖真值 − 预测‖ / ‖真值‖，真值 = [Δb(+h), Δb(−h)]（Δb 相对同批次零注入）。")
    P("E1 只用 H1；E2 用 H1 + H2。最后两列为 E2 达到 5%、10% 时的幅度（按 E ∝ h^p 对数插值）。\n")
    P("| 输入 | " + " | ".join(f"E1 @{h:g}" for h in amps) + " | " + " | ".join(f"E2 @{h:g}" for h in amps) +
      " | ‖残差‖ @最大幅度 (mλ) | E2=5% | E2=10% |")
    P("|---|" + "---|" * (2 * len(amps) + 3))
    err_rows = []
    kk = [k - 1 for k in OUT_K]
    for j in modes:
        if (j, REF_AMP) not in H1 or (j, REF_AMP) not in H2:
            continue
        h1, h2 = H1[(j, REF_AMP)], H2[(j, REF_AMP)]
        E1 = []; E2 = []; R = []
        for h in amps:
            if (j, h) not in meta or (j, h) not in even:
                E1.append(np.nan); E2.append(np.nan); R.append(np.nan); continue
            mt = meta[(j, h)]; b0 = mt["b0"]["b"]
            # 正文约定：c_正文 = PAPER_SIGN·c_脚本；脚本 +h 算例对应 c_正文 = PAPER_SIGN·h
            true = np.concatenate([(mt["p"]["b"] - b0)[kk], (mt["m"]["b"] - b0)[kk]])
            ct = PAPER_SIGN * h
            pred1 = np.concatenate([(h1 * ct)[kk], (h1 * -ct)[kk]])
            pred2 = np.concatenate([(h1 * ct + h2 * ct ** 2)[kk], (h1 * -ct + h2 * ct ** 2)[kk]])
            nt = np.linalg.norm(true)
            E1.append(np.linalg.norm(true - pred1) / nt); E2.append(np.linalg.norm(true - pred2) / nt)
            R.append(np.linalg.norm(true - pred2) / np.sqrt(2))
            err_rows.append([f"Z{j}", h, E1[-1], E2[-1], R[-1], nt / np.sqrt(2),
                             mt["p"]["T"], mt["m"]["T"], mt["b0"]["T"], mt["p"]["resid"], mt["m"]["resid"]])
        hs_ok = [h for h, e in zip(amps, E2) if np.isfinite(e) and h > REF_AMP]
        es_ok = [e for h, e in zip(amps, E2) if np.isfinite(e) and h > REF_AMP]
        rlast = next((r for r in reversed(R) if np.isfinite(r)), np.nan)
        P(f"| Z{j} | " + " | ".join(f"{e * 100:.1f}%" if np.isfinite(e) else "—" for e in E1) + " | " +
          " | ".join(("基准" if h == REF_AMP else f"{e * 100:.2f}%") if np.isfinite(e) else "—"
                     for h, e in zip(amps, E2)) +
          f" | {rlast:.4f} | {interp_amp(hs_ok, es_ok, 0.05)} | {interp_amp(hs_ok, es_ok, 0.10)} |")
    with open(os.path.join(OUT_DIR, "expansion_error.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["in", "h", "E1", "E2", "abs_resid_rms(mλ)", "|Δb|_rms(mλ)", "T(+h)", "T(−h)", "T(0)",
                    "fit_resid(+h)", "fit_resid(−h)"])
        w.writerows(err_rows)

    # ---------- 4. 检查 ----------
    P("\n## 检查\n")
    worst_odd = (0, None); worst_even = (0, None); allowed_min = np.inf
    for (j, h), v in odd.items():
        for k in range(2, NZ + 1):
            if CLS[k] != CLS[j]:
                if abs(v[k - 1]) > worst_odd[0]: worst_odd = (abs(v[k - 1]), f"Z{j}±{h:g}→Z{k}")
    for (j, h), v in even.items():
        for k in range(2, NZ + 1):
            if CLS[k] != (1, 1):
                if abs(v[k - 1]) > worst_even[0]: worst_even = (abs(v[k - 1]), f"Z{j}±{h:g}→Z{k}")
    P(f"- 对称禁戒项最大残差：奇部 {worst_odd[0]:.1e} mλ（{worst_odd[1]}），偶部 {worst_even[0]:.1e} mλ（{worst_even[1]}）")
    allrec = [rec for d in inj.values() for rec in d.values()] + [b for v in base.values() for b in v]
    npws = sorted({rec["npw"] for rec in allrec if rec["npw"] is not None and rec["batch"] in PRIMARY})
    if npws:
        P(f"- v16 正式算例的 npw_used：{npws}" + ("（一致）" if len(npws) == 1 else "  ⚠ 不一致，检查 .fsp 里的平面波数"))
    res = defaultdict(list)
    for (j, h, s), d in inj.items():
        for rec in d.values():
            if rec["resid"] is not None: res[h].append(rec["resid"])
    if res:
        P("- Zernike 拟合残差（Z1–Z15 之外的成分，mλ rms）最大值：" +
          "，".join(f"±{h:g}: {max(v):.4f}" for h, v in sorted(res.items())))
    for b, v in base.items():
        if v[0]["T"] is not None:
            P(f"- {b} 零注入 T_raw = {v[0]['T']:.6f}，Z6 = {v[0]['b'][5]:.5f}，Z12 = {v[0]['b'][11]:.5f}，"
              f"拟合残差 {v[0]['resid'] if v[0]['resid'] is not None else float('nan'):.4f} mλ")
    # 透过率随注入幅度下降（光斑变散、照到膜上的光变多）：T(±h)/T(0) 的范围
    tr = defaultdict(list)
    for (j, h), mt in meta.items():
        t0 = mt["b0"]["T"] if mt["b0"] else None
        if t0 and mt["p"]["T"] and mt["m"]["T"]:
            tr[h].append(0.5 * (mt["p"]["T"] + mt["m"]["T"]) / t0)
    if tr:
        P("- 透过率 T(±h)/T(0)（各模式的范围）：" +
          "，".join(f"±{h:g}: {min(v):.3f}–{max(v):.3f}" for h, v in sorted(tr.items())))

    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n结果已写入：", OUT_DIR)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        args = sys.argv[1:]
        if "-o" in args:
            i = args.index("-o"); OUT_DIR = args[i + 1]; args = args[:i] + args[i + 2:]
        main(args)
    else:
        main(CSV_IN)
