"""
v17 交叉项全张量分析：从四角差分提取 T_k(i,j)，并做批次、对称性、选择规则检查

用法:  改好下面"只需要改这里"的路径后，直接  python analyze_paired_mode.py
依赖:  numpy

输入:
    paired_mode_h12_summary.csv   新版 summarize_fdtd_runs.py（含 cin4…cin15 列）汇总的 v17 结果
                      若没有 cin 列，就按 job_id 从 V17_LSF 指定的 v17 脚本的 job 表里读注入向量
    single_mode_amplitude_scan_summary.csv   v16 单模式结果（提供 H1、H2，以及批次对照用的零注入和 Z4 ±12）

约定:
    · 原始数据、对称性推算都在"脚本约定"下做；输出报告用"正文约定"（c_正文 = −c_脚本）。
      T 是 c_i·c_j 的系数，两个输入同时变号时不变，所以 T 在两种约定下相同；H1 反号、H2 不变。
    · 展开式：Δb_k = Σ_j H1_kj c_j + Σ_j H2_kj c_j² + Σ_{i<j} T_k(i,j) c_i c_j + …
    · 四角公式：T_k(i,j) = [Δb(+,+) − Δb(+,−) − Δb(−,+) + Δb(−,−)] / (4 h_i h_j)，误差 O(h²)。
    · 镜面对称（x→−x、y→−y）下每个 Zernike 有宇称 p = ±1。输入 (c_i, c_j) → (p_i c_i, p_j c_j) 时，
      Δb_k → p_k Δb_k。缺的角由已有的角按这条关系补出来。
    · 选择规则：T_k(i,j) ≠ 0 只在 p_k = p_i p_j（两个镜面都成立）时允许。

输出（OUT_DIR 文件夹）:
    report.md              检查结果和主要数字（先看这个）
    T_long.csv             全部 T_k(i,j)：输出 k、输入 i、j、T（mλ⁻¹）、是否允许、实测角数
    T_by_output_Zk.csv     每个输出项一张 12×12 对称矩阵（×10⁻⁵ mλ⁻¹），对角线填 H2（单模式）
    pair_summary.csv       每对模式：最大 |T|、所在输出、交叉项占二阶输出的比例、
                           "单模式相加" 与 "加上 T" 两种预测在 ±h 处的误差（Z4–Z15、Z5–Z15）
    symmetry_check.csv     四角全跑的对：实测角与对称推算角的差
"""
import csv, os, re, sys
from itertools import combinations
from types import SimpleNamespace
import numpy as np

# ============================ 只需要改这里 ============================
# Default paths are relative to the repository root.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SUM = os.path.join(REPO, "data", "fdtd_summaries")
V17_CSV = [os.path.join(_SUM, "paired_mode_h12_summary.csv"),        # h = 12（job 0–163）
           os.path.join(_SUM, "paired_mode_h25_h50_summary.csv")]    # h = 25、50（job 164–470）
#  ↑ 可以写多个 CSV，合在一起分析；不存在的文件会跳过并提示
V16_CSV = os.path.join(_SUM, "single_mode_amplitude_scan_summary.csv")  # v16 单模式汇总（提供 H1、H2）
OUT_DIR = os.path.join(REPO, "results", "paired_mode")                  # 结果输出文件夹（不存在会自动建）
V17_LSF = os.path.join(REPO, "fdtd_simulations", "paired_mode_h12.lsf") # 只在 CSV 没有 cin4…cin15 列时才用到
# =====================================================================

# 宇称 (p_x, p_y)：p_x 为 x→−x 下的符号，p_y 为 y→−y 下的符号
PAR = {1: (1, 1), 2: (-1, 1), 3: (1, -1), 4: (1, 1), 5: (-1, -1), 6: (1, 1), 7: (1, -1), 8: (-1, 1),
       9: (1, -1), 10: (-1, 1), 11: (1, 1), 12: (1, 1), 13: (-1, -1), 14: (1, 1), 15: (-1, -1)}
MODES = list(range(4, 16))
K415 = [k - 1 for k in range(4, 16)]          # 输出下标（0 起）
K515 = [k - 1 for k in range(5, 16)]
SIGN_TEXT = -1                                 # c_正文 = −c_脚本

# v13 的交叉系数（两点公式、±50 mλ、v8 时期设置；Z4×Z6、Z6×Z12 含一阶污染，只作参考）
V13 = {((7, 8), 5): 76.9, ((4, 6), 6): 138.8, ((6, 12), 4): 35.0, ((5, 7), 10): -34.3}


def ffloat(r, k, default=None):
    try:
        v = r.get(k, "")
        return float(v) if v not in ("", None) else default
    except ValueError:
        return default


def zvec(r):
    return np.array([float(r[f"Z{k}"]) for k in range(1, 16)])


def allowed(k, i, j):
    return all(PAR[k][m] == PAR[i][m] * PAR[j][m] for m in (0, 1))


# ----------------------------------------------------------------------------- 读 v16
def load_v16(path):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if r["file"].endswith("_mon600.mat")]
    def raw(j, c):
        hit = [r for r in rows if r["file"].endswith(f"_Z{j}c{c}_mon600.mat")]
        if not hit:
            raise SystemExit(f"v16 里找不到 Z{j} c={c} 的标准算例")
        return zvec(hit[0])
    b0 = raw(0, 0)
    H1s, H2s = {}, {}                            # 脚本约定
    for j in MODES:
        p, m = raw(j, 12) - b0, raw(j, -12) - b0
        H1s[j] = (p - m) / 24.0
        H2s[j] = (p + m) / (2 * 144.0)
    return b0, H1s, H2s, raw


# ----------------------------------------------------------------------------- 读 v17
def parse_lsf_table(path):
    tab = {}
    txt = open(path, encoding="utf-8").read()
    body = txt[txt.index("J = ["):txt.index("];")]
    for line in body.splitlines():
        m = re.match(r"\s*(\d+)\s*,(.*)", line.split("#")[0])
        if not m:
            continue
        nums = [float(x) for x in m.group(2).replace(";", "").split(",") if x.strip()]
        if len(nums) == 12:
            tab[int(m.group(1))] = np.array(nums)
    return tab


def load_v17(paths, lsf=None):
    if isinstance(paths, str):
        paths = [paths]
    rows = []
    for path in paths:
        if not os.path.exists(path):
            print(f"（跳过不存在的文件 {path}）"); continue
        rows += [r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if "_v17_" in r["file"]]
    if not rows:
        raise SystemExit("v17 CSV 里没有文件名含 _v17_ 的行")
    has_cin = all(all(f"cin{q}" in r and r[f"cin{q}"] != "" for q in range(4, 16)) for r in rows)
    tab = parse_lsf_table(lsf) if (not has_cin and lsf) else None
    if not has_cin and tab is None:
        raise SystemExit("CSV 没有 cin4…cin15 列：请用新版 summarize_fdtd_runs.py 重新汇总，或把 V17_LSF 指向 v17 脚本")
    seen, out = set(), []
    for r in rows:
        if r["file"] in seen:
            continue
        seen.add(r["file"])
        if has_cin:
            cv = np.array([ffloat(r, f"cin{q}", 0.0) for q in range(4, 16)])
        else:
            jid = int(round(ffloat(r, "job_id", -1)))
            if jid not in tab:
                m = re.search(r"_Q(\d{3})_", r["file"])
                jid = int(m.group(1)) if m else jid
            cv = tab[jid]
        cv = np.where(np.abs(cv) < 1e-9, 0.0, cv)
        out.append({"file": r["file"], "job": int(round(ffloat(r, "job_id", -1))), "c": cv, "b": zvec(r),
                    "T_raw": ffloat(r, "T_raw"), "npw": ffloat(r, "npw_used"), "resid": ffloat(r, "fit_resid_mlam")})
    return out


# ----------------------------------------------------------------------------- 主程序
def main():
    a = SimpleNamespace(v17=V17_CSV, v16=V16_CSV, out=OUT_DIR, lsf=V17_LSF if os.path.exists(V17_LSF) else None)
    if not os.path.exists(a.v16):
        raise SystemExit(f"找不到 V16_CSV = {a.v16}，请改脚本开头的路径")
    if not any(os.path.exists(x) for x in ([a.v17] if isinstance(a.v17, str) else a.v17)):
        raise SystemExit(f"V17_CSV 里的文件都不存在：{a.v17}，请改脚本开头的路径")
    os.makedirs(a.out, exist_ok=True)
    rep = []
    say = lambda s="": (rep.append(s), print(s))

    b0_16, H1s, H2s, raw16 = load_v16(a.v16)
    runs = load_v17(a.v17, a.lsf)
    say(f"# v17 交叉项分析\n\n读入 v17 算例 {len(runs)} 个；v16 单模式提供 H1、H2（h = 12 mλ）。\n")

    # ---------- 1. 批次检查 ----------
    zeros = [r for r in runs if not np.any(r["c"])]
    singles = [r for r in runs if np.count_nonzero(r["c"]) == 1]
    pairs_runs = [r for r in runs if np.count_nonzero(r["c"]) == 2]
    others = [r for r in runs if np.count_nonzero(r["c"]) > 2]
    say("## 1. 批次与设置检查\n")
    say(f"- 零注入 {len(zeros)} 个，单模式 {len(singles)} 个，双模式 {len(pairs_runs)} 个" + (f"，其他 {len(others)} 个（未用）" if others else ""))
    npws = sorted({r["npw"] for r in runs if r["npw"] is not None})
    say(f"- 平面波数 npw_used：{npws}（应只有一个值，与 v16 的 600 相同）")
    if not zeros:
        raise SystemExit("没有零注入，无法做偶部基准")
    zeros.sort(key=lambda r: r["job"])
    B0 = zeros[0]["b"]
    say(f"- 偶部基准取 {zeros[0]['file']}（job {zeros[0]['job']}）")
    for z in zeros[1:]:
        say(f"- 零注入漂移 job {z['job']} − job {zeros[0]['job']}：max|Δb| = {np.max(np.abs(z['b'] - B0)):.2e} mλ，"
            f"T_raw 差 {abs((z['T_raw'] or 0) - (zeros[0]['T_raw'] or 0)):.2e}")
    say(f"- v17 零注入 − v16 零注入：max|Δb| = {np.max(np.abs(B0 - b0_16)):.2e} mλ（≲ 1e-5 即两批可直接合用）")
    for s in singles:
        q = int(np.flatnonzero(s["c"])[0]); j = q + 4; c = s["c"][q]
        try:
            d = np.max(np.abs(s["b"] - raw16(j, int(round(c)))))
            say(f"- 单模式 Z{j} c = {c:+.0f}（脚本约定）与 v16 同一点：max|Δb| = {d:.2e} mλ")
        except SystemExit:
            say(f"- 单模式 Z{j} c = {c:+.0f}：v16 没有同一点，跳过")
    say()

    # ---------- 2. 收集角点，按对称性补齐 ----------
    corners = {}                                     # (i, j, h) -> {(si, sj): (Δb, measured?)}
    for r in pairs_runs:
        q1, q2 = np.flatnonzero(r["c"]); i, j = q1 + 4, q2 + 4
        ci, cj = r["c"][q1], r["c"][q2]
        if abs(abs(ci) - abs(cj)) > 1e-6:
            say(f"⚠ {r['file']}：两个注入幅度不同（{ci}, {cj}），跳过"); continue
        h = abs(ci)
        corners.setdefault((i, j, h), {})[(int(np.sign(ci)), int(np.sign(cj)))] = (r["b"] - B0, True)
    pk = np.array([PAR[k] for k in range(1, 16)])   # 15 × 2
    sym_rows = []
    for (i, j, h), cs in corners.items():
        meas = {s: v[0] for s, v in cs.items() if v[1]}
        ops = [(PAR[i][0], PAR[j][0], pk[:, 0]), (PAR[i][1], PAR[j][1], pk[:, 1]),
               (PAR[i][0] * PAR[i][1], PAR[j][0] * PAR[j][1], pk[:, 0] * pk[:, 1])]
        for (si, sj), db in meas.items():
            for gi, gj, gk in ops:
                tgt = (si * gi, sj * gj)
                pred = gk * db
                if tgt in meas and tgt != (si, sj):
                    d = meas[tgt] - pred
                    sym_rows.append({"pair": f"Z{i}xZ{j}", "h": h, "from": str((si, sj)), "to": str(tgt),
                                     "max_abs_diff_mlam": float(np.max(np.abs(d[3:]))),
                                     "max_abs_output_mlam": float(np.max(np.abs(meas[tgt][3:])))})
                elif tgt not in cs:
                    cs[tgt] = (pred, False)
    if sym_rows:
        with open(os.path.join(a.out, "symmetry_check.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sym_rows[0])); w.writeheader(); [w.writerow(x) for x in sym_rows]

    # ---------- 3. 四角公式 ----------
    T = {}                                            # (k, i, j, h) -> T（mλ⁻¹，两种约定相同）
    nmeas = {}
    missing = []
    for (i, j, h), cs in sorted(corners.items()):
        need = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        if not all(s in cs for s in need):
            missing.append((i, j, h, sorted(cs))); continue
        t = (cs[(1, 1)][0] - cs[(1, -1)][0] - cs[(-1, 1)][0] + cs[(-1, -1)][0]) / (4 * h * h)
        nmeas[(i, j, h)] = sum(v[1] for v in cs.values())
        for k in range(1, 16):
            T[(k, i, j, h)] = t[k - 1]
    hs = sorted({h for (_, _, _, h) in T})
    pairs_done = sorted({(i, j) for (_, i, j, h) in T if h == 12})
    say("## 2. 覆盖情况与对称性推算\n")
    say(f"- 幅度：{[float(x) for x in hs]} mλ；h = 12 时已有 {len(pairs_done)}/66 对" + ("" if len(pairs_done) == 66 else
        f"，缺：{', '.join(f'Z{i}xZ{j}' for i, j in sorted(set(combinations(MODES, 2)) - set(pairs_done)))}"))
    for i, j, h, have in missing:
        say(f"- ⚠ Z{i}xZ{j} @ {h:g}：只有角 {have}，补不齐四角，没算")
    if sym_rows:
        md = max(x["max_abs_diff_mlam"] for x in sym_rows)
        say(f"- 对称推算检验（四角全跑的对，实测角 vs 由另一角推算）：最大差 {md:.2e} mλ，"
            f"共 {len(sym_rows)} 组比较，明细见 symmetry_check.csv")
    say()

    # ---------- 4. 选择规则 ----------
    say("## 3. 选择规则（p_k = p_i p_j）\n")
    for h in hs:
        fb = [abs(v) for (k, i, j, hh), v in T.items() if hh == h and k >= 4 and not allowed(k, i, j)]
        ok = [abs(v) for (k, i, j, hh), v in T.items() if hh == h and k >= 4 and allowed(k, i, j)]
        if fb:
            say(f"- h = {h:g}：禁戒元素最大 |T| = {max(fb):.2e}，允许元素最大 |T| = {max(ok):.2e} mλ⁻¹"
                f"（比值 {max(ok) / max(max(fb), 1e-30):.1e}）")
    say()

    # ---------- 5. 输出 T ----------
    with open(os.path.join(a.out, "T_long.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["h_mlam", "output_k", "input_i", "input_j", "T_per_mlam", "T_x1e5", "allowed", "n_measured_corners"])
        for (k, i, j, h), v in sorted(T.items(), key=lambda x: (x[0][3], x[0][0], x[0][1], x[0][2])):
            w.writerow([h, f"Z{k}", f"Z{i}", f"Z{j}", f"{v:.6e}", f"{v * 1e5:.4f}", int(allowed(k, i, j)), nmeas[(i, j, h)]])
    for k in range(4, 16):
        M = np.full((12, 12), np.nan)
        for a_, i in enumerate(MODES):
            M[a_, a_] = H2s[i][k - 1]                      # 对角线：单模式 H2（H2 两种约定相同）
            for b_, j in enumerate(MODES):
                if i < j and (k, i, j, 12) in T:
                    M[a_, b_] = M[b_, a_] = T[(k, i, j, 12)]
        with open(os.path.join(a.out, f"T_by_output_Z{k}.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow([f"Z{k} (x1e-5 /mλ; diag = H2)"] + [f"Z{j}" for j in MODES])
            for a_, i in enumerate(MODES):
                w.writerow([f"Z{i}"] + ["" if np.isnan(x) else f"{x * 1e5:.3f}" for x in M[a_]])

    # ---------- 6. 每对模式：交叉项有多重要、加 T 后预测多准（正文约定）----------
    H1t = {j: SIGN_TEXT * H1s[j] for j in MODES}; H2t = H2s
    prow = []
    for (i, j, h), cs in sorted(corners.items()):
        if (1, i, j, h) not in T:
            continue
        t = np.array([T[(k, i, j, h)] for k in range(1, 16)])
        res = {"naive": {"415": [0, 0], "515": [0, 0]}, "withT": {"415": [0, 0], "515": [0, 0]}}
        cross2, tot2 = 0.0, 0.0
        for (si, sj), (db, measured) in cs.items():
            if not measured:
                continue
            ci, cj = SIGN_TEXT * si * h, SIGN_TEXT * sj * h          # 正文约定的输入
            naive = H1t[i] * ci + H2t[i] * ci ** 2 + H1t[j] * cj + H2t[j] * cj ** 2
            full = naive + t * ci * cj
            for tag, ks in (("415", K415), ("515", K515)):
                res["naive"][tag][0] += np.sum((db[ks] - naive[ks]) ** 2); res["naive"][tag][1] += np.sum(db[ks] ** 2)
                res["withT"][tag][0] += np.sum((db[ks] - full[ks]) ** 2); res["withT"][tag][1] += np.sum(db[ks] ** 2)
            sec = H2t[i] * ci ** 2 + H2t[j] * cj ** 2 + t * ci * cj
            cross2 += np.sum((t * ci * cj)[K415] ** 2); tot2 += np.sum(sec[K415] ** 2)
        ka = int(np.argmax(np.abs(t[3:]))) + 4
        r = {"pair": f"Z{i}xZ{j}", "h_mlam": h, "n_measured": nmeas[(i, j, h)],
             "max|T| x1e5": abs(t[ka - 1]) * 1e5, "at_output": f"Z{ka}", "T_at_max x1e5": t[ka - 1] * 1e5,
             "max|H2| of i,j x1e5": max(np.max(np.abs(H2t[i][3:])), np.max(np.abs(H2t[j][3:]))) * 1e5,
             "cross share of 2nd-order output (Z4-Z15) %": 100 * np.sqrt(cross2 / tot2) if tot2 > 0 else np.nan}
        for nm in ("naive", "withT"):
            for tag in ("415", "515"):
                n_, d_ = res[nm][tag]
                r[f"E_{nm}_Z{tag[0]}-Z15 %"] = 100 * np.sqrt(n_ / d_) if d_ > 0 else np.nan
        prow.append(r)
    with open(os.path.join(a.out, "pair_summary.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prow[0])); w.writeheader(); [w.writerow(x) for x in prow]

    say("## 4. 主要结果（h = 12 mλ）\n")
    say("交叉项占二阶输出的比例 = ‖T c_i c_j‖ / ‖H2_i c_i² + H2_j c_j² + T c_i c_j‖（Z4–Z15，实测角合计）。")
    say("E_naive：单模式 H1 + H2 直接相加；E_withT：再加 T c_i c_j。两者都只用实测角，范数 Z4–Z15。")
    say("h = 12 时 E_withT 不为零：剩下的是三阶项（c_i²c_j 等）和两批数据之间的差，可用来判断哪几对值得在 25/50 补跑。\n")
    p12 = sorted([r for r in prow if r["h_mlam"] == 12], key=lambda r: -r["max|T| x1e5"])
    say("| 对 | 最大 |T|（×10⁻⁵） | 输出 | 交叉占比 | E_naive | E_withT |")
    say("|---|---|---|---|---|---|")
    for r in p12[:20]:
        say(f"| {r['pair']} | {r['T_at_max x1e5']:+.2f} | {r['at_output']} | {r['cross share of 2nd-order output (Z4-Z15) %']:.0f}% | "
            f"{r['E_naive_Z4-Z15 %']:.1f}% | {r['E_withT_Z4-Z15 %']:.2f}% |")
    say(f"\n（共 {len(p12)} 对，完整表见 pair_summary.csv）\n")
    allT = sorted([((k, i, j), v) for (k, i, j, h), v in T.items() if h == 12 and k >= 4], key=lambda x: -abs(x[1]))
    say("最大的 15 个交叉系数（×10⁻⁵ mλ⁻¹）：" + "；".join(f"Z{i}×Z{j}→Z{k} {v * 1e5:+.1f}" for (k, i, j), v in allT[:15]))
    h2max = max(np.max(np.abs(H2s[j][3:])) for j in MODES)
    say(f"\n对照：单模式 H2 最大 |H2| = {h2max * 1e5:.1f}×10⁻⁵ mλ⁻¹。\n")

    say("## 5. 与 v13 对照（v13 为 ±50 mλ 两点公式、v8 时期设置；Z4×Z6、Z6×Z12 含一阶污染）\n")
    for ((i, j), k), v in V13.items():
        if (k, i, j, 12) in T:
            say(f"- Z{i}×Z{j}→Z{k}：v17（h = 12，四角）{T[(k, i, j, 12)] * 1e5:+.1f}，v13 {v:+.1f}")
    for h in hs:
        if h != 12:
            say(f"\n## h = {h:g} mλ 与 h = 12 的比较（补跑的对）\n")
            for (i, j) in sorted({(i, j) for (_, i, j, hh) in T if hh == h}):
                t12 = np.array([T.get((k, i, j, 12), np.nan) for k in range(4, 16)])
                th = np.array([T[(k, i, j, h)] for k in range(4, 16)])
                kk = int(np.nanargmax(np.abs(t12))) if np.any(np.isfinite(t12)) else int(np.argmax(np.abs(th)))
                say(f"- Z{i}×Z{j}→Z{kk + 4}：T(12) {t12[kk] * 1e5:+.2f}，T({h:g}) {th[kk] * 1e5:+.2f}，"
                    f"比值 {th[kk] / t12[kk]:.4f}")
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
    print(f"\n已写入 {a.out}/report.md 等文件")


if __name__ == "__main__":
    main()
