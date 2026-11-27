# -*- coding: utf-8 -*-
"""
analyze_diameter_scan.py — 处理 v20（孔径扫描 + ±50 mλ + 厚度补充）的结果，给第 4.4 节用。

流程：
    diameter_thickness_scan.lsf → .mat（212 个）
        ↓ summarize_fdtd_runs.py（和 v16/v17 用的同一个，只要指向 v20 的文件夹）
    diameter_thickness_scan_summary.csv
        ↓ 本脚本
    H1、H2（每个孔径、厚度）、本征像差与焦点斜率、±50 mλ 的展开误差、与模型对比

用法：
    方式一（PyCharm）：改下面 CSV_IN、MODEL_JSON、OUT_DIR 三项，直接点运行。
    方式二（命令行）：python analyze_diameter_scan.py diameter_thickness_scan_summary.csv single_mode_amplitude_scan_summary.csv v8_v9_summary_NA025.csv --model bpm_predictions_diameter_thickness.json -o v20_out

    - diameter_thickness_scan_summary.csv：必需。
    - single_mode_amplitude_scan_summary.csv：可选。提供 d = 195 nm（d/Airy 0.854）的 ±12、±50，补上扫描中的基准点；也用于检查 job 0。
    - v8_v9_summary_NA025.csv：可选。提供 d = 195 nm 的 Δz = ±200（v9 b0），补上基准点的焦点斜率。
    - --model：可选。模型预测（bpm_predictions_diameter_thickness.json：完整模型，侧壁 + 照明因子），给出模型与 FDTD 的对比。
    输出（在 OUT_DIR）：summary.md、H_by_geometry.csv、model_vs_fdtd_H.csv、intrinsic.csv（Z6/Z12/Z11 摘要）、
    intrinsic_all_coeffs.csv（全部零注入算例的 Z1–Z15）、intrinsic_focus_slopes.csv（各项焦点斜率与曲率）、
    expansion_50.csv、v20_overview.png。
    依赖：Python 3 + numpy；有 matplotlib 会另外画一张总览图。

约定（与 analyze_single_mode.py 相同）：
    - 脚本光瞳 exp(−i2πW)，正文 exp(+i2πW)，c_正文 = −c_脚本。输出的 H1 全部是正文约定；H2 不受影响。
    - H1 = −[b(+h) − b(−h)]/(2h)，H2 = [b(+h) + b(−h) − 2b⁰]/(2h²)，b⁰ 必须取同一批次的零注入。
    - 误差范数只用 Z4–Z15。
"""
import argparse, csv, json, math, os, re, sys
from collections import defaultdict
import numpy as np

# ======================= 在 PyCharm 里直接点运行：只改这里 =======================
# 不带命令行参数运行时用下面的路径。Windows 路径前面加 r，例如 r"D:\FDTD\v20\diameter_thickness_scan_summary.csv"。
# 不需要的文件留空字符串 "" 即可。
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 默认路径都相对仓库根目录
_SUM = os.path.join(REPO, "data", "fdtd_summaries")
CSV_IN = [
    os.path.join(_SUM, "diameter_thickness_scan_summary.csv"),        # 必需
    os.path.join(_SUM, "single_mode_amplitude_scan_summary.csv"),     # 可选，补 d = 195 nm
    r"",                                                # v8_v9_summary_NA025.csv（可选，补 d = 195 nm 的 Δz = ±200；未随仓库公开）
]
MODEL_JSON = os.path.join(REPO, "physical_models", "bpm_predictions_diameter_thickness.json")   # 完整模型（侧壁 + 照明因子）；不想对比模型就填 ""
OUT_DIR = os.path.join(REPO, "results", "diameter_scan")   # 输出文件夹
# ===============================================================================

LAM, NA = 46.8, 0.25
AIRY = 1.22 * LAM / NA                       # 228.4 nm
GEO = NA**2 / (4 * math.sqrt(3) * LAM) * 1e3  # 离焦 → Z4：0.193 mλ/nm（正文 c4 = −GEO·Δz）
PAPER_SIGN = -1
MODES = [4, 6, 7, 8, 12, 14]
TMODES = [4, 6, 7, 8, 12]
OUT = list(range(4, 16))                    # 范数用的输出 Z4–Z15
PRIORITY = ['v20', 'v16', 'v17', 'v9', 'v8']  # 同一个点有多批数据时取哪一批

# ---------- Zernike 的 C2v 对称类（x→−x, y→−y 的宇称） ----------
NOLL_M = {1: 0, 2: 1, 3: 1, 4: 0, 5: 2, 6: 2, 7: 1, 8: 1, 9: 3, 10: 3, 11: 0, 12: 2, 13: 2, 14: 4, 15: 4}
def parity(j):
    m = NOLL_M[j]
    if m == 0: return (1, 1)
    if j % 2 == 0: return ((-1)**m, 1)            # cos mφ
    return (-(-1)**m, -1)                          # sin mφ
SYM = [k for k in range(1, 16) if parity(k) == (1, 1)]
def allowed_H1(j): return [k for k in OUT if parity(k) == parity(j)]
ALLOWED_H2 = [k for k in OUT if parity(k) == (1, 1)]

# ---------- v20 应有的 212 个 job（与 gen.py 相同的顺序） ----------
RATIOS = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
DS = [round(q * AIRY, 1) for q in RATIOS]
def expected_jobs():
    J = [(195.0, 150, 0, {})]
    J += [(d, 150, 0, {}) for d in DS]
    J += [(d, 150, dz, {}) for d in DS for dz in (-200, 200)]
    J += [(d, 150, 0, {j: s}) for d in DS for j in MODES for s in (12, -12)]
    for t in (100, 200):
        J += [(195.0, t, 0, {})] + [(195.0, t, 0, {j: s}) for j in TMODES for s in (12, -12)]
    J += [(d, 150, 0, {j: s}) for d in DS for j in MODES for s in (50, -50)]
    return J

# ---------- 读 CSV ----------
def fnum(r, k, default=None):
    v = r.get(k, '')
    try: return float(v) if v not in ('', None) else default
    except ValueError: return default

def batch_of(fname, block):
    f = os.path.basename(fname)
    if '_v20_' in f or block == 20: return 'v20'
    if '_v16_' in f: return 'v16'
    if '_v17_' in f: return 'v17'
    if '_v9_' in f: return 'v9'
    if '_v8_' in f: return 'v8'
    return None

def injection(r):
    """返回 {j: c_脚本(mλ)}，零注入返回 {}。兼容 v8、v9–v16、v17/v20 三种格式。"""
    cin = {j: fnum(r, f'cin{j}') for j in range(4, 16)}
    if any(v is not None for v in cin.values()):
        return {j: v for j, v in cin.items() if v}
    nj, cs = fnum(r, 'noll_inj'), fnum(r, 'c_signed')
    if nj is not None and cs is not None:
        return {int(nj): cs * 1e3} if nj > 0 and cs != 0 else ({} if nj in (0, -1) or cs == 0 else None)
    nj, cs = fnum(r, 'noll_j'), fnum(r, 'signed_input_mlambda')
    if nj is not None and cs is not None:
        return {int(nj): cs} if cs != 0 else {}
    return None

def load(paths):
    rows, skipped = [], defaultdict(int)
    for p in paths:
        with open(p, encoding='utf-8-sig', newline='') as fh:
            for r in csv.DictReader(fh):
                f = r.get('file', '')
                block = fnum(r, 'block_id')
                b = batch_of(f, block)
                if b is None: skipped['认不出批次'] += 1; continue
                if re.search(r'_fs960|_npw3|_mon800|PEC|_sc1', f): skipped['检查算例'] += 1; continue
                mon = fnum(r, 'monitor_half_fixed', 6e-7)
                if abs(mon - 6e-7) > 1e-9: skipped['监视器≠600'] += 1; continue
                if (fnum(r, 'pol_ang', 0) or 0) != 0: skipped['偏振≠0'] += 1; continue
                if (fnum(r, 'use_pec', 0) or 0) or (fnum(r, 'use_scalar', 0) or 0): skipped['PEC/标量'] += 1; continue
                n, k = fnum(r, 'n_mat'), fnum(r, 'k_mat')
                if n is not None and (abs(n - 0.71) > 1e-6 or abs(k - 0.28) > 1e-6): skipped['非 Cr'] += 1; continue
                fs = fnum(r, 'fine_span')
                if fs is not None and abs(fs - 6.4e-7) > 1e-9: skipped['精细区≠640'] += 1; continue
                inj = injection(r)
                if inj is None or len(inj) > 1: skipped['多模式/无注入信息'] += 1; continue
                rows.append(dict(
                    file=os.path.basename(f), batch=b, job=fnum(r, 'job_id'),
                    d=round(fnum(r, 'd_target') * 1e9, 1), t=int(round(fnum(r, 'thickness') * 1e9)),
                    dz=int(round(fnum(r, 'delta_z', 0) * 1e9)), inj=inj,
                    T=fnum(r, 'T_raw'), resid=fnum(r, 'fit_resid_mlam'), npw=fnum(r, 'npw_used'),
                    Z=np.array([fnum(r, f'Z{q}', np.nan) for q in range(1, 16)])))
    return rows, skipped

def match_d(d, keys, tol=0.25):
    for k in keys:
        if abs(float(k) - d) <= tol: return k
    return None

# ---------- 主程序 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='*')
    ap.add_argument('--model', default=None)
    ap.add_argument('-o', '--out', default=None)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    if not a.csv:                                   # PyCharm 直接运行：用文件开头的配置
        a.csv = [p for p in CSV_IN if p]
        if a.model is None and MODEL_JSON:
            a.model = MODEL_JSON if os.path.isabs(MODEL_JSON) else os.path.join(here, MODEL_JSON)
        if a.out is None and OUT_DIR:
            a.out = OUT_DIR
    for p in a.csv + ([a.model] if a.model else []):
        if not os.path.isfile(p):
            sys.exit(f'找不到文件：{p}\n请检查脚本开头 CSV_IN / MODEL_JSON 的路径。')
    if a.out is None:
        a.out = os.path.join(os.path.dirname(os.path.abspath(a.csv[0])), 'v20_out')
    os.makedirs(a.out, exist_ok=True)
    log_lines = []
    def P(*s):
        line = ' '.join(str(x) for x in s); print(line); log_lines.append(line)

    rows, skipped = load(a.csv)
    model = json.load(open(a.model, encoding='utf-8')) if a.model else None

    # 索引：(batch, d, t, dz, j, c) → row；零注入 j = 0, c = 0
    idx = {}
    for r in rows:
        (j, c), = r['inj'].items() if r['inj'] else [(0, 0.0)]
        key = (r['batch'], r['d'], r['t'], r['dz'], j, round(c, 3))
        idx.setdefault(key, r)
    batches = sorted({r['batch'] for r in rows}, key=lambda b: PRIORITY.index(b))
    def get(d, t, dz, j=0, c=0.0, only=None):
        for b in (only or batches):
            r = idx.get((b, d, t, dz, j, round(c, 3)))
            if r is not None: return r
        return None

    P('# v20 结果分析\n')
    P('## 0. 数据\n')
    P('读入：' + '，'.join(f'{b} {sum(1 for r in rows if r["batch"] == b)} 行' for b in batches)
      + ('；跳过：' + '，'.join(f'{k} {v}' for k, v in skipped.items()) if skipped else ''))

    # ---------- 1. 完整性与检查 ----------
    P('\n## 1. 完整性与检查\n')
    v20 = [r for r in rows if r['batch'] == 'v20']
    exp = expected_jobs()
    have = {(r['d'], r['t'], r['dz'], tuple(sorted((j, round(c)) for j, c in r['inj'].items()))) for r in v20}
    missing = [i for i, (d, t, dz, cs) in enumerate(exp)
               if (d, t, dz, tuple(sorted((j, c) for j, c in cs.items()))) not in have]
    P(f'- v20：{len(v20)} / {len(exp)} 个算例。' + ('全部齐全。' if not missing else f'**缺 {len(missing)} 个：job {missing}**'))
    npw = sorted({r['npw'] for r in v20 if r['npw'] is not None})
    P(f'- 平面波数 npw_used：{npw}' + ('（一致）' if len(npw) <= 1 else '（**不一致，.fsp 被改过？**）'))
    r0, r16 = get(195.0, 150, 0, only=['v20']), get(195.0, 150, 0, only=['v16'])
    if r0 is not None and r16 is not None:
        dmax = np.nanmax(np.abs(r0['Z'][3:] - r16['Z'][3:]))
        P(f'- job 0 与 v16 零注入：Z4–Z15 最大差 {dmax:.2e} mλ，T_raw {r0["T"]:.6f} vs {r16["T"]:.6f}'
          + ('（一致）' if dmax < 1e-3 else '（**不一致：设置可能变了，先查这一项**）'))
    elif r0 is not None:
        P(f'- job 0：Z6 = {r0["Z"][5]:.5f}，Z12 = {r0["Z"][11]:.5f} mλ，T_raw = {r0["T"]:.6f}'
          '（v16 参考值：0.04141、0.10313、0.812715；未提供 v16 CSV，只能人工比对）')
    # 对称禁戒项
    worst_odd = worst_even = worst_int = 0.0
    for r in v20:
        if not r['inj']:
            worst_int = max(worst_int, np.nanmax(np.abs(r['Z'][[k - 1 for k in range(2, 16) if k not in SYM]])))
    for (b, d, t, dz, j, c), rp in idx.items():
        if b != 'v20' or j == 0 or c <= 0: continue
        rm, rz = get(d, t, dz, j, -c, only=['v20']), get(d, t, dz, only=['v20'])
        if rm is None: continue
        odd = (rp['Z'] - rm['Z']) / 2
        worst_odd = max(worst_odd, max(abs(odd[k - 1]) for k in range(2, 16) if parity(k) != parity(j)))
        if rz is not None:
            even = (rp['Z'] + rm['Z'] - 2 * rz['Z']) / 2
            worst_even = max(worst_even, max(abs(even[k - 1]) for k in range(2, 16) if k not in SYM))
    P(f'- C2v 禁戒项最大残差（v20）：零注入 {worst_int:.1e}，奇部 {worst_odd:.1e}，偶部 {worst_even:.1e} mλ'
      '（v16 水平：奇部 1.7e-4、偶部 5.5e-5）')
    for amp in (0, 12, 50):
        sel = [r for r in v20 if (not r['inj'] and amp == 0) or (r['inj'] and abs(abs(list(r['inj'].values())[0]) - amp) < 0.5)]
        if sel:
            P(f'- 拟合残差（Z15 以外）最大值 @{amp} mλ：{max(r["resid"] for r in sel):.3f} mλ（{len(sel)} 个算例）')

    # ---------- 2. 每个孔径 / 厚度的 H1、H2 ----------
    P('\n## 2. 传递系数（正文约定；H1 无量纲，H2 单位 10⁻⁵ /mλ）\n')
    geoms = sorted({(r['d'], r['t']) for r in rows if r['dz'] == 0})
    Hrec = {}          # (d, t, j, h) → dict(H1=vec15, H2=vec15 or None, slope=vec15 script, batch)
    long_rows = []
    for (d, t) in geoms:
        for j in range(4, 16):
            for h in (12, 25, 50, 100):
                for b in batches:
                    rp, rm = get(d, t, 0, j, h, only=[b]), get(d, t, 0, j, -h, only=[b])
                    if rp is None or rm is None: continue
                    rz = get(d, t, 0, only=[b])
                    odd = (rp['Z'] - rm['Z']) / 2
                    H1 = PAPER_SIGN * odd / h
                    H2 = (rp['Z'] + rm['Z'] - 2 * rz['Z']) / (2 * h * h) if rz is not None else None
                    Hrec[(d, t, j, h)] = dict(H1=H1, H2=H2, slope=odd / h, batch=b, rp=rp, rm=rm, rz=rz)
                    for k in range(1, 16):
                        long_rows.append([d, round(d / AIRY, 3), t, j, h, k, b, H1[k - 1],
                                          '' if H2 is None else H2[k - 1]])
                    break
    with open(os.path.join(a.out, 'H_by_geometry.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh); w.writerow(['d_nm', 'd_over_airy', 't_nm', 'input_j', 'h_mlam', 'output_k', 'batch', 'H1_text', 'H2_per_mlam'])
        w.writerows(long_rows)

    KEY1 = [(4, 4), (4, 6), (6, 6), (6, 4), (7, 7), (8, 8), (12, 6), (12, 12), (14, 14)]
    KEY2 = [(7, 6), (8, 6), (7, 4), (14, 4), (6, 4), (12, 4)]

    def model_H(d, t):
        """模型的 H1/H2（正文约定 H1）。d 扫描来自 dscan；厚度来自 ±12 原始输出。"""
        if model is None: return None
        if t == 150:
            k = match_d(d, model['aperture'])
            if k is None: return None
            m = model['aperture'][k]
            return {j: (np.array(m['H1'][str(j)]), np.array(m['H2'][str(j)])) for j in range(4, 16) if str(j) in m['H1']}
        th = model['thickness'].get(str(t))
        if th is None or abs(d - 195.0) > 0.25: return None
        b0 = np.array(th['b0_wall']); out = {}
        for js, pm in th['pm12'].items():
            p, m_ = np.array(pm['+12']), np.array(pm['-12'])
            out[int(js)] = (-(p - m_) / 24, (p + m_ - 2 * b0) / 288)
        return out

    def fmt(x, s=1.0, nd=4):
        return '—' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x * s:.{nd}f}'
    def pct(x):
        return '—' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x * 100:.1f}%'

    P('**H1 主要元素**（每格 FDTD / 模型；h = 12 mλ）\n')
    P('| d (nm) | d/Airy | t | ' + ' | '.join(f'Z{j}→Z{k}' for j, k in KEY1) + ' |')
    P('|' + '---|' * (3 + len(KEY1)))
    for (d, t) in geoms:
        mh = model_H(d, t)
        cells = []
        for j, k in KEY1:
            f = Hrec.get((d, t, j, 12)); mv = mh.get(j) if mh else None
            cells.append(fmt(f['H1'][k - 1] if f else None) + ' / ' + fmt(mv[0][k - 1] if mv is not None else None))
        if any(not c.startswith('— / —') for c in cells):
            P(f'| {d:.1f} | {d / AIRY:.3f} | {t} | ' + ' | '.join(cells) + ' |')
    P('\n**H2 主要元素**（×10⁻⁵ /mλ；FDTD / 模型）\n')
    P('| d (nm) | d/Airy | t | ' + ' | '.join(f'Z{j}²→Z{k}' for j, k in KEY2) + ' |')
    P('|' + '---|' * (3 + len(KEY2)))
    for (d, t) in geoms:
        mh = model_H(d, t)
        cells = []
        for j, k in KEY2:
            f = Hrec.get((d, t, j, 12)); mv = mh.get(j) if mh else None
            fv = f['H2'][k - 1] if f and f['H2'] is not None else None
            cells.append(fmt(fv, 1e5, 1) + ' / ' + fmt(mv[1][k - 1] if mv is not None else None, 1e5, 1))
        if any(not c.startswith('— / —') for c in cells):
            P(f'| {d:.1f} | {d / AIRY:.3f} | {t} | ' + ' | '.join(cells) + ' |')

    # 模型整体误差：对称性允许的元素，相对 Frobenius 范数 + 单元素中位误差
    cmp_rows = []
    if model is not None:
        P('\n**模型整体误差**（对称性允许的元素，输出 Z4–Z15；‖M − F‖/‖F‖；单元素误差只统计 |F| 大于该矩阵最大元 5% 的元素）\n')
        P('| d (nm) | d/Airy | t | 模式 | H1 范数误差 | H1 单元素中位 | H2 范数误差 | H2 单元素中位 |')
        P('|---|---|---|---|---|---|---|---|')
        for (d, t) in geoms:
            mh = model_H(d, t)
            if not mh: continue
            F1, M1, F2, M2 = [], [], [], []
            used = []
            for j in (MODES if t == 150 else TMODES):
                f = Hrec.get((d, t, j, 12))
                if f is None or j not in mh: continue
                used.append(j)
                for k in allowed_H1(j): F1.append(f['H1'][k - 1]); M1.append(mh[j][0][k - 1])
                if f['H2'] is not None:
                    for k in ALLOWED_H2: F2.append(f['H2'][k - 1]); M2.append(mh[j][1][k - 1])
            if not used: continue
            def stats(F, M):
                F, M = np.array(F), np.array(M)
                if F.size == 0 or not np.any(F): return None, None
                fro = np.linalg.norm(M - F) / np.linalg.norm(F)
                big = np.abs(F) > 0.05 * np.abs(F).max()
                return fro, float(np.median(np.abs(M[big] - F[big]) / np.abs(F[big])))
            e1, m1 = stats(F1, M1); e2, m2 = stats(F2, M2)
            P(f'| {d:.1f} | {d / AIRY:.3f} | {t} | {",".join(f"Z{j}" for j in used)} | {pct(e1)} | {pct(m1)} | {pct(e2)} | {pct(m2)} |')
            cmp_rows.append([d, round(d / AIRY, 3), t, e1, m1, e2, m2])
        with open(os.path.join(a.out, 'model_vs_fdtd_H.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
            w = csv.writer(fh); w.writerow(['d_nm', 'd_over_airy', 't_nm', 'H1_rel_fro', 'H1_median_elem', 'H2_rel_fro', 'H2_median_elem'])
            w.writerows(cmp_rows)

    # ---------- 3. 本征像差与焦点斜率 ----------
    P('\n## 3. 本征像差与焦点斜率（mλ；斜率 mλ/μm）\n')
    P(f'斜率 = [Z6(+200) − Z6(−200)]/0.4 μm；"由 H1 推" = −{GEO:.4f}·H1(Z4→Z6)·1000（离焦等价于注入 Z4，几何换算）。')
    P('模型列为完整模型（侧壁 + 照明因子）。\n')
    P('| d (nm) | d/Airy | t | Z6 (Δz=0) | 模型 | Z12 (Δz=0) | 模型 | Z11 (Δz=0) | Z6 斜率 | 由 H1 推 | 模型斜率 | Z6 曲率 [Z6(+)+Z6(−)−2Z6(0)]/2 | 来源 |')
    P('|' + '---|' * 13)
    intr_rows = []
    for (d, t) in sorted({(r['d'], r['t']) for r in rows}):
        z0, zm, zp = get(d, t, 0), get(d, t, -200), get(d, t, 200)
        if z0 is None and zm is None: continue
        slope = (zp['Z'][5] - zm['Z'][5]) / 0.4 if zp is not None and zm is not None else None
        curv = (zp['Z'][5] + zm['Z'][5] - 2 * z0['Z'][5]) / 2 if zp is not None and zm is not None and z0 is not None else None
        f = Hrec.get((d, t, 4, 12)); pred = -GEO * f['H1'][5] * 1e3 if f else None
        mz6 = mz12 = msl = None
        if model is not None:
            if t == 150:
                k = match_d(d, model['aperture'])
                if k:
                    mi = model['aperture'][k]['intrinsic_full']
                    mz6, mz12 = mi['0'][5], mi['0'][11]; msl = (mi['200'][5] - mi['-200'][5]) / 0.4
            elif str(t) in model['thickness'] and abs(d - 195) < 0.25:
                mi = model['thickness'][str(t)]['intrinsic_full_dz0']; mz6, mz12 = mi[5], mi[11]
        src = '/'.join(sorted({x['batch'] for x in (z0, zm, zp) if x is not None}, key=PRIORITY.index))
        P(f'| {d:.1f} | {d / AIRY:.3f} | {t} | {fmt(z0["Z"][5] if z0 else None, 1, 3)} | {fmt(mz6, 1, 3)} | '
          f'{fmt(z0["Z"][11] if z0 else None, 1, 3)} | {fmt(mz12, 1, 3)} | {fmt(z0["Z"][10] if z0 else None, 1, 3)} | '
          f'{fmt(slope, 1, 2)} | {fmt(pred, 1, 2)} | {fmt(msl, 1, 2)} | {fmt(curv, 1, 3)} | {src} |')
        intr_rows.append([d, round(d / AIRY, 3), t] + [None if x is None else x for x in (
            z0['Z'][5] if z0 else None, z0['Z'][11] if z0 else None, z0['Z'][10] if z0 else None,
            zm['Z'][5] if zm else None, zp['Z'][5] if zp else None, slope, pred, curv, mz6, mz12, msl)] + [src])
    with open(os.path.join(a.out, 'intrinsic.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['d_nm', 'd_over_airy', 't_nm', 'Z6_dz0', 'Z12_dz0', 'Z11_dz0', 'Z6_dzm200', 'Z6_dzp200',
                    'Z6_slope_per_um', 'slope_from_H1', 'Z6_curv', 'model_Z6_dz0', 'model_Z12_dz0', 'model_slope', 'batch'])
        w.writerows(intr_rows)

    # ---------- 3b. 本征像差：全部 Zernike 系数 ----------
    # 每个几何（孔径、厚度）× 每个 Δz 的零注入算例，输出 Z1–Z15 全部系数；有 Δz = ±200 时，另算每个系数的焦点斜率和曲率。
    # 注意：Z1（平移）、Z2/Z3（倾斜）、Z4 的绝对值依赖远场参考球面，模型与 FDTD 不可直接比较；x 偏振 + 圆孔时，
    # 对称性只允许 Z1、Z4、Z6、Z11、Z12、Z14 不为零，其余项是数值噪声（可作为检查）。
    def model_intr(d, t, dz):
        if model is None: return None
        if t == 150:
            k = match_d(d, model['aperture'])
            if k is None: return None
            v = model['aperture'][k].get('intrinsic_full', {}).get(str(dz))
            return None if v is None else np.array(v)
        if dz == 0 and str(t) in model.get('thickness', {}) and abs(d - 195) < 0.25:
            v = model['thickness'][str(t)].get('intrinsic_full_dz0')
            return None if v is None else np.array(v)
        return None
    all_geoms = sorted({(r['d'], r['t']) for r in rows})
    ZN = [f'Z{q}' for q in range(1, 16)]
    allrows, sloperows = [], []
    for (d, t) in all_geoms:
        recs = {dz: get(d, t, dz) for dz in (-200, 0, 200)}
        for dz, r in recs.items():
            if r is None: continue
            mz = model_intr(d, t, dz)
            allrows.append([d, round(d / AIRY, 3), t, dz, r['batch'], r['T'], r['resid']] + list(r['Z'])
                           + (list(mz) if mz is not None else [''] * 15))
        if recs[-200] is not None and recs[200] is not None:
            zm, zp = recs[-200]['Z'], recs[200]['Z']
            sl = (zp - zm) / 0.4
            cv = (zp + zm - 2 * recs[0]['Z']) / 2 if recs[0] is not None else np.full(15, np.nan)
            m_m, m_0, m_p = model_intr(d, t, -200), model_intr(d, t, 0), model_intr(d, t, 200)
            msl = (m_p - m_m) / 0.4 if m_m is not None and m_p is not None else None
            mcv = (m_p + m_m - 2 * m_0) / 2 if msl is not None and m_0 is not None else None
            sloperows.append([d, round(d / AIRY, 3), t] + list(sl) + list(cv)
                             + (list(msl) if msl is not None else [''] * 15) + (list(mcv) if mcv is not None else [''] * 15))
    with open(os.path.join(a.out, 'intrinsic_all_coeffs.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['d_nm', 'd_over_airy', 't_nm', 'delta_z_nm', 'batch', 'T_raw', 'fit_resid_mlam']
                   + [f'FDTD_{z}' for z in ZN] + [f'model_{z}' for z in ZN])
        w.writerows(allrows)
    with open(os.path.join(a.out, 'intrinsic_focus_slopes.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['d_nm', 'd_over_airy', 't_nm'] + [f'FDTD_slope_{z}' for z in ZN] + [f'FDTD_curv_{z}' for z in ZN]
                   + [f'model_slope_{z}' for z in ZN] + [f'model_curv_{z}' for z in ZN])
        w.writerows(sloperows)

    SHOW = list(range(4, 16))
    P('\n### 本征像差全部系数（Δz = 0，mλ；每格 FDTD / 模型）\n')
    P('对称性允许不为零的项：Z4、Z6、Z11、Z12、Z14；其余项应接近 0（数值噪声）。Z4 的绝对值依赖参考球面，模型与 FDTD 不可直接比。\n')
    P('| d/Airy | t | ' + ' | '.join(f'Z{q}' for q in SHOW) + ' |')
    P('|' + '---|' * (2 + len(SHOW)))
    for row in allrows:
        if row[3] != 0: continue
        f = row[7:22]; m = row[22:37]
        P(f'| {row[1]:.3f} | {row[2]} | ' + ' | '.join(
            f'{f[q - 1]:.3f}' + ('' if m[q - 1] == '' else f' / {m[q - 1]:.3f}') for q in SHOW) + ' |')
    if sloperows:
        P('\n### 本征像差各项的焦点斜率（mλ/μm，[Z(+200) − Z(−200)]/0.4 μm；FDTD / 模型）\n')
        P('| d/Airy | t | ' + ' | '.join(f'Z{q}' for q in SHOW) + ' |')
        P('|' + '---|' * (2 + len(SHOW)))
        for row in sloperows:
            f = row[3:18]; m = row[33:48]
            P(f'| {row[1]:.3f} | {row[2]} | ' + ' | '.join(
                f'{f[q - 1]:.3f}' + ('' if m[q - 1] == '' else f' / {m[q - 1]:.3f}') for q in SHOW) + ' |')
    P('\n（全部 Z1–Z15、三个 Δz、T_raw、拟合残差见 intrinsic_all_coeffs.csv；斜率与曲率见 intrinsic_focus_slopes.csv。）')

    # ---------- 4. ±50 mλ：二阶展开能用到哪里 ----------
    P('\n## 4. 有限幅度（±50 mλ）\n')
    P('E1、E2：用同一几何 ±12 提取的 H1、H2 预测 ±50 的输出变化，相对误差 ‖Δb − 预测‖/‖Δb‖（Z4–Z15，+50、−50 拼在一起）。')
    P('E1 只用一阶，E2 用一阶 + 二阶。"模型 E2"是模型自己的 ±12 系数预测自己的 ±50；"模型 vs FDTD"是两边 ±50 的 Δb 直接比较。\n')
    P('| d (nm) | d/Airy | 模式 | |Δb| rms | E1 | E2 | 模型 E2 | 模型 vs FDTD | T(±50)/T(0) | 拟合残差 |')
    P('|---|---|---|---|---|---|---|---|---|---|')
    exp_rows = []
    oi = [k - 1 for k in OUT]
    for (d, t) in geoms:
        if t != 150: continue
        for j in MODES:
            f12, f50 = Hrec.get((d, t, j, 12)), Hrec.get((d, t, j, 50))
            if f12 is None or f50 is None or f50['rz'] is None or f12['H2'] is None: continue
            if f50['batch'] != f12['batch']: pass  # v16 的 d195：两档都来自 v16，正常
            b0 = f50['rz']['Z']
            dB = np.concatenate([(f50['rp']['Z'] - b0)[oi], (f50['rm']['Z'] - b0)[oi]])
            s, H2 = f12['slope'], f12['H2']
            p1 = np.concatenate([(s * 50)[oi], (s * -50)[oi]])
            p2 = p1 + np.concatenate([(H2 * 2500)[oi], (H2 * 2500)[oi]])
            nb = np.linalg.norm(dB)
            E1, E2 = np.linalg.norm(dB - p1) / nb, np.linalg.norm(dB - p2) / nb
            Tr = (f50['rp']['T'] / f50['rz']['T'] + f50['rm']['T'] / f50['rz']['T']) / 2 if f50['rz']['T'] else None
            res = max(f50['rp']['resid'] or 0, f50['rm']['resid'] or 0)
            mE2 = mvf = None
            if model is not None:
                k = match_d(d, model['aperture'])
                if k and str(j) in model['aperture'][k]['pm50']:
                    ma = model['aperture'][k]; mb0 = np.array(ma['b0_wall'])
                    mp, mm = np.array(ma['pm50'][str(j)]['+50']), np.array(ma['pm50'][str(j)]['-50'])
                    mdB = np.concatenate([(mp - mb0)[oi], (mm - mb0)[oi]])
                    mH1, mH2 = np.array(ma['H1'][str(j)]), np.array(ma['H2'][str(j)])
                    ms = PAPER_SIGN * mH1           # 回到脚本约定的斜率
                    mp2 = np.concatenate([(ms * 50 + mH2 * 2500)[oi], (ms * -50 + mH2 * 2500)[oi]])
                    mE2 = np.linalg.norm(mdB - mp2) / np.linalg.norm(mdB)
                    mvf = np.linalg.norm(mdB - dB) / nb
            P(f'| {d:.1f} | {d / AIRY:.3f} | Z{j} | {nb / math.sqrt(dB.size):.3f} | {pct(E1)} | {pct(E2)} | '
              f'{pct(mE2)} | {pct(mvf)} | {fmt(Tr, 1, 3)} | {res:.3f} |')
            exp_rows.append([d, round(d / AIRY, 3), j, nb / math.sqrt(dB.size), E1, E2, mE2, mvf, Tr, res, f50['batch']])
    with open(os.path.join(a.out, 'expansion_50.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['d_nm', 'd_over_airy', 'input_j', 'dB_rms_mlam', 'E1', 'E2', 'model_E2', 'model_vs_fdtd', 'T_ratio', 'fit_resid', 'batch'])
        w.writerows(exp_rows)

    with open(os.path.join(a.out, 'summary.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines) + '\n')

    # ---------- 5. 总览图 ----------
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError:
        print('\n（没有 matplotlib，跳过画图）'); return
    ap_geoms = [(d, t) for (d, t) in geoms if t == 150]
    x = np.array([d / AIRY for d, _ in ap_geoms])
    def series(fn):
        return np.array([fn(d) if fn(d) is not None else np.nan for d, _ in ap_geoms], dtype=float)
    def fH(j, k, which='H1', s=1.0):
        def g(d):
            f = Hrec.get((d, 150, j, 12))
            if f is None or f[which] is None: return None
            return f[which][k - 1] * s
        return g
    def mH(j, k, which=0, s=1.0):
        def g(d):
            mh = model_H(d, 150)
            return mh[j][which][k - 1] * s if mh and j in mh else None
        return g
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
    def panel(ax, items, title, ylabel):
        for lab, fd, fm, c in items:
            ax.plot(x, series(fd), 'o-', color=c, label=f'{lab} FDTD')
            if model is not None: ax.plot(x, series(fm), 's--', color=c, mfc='none', label=f'{lab} model')
        ax.axvline(195 / AIRY, color='0.7', lw=0.8, ls=':')
        ax.axhline(0, color='0.85', lw=0.8)
        ax.set_title(title, fontsize=10); ax.set_xlabel('d / Airy'); ax.set_ylabel(ylabel); ax.legend(fontsize=7)
    panel(axs[0, 0], [('Z6→Z6', fH(6, 6), mH(6, 6), 'C0'), ('Z4→Z4', fH(4, 4), mH(4, 4), 'C1')], 'H1 diagonal (first-order)', 'H1')
    panel(axs[0, 1], [('Z4→Z6', fH(4, 6), mH(4, 6), 'C2'), ('Z12→Z6', fH(12, 6), mH(12, 6), 'C3')], 'H1 off-diagonal', 'H1')
    panel(axs[0, 2], [('Z7→Z7', fH(7, 7), mH(7, 7), 'C4'), ('Z8→Z8', fH(8, 8), mH(8, 8), 'C5')], 'H1 coma diagonals (Z7/Z8 split)', 'H1')
    panel(axs[1, 0], [('Z7²→Z6', fH(7, 6, 'H2', 1e5), mH(7, 6, 1, 1e5), 'C4'), ('Z8²→Z6', fH(8, 6, 'H2', 1e5), mH(8, 6, 1, 1e5), 'C5'),
                      ('Z14²→Z4', fH(14, 4, 'H2', 1e5), mH(14, 4, 1, 1e5), 'C6')], 'H2 (second-order)', 'H2 (1e-5 / mλ)')
    ir = {r[0]: r for r in intr_rows if r[2] == 150}
    ax = axs[1, 1]
    ax.plot(x, [ir.get(d, [None] * 9)[3] if ir.get(d) else np.nan for d, _ in ap_geoms], 'o-', color='C0', label='Z6 (Δz=0) FDTD')
    ax.plot(x, [ir[d][8] if d in ir and ir[d][8] is not None else np.nan for d, _ in ap_geoms], 'o-', color='C3', label='Z6 slope FDTD (mλ/μm)')
    if model is not None:
        ax.plot(x, [ir[d][11] if d in ir and ir[d][11] is not None else np.nan for d, _ in ap_geoms], 's--', mfc='none', color='C0', label='Z6 model')
        ax.plot(x, [ir[d][13] if d in ir and ir[d][13] is not None else np.nan for d, _ in ap_geoms], 's--', mfc='none', color='C3', label='slope model')
    ax.plot(x, [ir[d][9] if d in ir and ir[d][9] is not None else np.nan for d, _ in ap_geoms], '^:', color='C3', label='slope from H1(Z4→Z6)')
    ax.axvline(195 / AIRY, color='0.7', lw=0.8, ls=':'); ax.axhline(0, color='0.85', lw=0.8)
    ax.set_title('Intrinsic Z6 and focus slope', fontsize=10); ax.set_xlabel('d / Airy'); ax.legend(fontsize=7)
    ax = axs[1, 2]
    for n, j in enumerate(MODES):
        rr = {r[0]: r for r in exp_rows if r[2] == j}
        ax.plot(x, [rr[d][5] * 100 if d in rr else np.nan for d, _ in ap_geoms], 'o-', color=f'C{n}', label=f'Z{j}')
    ax.axhline(5, color='0.6', lw=0.8, ls='--'); ax.axhline(10, color='0.6', lw=0.8, ls=':')
    ax.axvline(195 / AIRY, color='0.7', lw=0.8, ls=':')
    ax.set_yscale('log'); ax.set_ylim(bottom=0.1); ax.set_title('E2 at ±50 mλ (FDTD, 2nd-order expansion from ±12)', fontsize=10)
    ax.set_xlabel('d / Airy'); ax.set_ylabel('E2 (%)'); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'v20_overview.png'), dpi=150)
    print(f'\n图：{os.path.join(a.out, "v20_overview.png")}')

if __name__ == '__main__':
    main()