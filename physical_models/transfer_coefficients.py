import os, sys
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); os.makedirs(RES, exist_ok=True)
import json, numpy as np
def load(path, nlib=None):
    D = json.load(open(path)); A = np.array(D["A"]); c = D["c"]; MODES = D["MODES"]
    cases = [{int(k): v for k, v in cs.items()} for cs in D["cases"]]
    n = nlib or len(cases)
    idx = {tuple(sorted(cs.items())): k for k, cs in enumerate(cases[:n])}
    g = lambda cs: A[idx[tuple(sorted(cs.items()))]]
    a0 = A[0]; im = {j: k for k, j in enumerate(MODES)}
    H1 = np.zeros((15, 12)); H2 = np.zeros((15, 12)); T = {}
    for j in MODES:
        p, m = g({j: c}), g({j: -c}); H1[:, im[j]] = -(p - m) / (2 * c)  # 正文约定
        H2[:, im[j]] = (p + m - 2 * a0) / (2 * c * c)
    for i, j in D["pairs"]:
        try:
            T[(i, j)] = (g({i: c, j: c}) + g({i: -c, j: -c}) - g({i: c, j: -c}) - g({i: -c, j: c})) / (4 * c * c)
        except KeyError:
            pass
    return dict(a0=a0, H1=H1, H2=H2, T=T, im=im)
