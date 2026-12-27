import os
#!/usr/bin/env python3
"""Multi-scale Kantorovich LP Column Generation v3 for OPB P35 (N=60 or N=10)!
Key upgrades over v2 (after discovering v2's rm_mid cusp/tail bias & refine_2x loss):
  1. Uses exact fine-bin average radius rm_avg[b] = mean(rm_full[b*C:(b+1)*C]) instead
     of biased 0.5*(R[b]+R[b+1]) (fixes +50% error at b=0 and -21% error at b=B-1!).
  2. Uses C++/OpenMP refine_2x_flip: minimizes V_ee(2b+s) + V_ee(2b+1-s) over s_i in {0,1}
     preserving exact 50/50 marginals (eliminates v2's blind-checkerboard -178e-6 drop!).
  3. Always injects projected reference witness columns (e.g. v20d) at every scale B,
     guaranteeing LP_obj >= max(ref, refine_2x_flip(B/2)) from rd 0!
  4. Eliminates the redundant 2nd HiGHS solve after pruning (keeps res.x / raw_phi / act
     remapped directly), prunes to 1.8*B above 2.4*B, supports highs-ipm at B >= ipm_min_B
     with automatic highs-ds fallback, and increases solve_lp time_limit to 240s.
  5. compile_to_json searches D_mult in (2048, 1024, 512, 256, 128, ..., 1) for highest
     rounding fidelity satisfying M*N <= 239,000!
"""
import argparse, ctypes, json, math, os, sys, time
from collections import Counter
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kantorovich_driver import _LIB as _KLIB, _DP as _KDP, round_general_lp_exact

_LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libkant60.so"))
_DP = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_IP = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_LIB.price_columns.argtypes = [
    ctypes.c_int, ctypes.c_int, _DP, _DP,
    ctypes.c_int, _IP, _DP,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    _IP, _DP, _DP, _DP,
]
_LIB.price_columns.restype = ctypes.c_int
_LIB.refine_2x_flip.argtypes = [
    ctypes.c_int, ctypes.c_int, _DP, _IP, _DP, _IP, _IP, ctypes.c_int,
]
_LIB.refine_2x_flip.restype = ctypes.c_int
_LIB.flip_signs_gl4.argtypes = [
    ctypes.c_int, ctypes.c_int, _DP, _DP, _DP, _IP, _IP, ctypes.c_int
]
_LIB.flip_signs_gl4.restype = ctypes.c_int


def load_lo(path):
    with open(path) as f:
        N, M, K = map(int, f.readline().split())
        R = np.array(list(map(float, f.readline().split())), dtype=np.float64)
        R /= R[-1]
        bins = np.zeros((M, N), dtype=np.int32)
        dirs = np.zeros((M, N, 3), dtype=np.float64)
        for k in range(M):
            toks = f.readline().split()
            for i in range(N):
                bins[k, i] = int(toks[5*i])
                v = np.array([float(toks[5*i+2]), float(toks[5*i+3]), float(toks[5*i+4])])
                dirs[k, i] = v / (np.linalg.norm(v) or 1.0)
    return N, M, K, R, bins, dirs


def eval_DI(R, N):
    K = len(R) - 1; dt = N / K
    C_I = (4.0 * math.pi) ** (-1.0 / 3.0)
    rc = np.cbrt(R)
    a, b = R[:-1], R[1:]
    d = b - a
    I = float(np.sum(3.0 * C_I * (dt / d) ** (4.0 / 3.0) * (rc[1:] - rc[:-1])))
    D = dt * dt / R[1]
    ta = dt * np.arange(1, K)
    rat = d[1:] / a[1:]
    sig = dt / d[1:]
    D += float(np.sum(sig * ((ta - sig * a[1:]) * np.log1p(rat) + dt)))
    return D, I


def compute_rm_avg(R_full, B):
    K = len(R_full) - 1
    assert K % B == 0, f"K={K} not divisible by B={B}"
    C = K // B
    rm_full = 0.5 * (R_full[:-1] + R_full[1:])
    return np.ascontiguousarray(rm_full.reshape(B, C).mean(axis=1), dtype=np.float64)


def eval_E_nq1(rm, bins, dirs):
    M, N = bins.shape
    E = np.zeros(M, dtype=np.float64)
    iu = np.triu_indices(N, 1)
    for k in range(M):
        X = dirs[k] * rm[bins[k], None]
        diff = X[:, None, :] - X[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        E[k] = np.sum(1.0 / dist[iu])
    return E


def fit_smooth_phi(B, rm, cols_b, cols_E, act_idx):
    nb = max(12, min(80, len(act_idx) // 6))
    m_b = nb + 4
    n_a = len(act_idx)
    A = np.zeros((n_a, m_b), dtype=np.float64)
    y = np.array([cols_E[i] for i in act_idx], dtype=np.float64)
    for row_i, ci in enumerate(act_idx):
        for b in cols_b[ci]:
            r = rm[b]
            A[row_i, 0] += 1.0 / max(r, 1e-4)
            A[row_i, 1] += math.log(max(r, 1e-4))
            A[row_i, 2] += r
            A[row_i, 3] += r * r
            pos = (b + 0.5) / B * (nb - 1)
            j = min(nb - 2, int(pos))
            fr = pos - j
            A[row_i, 4 + j] += 1.0 - fr
            A[row_i, 4 + j + 1] += fr
    Reg = np.zeros((nb - 2 + m_b, m_b), dtype=np.float64)
    for j in range(nb - 2):
        Reg[j, 4 + j] = 1.0; Reg[j, 4 + j + 1] = -2.0; Reg[j, 4 + j + 2] = 1.0
    for j in range(m_b):
        Reg[nb - 2 + j, j] = 1e-3
    AtA = A.T @ A + 1e-2 * (Reg.T @ Reg)
    coef = np.linalg.solve(AtA, A.T @ y)
    G = np.zeros((B, m_b), dtype=np.float64)
    G[:, 0] = 1.0 / np.maximum(rm, 1e-4)
    G[:, 1] = np.log(np.maximum(rm, 1e-4))
    G[:, 2] = rm
    G[:, 3] = rm * rm
    pos = (np.arange(B) + 0.5) / B * (nb - 1)
    j = np.minimum(nb - 2, pos.astype(np.int32))
    fr = pos - j
    for b in range(B):
        G[b, 4 + j[b]] += 1.0 - fr[b]
        G[b, 4 + j[b] + 1] += fr[b]
    return G @ coef


def solve_lp(B, N, cols_b, cols_E, method="highs-ds", time_limit=240.0):
    nc = len(cols_b)
    rows = np.fromiter((b for c in cols_b for b in c), dtype=np.int32, count=nc * N)
    cols = np.repeat(np.arange(nc, dtype=np.int32), N)
    data = np.ones(nc * N, dtype=np.float64)
    A = csc_matrix((data, (rows, cols)), shape=(B, nc))
    rhs = np.full(B, float(N) / B, dtype=np.float64)
    cost = np.array(cols_E, dtype=np.float64)
    opts = {"time_limit": time_limit,
            "primal_feasibility_tolerance": 1e-6,
            "dual_feasibility_tolerance": 1e-6}
    res = linprog(cost, A_eq=A, b_eq=rhs, bounds=(0, None), method=method, options=opts)
    if (not res.success) and method != "highs-ds":
        res = linprog(cost, A_eq=A, b_eq=rhs, bounds=(0, None), method="highs-ds", options=opts)
    return res


def project_ref(ref_bins, ref_dirs, K_full, B):
    C = K_full // B
    out_b = {}
    for k in range(ref_bins.shape[0]):
        ord_i = np.argsort(ref_bins[k])
        cb_t = tuple(int(ref_bins[k, i] // C) for i in ord_i)
        if cb_t not in out_b:
            out_b[cb_t] = np.array([ref_dirs[k, i] for i in ord_i], dtype=np.float64)
    return out_b


def run_stage(N, B, R, rm, cols_b, cols_d, rounds, trials, cd_passes, ang_steps, max_add,
              seed, t0, tag, wall_min=0.0, stage_min=0.0, ipm_min_B=1920, ref_E=None):
    t_stage0 = time.time()
    D, I = eval_DI(R, N)
    col_map = {c: i for i, c in enumerate(cols_b)}
    cols_E = list(eval_E_nq1(rm, np.array(cols_b, dtype=np.int32), np.array(cols_d, dtype=np.float64)))
    method = "highs-ipm" if B >= ipm_min_B else "highs-ds"
    t_lp0 = time.time()
    res = solve_lp(B, N, cols_b, cols_E, method=method, time_limit=240.0)
    dt_lp0 = time.time() - t_lp0
    if not res.success:
        raise RuntimeError(f"[{tag}] Initial LP failed: {res.message}")
    lam0 = (D - res.fun) / I
    act = np.where(res.x > 1e-10)[0]
    raw_phi = res.eqlin.marginals.copy()
    x_cur = res.x.copy()
    phi_s = fit_smooth_phi(B, rm, cols_b, cols_E, act)
    best_E = res.fun
    ref_str = f" vs_ref={(ref_E-res.fun)/I:+.2e}" if ref_E is not None else ""
    print(f"\n=== [{tag}] B={B} ({method}, lp0={dt_lp0:.1f}s) seed_cols={len(cols_b)} nnz={len(act)} E={res.fun:.6f} lam_avg={lam0:.12f}{ref_str} (D/I={D/I:.6f}) t={time.time()-t0:.1f}s ===", flush=True)

    stag = 0
    for rd in range(rounds):
        if wall_min > 0 and (time.time() - t0) > wall_min * 60.0:
            print(f"  [{tag}] wall_min reached at rd {rd}", flush=True)
            break
        if stage_min > 0 and (time.time() - t_stage0) > stage_min * 60.0:
            print(f"  [{tag}] stage_min ({stage_min:.1f}m) reached at rd {rd}", flush=True)
            break
        spiky = (not np.all(np.isfinite(raw_phi))) or (np.max(np.abs(np.diff(raw_phi[1:]))) > 150.0) or (np.max(np.abs(raw_phi)) > 2000.0)
        if spiky:
            phi_fit = fit_smooth_phi(B, rm, cols_b, cols_E, act)
            phi_use = phi_fit
            phi_chk = phi_fit
            mode = "S"
        else:
            phi_use = 0.75 * raw_phi + 0.25 * phi_s
            phi_chk = raw_phi
            phi_s = phi_use.copy()
            mode = "R"

        sb = np.ascontiguousarray([cols_b[i] for i in act], dtype=np.int32)
        sd = np.ascontiguousarray([cols_d[i] for i in act], dtype=np.float64)
        ob = np.zeros((trials, N), dtype=np.int32)
        od = np.zeros((trials, N, 3), dtype=np.float64)
        oE = np.zeros(trials, dtype=np.float64)
        orc = np.zeros(trials, dtype=np.float64)
        _LIB.price_columns(N, B, rm, phi_use, len(act), sb, sd,
                           trials, cd_passes, ang_steps, seed + 1009 * rd,
                           ob, od, oE, orc)
        true_rc = np.array([oE[t] - float(np.sum(phi_chk[ob[t]])) for t in range(trials)])
        order = np.argsort(true_rc)
        min_rc = float(true_rc[order[0]])
        added = 0
        rc_cut = 1e9 if (spiky and rd < 2) else -1e-5
        for t in order:
            if true_rc[t] >= rc_cut:
                break
            cb_t = tuple(int(x) for x in ob[t])
            if cb_t in col_map:
                idx = col_map[cb_t]
                if oE[t] < cols_E[idx] - 1e-9:
                    cols_E[idx] = float(oE[t])
                    cols_d[idx] = od[t].copy()
                    added += 1
            else:
                col_map[cb_t] = len(cols_b)
                cols_b.append(cb_t); cols_d.append(od[t].copy()); cols_E.append(float(oE[t]))
                added += 1
            if added >= max_add:
                break
        if added == 0:
            print(f"  [{tag} rd {rd:2d}{mode}] CONVERGED min_rc={min_rc:+.5f} t={time.time()-t0:.1f}s", flush=True)
            break
        t_lp = time.time()
        res2 = solve_lp(B, N, cols_b, cols_E, method=method, time_limit=240.0)
        dt_lp = time.time() - t_lp
        if not res2.success:
            print(f"  [{tag} rd {rd:2d}{mode}] LP failed ({res2.message}) — keeping prev", flush=True)
            break
        gain = (best_E - res2.fun) / I
        best_E = min(best_E, res2.fun)
        lam = (D - res2.fun) / I
        x_cur = res2.x.copy()
        raw_phi = res2.eqlin.marginals.copy()
        act = np.where(x_cur > 1e-10)[0]
        nnz = int(np.sum(x_cur > 1e-12))
        if rd % 4 == 0 or rd == rounds - 1 or gain > 2e-6 or dt_lp > 15.0:
            ref_s = f" vs_ref={(ref_E-res2.fun)/I:+.2e}" if ref_E is not None else ""
            print(f"  [{tag} rd {rd:2d}{mode}] E={res2.fun:.6f} lam={lam:.12f} dlam={gain:+.2e}{ref_s} min_rc={min_rc:+.4f} add={added:3d} nnz={nnz:4d} cols={len(cols_b):5d} lp={dt_lp:.1f}s t={time.time()-t0:.1f}s", flush=True)
        if gain < 1e-8 and not spiky:
            stag += 1
            if stag >= 6:
                print(f"  [{tag} rd {rd:2d}{mode}] PLATEAUED (6 iters <1e-8) t={time.time()-t0:.1f}s", flush=True)
                break
        else:
            stag = 0
        # Prune inactive worst-rc columns WITHOUT wasting a 2nd HiGHS solve!
        if len(cols_b) > int(2.4 * B) and rd + 1 < rounds:
            keep = set(int(i) for i in act)
            keep_extra = max(100, int(1.8 * B) - len(keep))
            rcs = [cols_E[i] - float(np.sum(phi_chk[list(cols_b[i])])) for i in range(len(cols_b))]
            extra = [i for i in np.argsort(rcs) if i not in keep][:keep_extra]
            keep.update(int(i) for i in extra)
            ks = sorted(keep)
            old_to_new = {old_i: new_i for new_i, old_i in enumerate(ks)}
            cols_b = [cols_b[i] for i in ks]
            cols_d = [cols_d[i] for i in ks]
            cols_E = [cols_E[i] for i in ks]
            x_cur = np.array([x_cur[i] for i in ks], dtype=np.float64)
            act = np.array([old_to_new[int(i)] for i in act], dtype=np.int32)
            col_map = {c: i for i, c in enumerate(cols_b)}

    w_pos = np.where(x_cur > 0)[0]
    w_act = x_cur[w_pos] / np.sum(x_cur[w_pos])
    cb_act = [cols_b[i] for i in w_pos]
    cd_act = [cols_d[i] for i in w_pos]
    return w_act, cb_act, cd_act, (D - best_E) / I, D, best_E, I


def refine_2x_smart(N, R_full, B, cb_act, cd_act, ref_bins, ref_dirs, K_full):
    B2 = 2 * B
    step = K_full // B2
    R2 = R_full[::step].copy()
    rm2 = compute_rm_avg(R_full, B2)
    in_b = np.ascontiguousarray(cb_act, dtype=np.int32)
    in_d = np.ascontiguousarray(cd_act, dtype=np.float64)
    out_a = np.zeros_like(in_b)
    out_b = np.zeros_like(in_b)
    nfl = _LIB.refine_2x_flip(N, len(cb_act), rm2, in_b, in_d, out_a, out_b, 8)
    print(f"  [refine_2x_smart] {B}->{B2}: flipped {nfl} half-bin signs across {len(cb_act)} cols", flush=True)
    col_d = {}
    for k in range(len(cb_act)):
        d_orig = cd_act[k]
        for child in (out_a[k], out_b[k]):
            ord_i = np.argsort(child)
            cc = tuple(int(child[i]) for i in ord_i)
            if cc not in col_d:
                col_d[cc] = d_orig[ord_i].copy()
    # Always inject exact projected reference witness columns!
    ref_map = project_ref(ref_bins, ref_dirs, K_full, B2)
    n_ref_new = 0
    for c, d in ref_map.items():
        if c not in col_d:
            col_d[c] = d
            n_ref_new += 1
    print(f"  [refine_2x_smart] merged {n_ref_new}/{len(ref_map)} new ref cols -> total {len(col_d)}", flush=True)
    cols_b = list(col_d.keys())
    cols_d = [col_d[c] for c in cols_b]
    ref_arr_b = np.array(list(ref_map.keys()), dtype=np.int32)
    ref_arr_d = np.array([ref_map[c] for c in ref_map.keys()], dtype=np.float64)
    ref_E = float(np.mean(eval_E_nq1(rm2, ref_arr_b, ref_arr_d)))
    return B2, R2, rm2, cols_b, cols_d, ref_E


def compile_to_json(N, B, R, w_act, cb_act, cd_act, out_json, D_mult=2048, rmax=10.0,
                    restarts=4, kicks=6, steps=120, note=""):
    keep = [i for i, w in enumerate(w_act) if w > 1e-10]
    w_k = w_act[keep]; cb_k = [cb_act[i] for i in keep]; cd_k = [cd_act[i] for i in keep]
    g = math.gcd(B, N)
    W_int = np.full(B, N // g, dtype=np.int64)
    Q_bin = B // g
    supp = [(float(w), c, d) for w, c, d in zip(w_k, cb_k, cd_k)]
    # Pick largest D_mult satisfying M*N <= 239000!
    chosen = None
    for dm in (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        if dm > D_mult:
            continue
        Q2, t2, it2 = round_general_lp_exact(supp, W_int, Q_bin, N, D_mult=dm)
        print(f"  [compile] try D_mult={dm}: Q={Q2} M={len(it2)} (M*N={len(it2)*N})", flush=True)
        if len(it2) * N <= 239000:
            chosen = (dm, Q2, t2, it2)
            break
        if chosen is None or len(it2) < len(chosen[3]):
            chosen = (dm, Q2, t2, it2)
    dm, Q, target, items = chosen
    dir_map = {c: d for c, d in zip(cb_k, cd_k)}
    L_p = len(items)
    U = [0]
    for _, a_l in items:
        U.append(U[-1] + a_l)
    T_new = np.zeros(B + 1, dtype=np.int64)
    T_new[1:] = np.cumsum(target)
    cur = T_new[:-1].copy()
    starts, speeds = [], []
    r0_all = np.zeros((L_p, N), dtype=np.float64)
    r1_all = np.zeros((L_p, N), dtype=np.float64)
    dirs_arr = np.zeros((L_p, N, 3), dtype=np.float64)
    rng = np.random.default_rng(77)

    for l, (col, a_l) in enumerate(items):
        cnt = Counter(col)
        st_row, sp_row = [], []
        seen_m = {}
        for i, b in enumerate(col):
            m = cnt[b]
            if m == 1:
                st_row.append(int(cur[b]))
                sp_row.append(1)
                f0 = (cur[b] - T_new[b]) / float(target[b])
                f1 = (cur[b] + a_l - T_new[b]) / float(target[b])
            else:
                idx_m = seen_m.get(b, 0)
                seen_m[b] = idx_m + 1
                if idx_m % 2 == 0:
                    st_row.append(int(cur[b]))
                    sp_row.append(int(m))
                    f0 = (cur[b] - T_new[b]) / float(target[b])
                    f1 = (cur[b] + m * a_l - T_new[b]) / float(target[b])
                else:
                    st_row.append(int(cur[b] + m * a_l))
                    sp_row.append(int(-m))
                    f0 = (cur[b] + m * a_l - T_new[b]) / float(target[b])
                    f1 = (cur[b] - T_new[b]) / float(target[b])
            r0_all[l, i] = (1.0 - f0) * R[b] + f0 * R[b + 1]
            r1_all[l, i] = (1.0 - f1) * R[b] + f1 * R[b + 1]
        for b, m in cnt.items():
            cur[b] += m * a_l
        starts.append(st_row); speeds.append(sp_row)
        if col in dir_map:
            dirs_arr[l] = dir_map[col]
        else:
            v = rng.normal(size=(N, 3))
            dirs_arr[l] = v / np.linalg.norm(v, axis=1, keepdims=True)
    assert np.array_equal(cur, T_new[1:])
    assert U[-1] == Q
    _KLIB.polish_pieces_gl4(N, L_p, r0_all.ctypes.data_as(_KDP), r1_all.ctypes.data_as(_KDP),
                            dirs_arr.ctypes.data_as(_KDP), restarts, kicks, steps, 21077)
    can_flip = np.ascontiguousarray([[1 if sp == 1 else 0 for sp in row] for row in speeds], dtype=np.int32)
    out_flips = np.zeros((L_p, N), dtype=np.int32)
    nfl = _LIB.flip_signs_gl4(N, L_p, r0_all, r1_all, dirs_arr, can_flip, out_flips, 6)
    for l in range(L_p):
        a_l = U[l + 1] - U[l]
        for i in range(N):
            if out_flips[l, i]:
                starts[l][i] += a_l
                speeds[l][i] = -1
    if nfl > 0:
        print(f"  [compile] GL4 sign-flip sweep flipped {nfl} electrons; re-polishing dirs", flush=True)
        _KLIB.polish_pieces_gl4(N, L_p, r0_all.ctypes.data_as(_KDP), r1_all.ctypes.data_as(_KDP),
                                dirs_arr.ctypes.data_as(_KDP), 2, 4, steps, 21099)
    sc = rmax / R[-1]
    R_out = [float(f"{r * sc:.15g}") for r in R]
    R_out[0] = 0.0
    for k in range(len(R_out) - 1):
        if not (R_out[k + 1] > R_out[k]):
            R_out[k + 1] = math.nextafter(R_out[k], math.inf)
    obj = {
        "N": int(N), "Q": int(Q),
        "T": [int(x) for x in T_new],
        "R": R_out,
        "U": [int(x) for x in U],
        "start": starts,
        "speed": speeds,
        "dirs": [[[float(f"{x:.14g}") for x in dirs_arr[l, i]] for i in range(N)] for l in range(L_p)],
        "note": note,
    }
    with open(out_json, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    print(f"Wrote {out_json} (M={L_p}, K={B}, Q={Q}, dm={dm}, {os.path.getsize(out_json)/1024:.1f} KiB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_lo", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--scales", default="240,480,960,1920,3840")
    ap.add_argument("--rounds_list", default="60,50,35,25,20")
    ap.add_argument("--trials_list", default="2048,2048,1024,1024,768")
    ap.add_argument("--stage_mins", default="2.0,4.5,4.5,4.5,4.5")
    ap.add_argument("--ipm_min_B", type=int, default=1920)
    ap.add_argument("--D_mult", type=int, default=2048)
    ap.add_argument("--wall_min", type=float, default=19.0)
    ap.add_argument("--seed", type=int, default=23001)
    ap.add_argument("--export_min_B", type=int, default=1920)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    N, M, K_full, R_full, ref_bins, ref_dirs = load_lo(args.in_lo)
    scales = [int(x) for x in args.scales.split(",")]
    rlist = [int(x) for x in args.rounds_list.split(",")]
    tlist = [int(x) for x in args.trials_list.split(",")]
    mlist = [float(x) for x in args.stage_mins.split(",")]
    B0 = scales[0]
    C0 = K_full // B0
    R = R_full[::C0].copy()
    rm = compute_rm_avg(R_full, B0)
    ref_map0 = project_ref(ref_bins, ref_dirs, K_full, B0)
    cols_b = list(ref_map0.keys())
    cols_d = [ref_map0[c] for c in cols_b]
    ref_E = float(np.mean(eval_E_nq1(rm, np.array(cols_b, dtype=np.int32), np.array(cols_d, dtype=np.float64))))

    for si, B_tgt in enumerate(scales):
        if si > 0:
            assert B_tgt == 2 * B, f"Scales must double: {B} -> {B_tgt}"
            B, R, rm, cols_b, cols_d, ref_E = refine_2x_smart(
                N, R_full, B, cols_b, cols_d, ref_bins, ref_dirs, K_full
            )
        else:
            B = B0
        rds = rlist[si] if si < len(rlist) else rlist[-1]
        trs = tlist[si] if si < len(tlist) else tlist[-1]
        smin = mlist[si] if si < len(mlist) else mlist[-1]
        madd = max(160, min(500, B_tgt // 2))
        w_act, cols_b, cols_d, lam, D, E, I = run_stage(
            N, B, R, rm, cols_b, cols_d, rds, trs, 24, 120, madd,
            args.seed + 10000 * si, t0, f"B{B}", wall_min=args.wall_min,
            stage_min=smin, ipm_min_B=args.ipm_min_B, ref_E=ref_E
        )
        np.savez(os.path.join(args.out_dir, f"kantN{N}_B{B}.npz"),
                 N=N, B=B, R=R, rm_avg=rm, weights=w_act,
                 bins=np.array(cols_b, dtype=np.int32),
                 dirs=np.array(cols_d, dtype=np.float64), D=D, E=E, I=I, lam=lam)
        if B >= args.export_min_B or si == len(scales) - 1:
            compile_to_json(N, B, R, w_act, cols_b, cols_d,
                            os.path.join(args.out_dir, f"N{N}_kant_B{B}.json"),
                            D_mult=args.D_mult,
                            note=f"OPB P35 N={N} multi-scale Kantorovich LP v3 (B={B}, M={len(cols_b)})")


if __name__ == "__main__":
    main()
