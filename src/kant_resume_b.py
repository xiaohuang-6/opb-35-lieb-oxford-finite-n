import os
#!/usr/bin/env python3
"""Resume Kantorovich LP column generation directly from a saved kantN*_B*.npz
checkpoint at scale B (e.g. B=1920 or B=3840), benchmarking highs-ds vs highs-ipm
(and using HiGHS dual simplex or IPM with large max_add + smart pruning),
optionally refining 2x to B2=2*B with refine_2x_flip, and exporting high-fidelity
D_mult (up to 8192) GL4-sign-flipped JSON for ad2 + check.py!
"""
import argparse, json, math, os, sys, time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kant_n60_ms_v3 as K3


def solve_lp_opt(B, N, cols_b, cols_E, method="highs-ds", time_limit=600.0, tol=1e-6):
    if os.environ.get("KANT_SOLVER", "highs") == "blas_ipm" and B >= int(os.environ.get("BLAS_IPM_MIN_B", "960")):
        import blas_ipm
        return blas_ipm.solve_kantorovich_ipm(
            B, N, cols_b, cols_E,
            tol=min(tol, 1e-7), max_iter=int(os.environ.get("BLAS_IPM_MAXIT", "55")),
            time_limit=time_limit, verbose=(os.environ.get("BLAS_IPM_VERBOSE", "0") == "1")
        )
    nc = len(cols_b)
    rows = np.fromiter((b for c in cols_b for b in c), dtype=np.int32, count=nc * N)
    cols = np.repeat(np.arange(nc, dtype=np.int32), N)
    data = np.ones(nc * N, dtype=np.float64)
    A = csc_matrix((data, (rows, cols)), shape=(B, nc))
    rhs = np.full(B, float(N) / B, dtype=np.float64)
    cost = np.array(cols_E, dtype=np.float64)
    opts = {
        "time_limit": time_limit,
        "primal_feasibility_tolerance": tol,
        "dual_feasibility_tolerance": tol,
    }
    if os.environ.get("HIGHS_PARALLEL", "0") == "1":
        opts["parallel"] = True
        opts["threads"] = int(os.environ.get("HIGHS_THREADS", "1"))
    if method == "highs-ipm":
        opts["ipm_optimality_tolerance"] = max(tol, 1e-7)
        xc = os.environ.get("HIGHS_CROSSOVER", "on")
        if xc in ("on", "off", "choose"):
            opts["run_crossover"] = xc
    if os.environ.get("HIGHS_DISP", "0") == "1":
        opts["disp"] = True
    res = linprog(cost, A_eq=A, b_eq=rhs, bounds=(0, None), method=method, options=opts)
    return res


def _round_safe(supp, W_int, Q_bin, N, D_mult):
    """Exact integer rounding; tolerates tiny marginal slack/overshoot (e.g. from IPM)
    by decrementing smallest-fractional columns on any oversubscribed bin before packing."""
    from collections import Counter
    B = len(W_int)
    Q = int(D_mult) * int(Q_bin)
    target = D_mult * W_int.astype(np.int64)
    cols = [tuple(int(x) for x in c) for _, c, _ in supp]
    ps = np.array([float(p) for p, _, _ in supp], dtype=np.float64)
    ps /= np.sum(ps)
    a = np.floor(ps * Q).astype(np.int64)
    rem = target.copy()
    bin_cols = [[] for _ in range(B)]
    for j, c in enumerate(cols):
        if a[j] > 0:
            for b in c:
                rem[b] -= a[j]
            for b in set(c):
                bin_cols[b].append(j)
    frac = ps * Q - a
    for b in np.where(rem < 0)[0]:
        cands = sorted(bin_cols[b], key=lambda j: frac[j])
        while rem[b] < 0:
            prog = False
            for j in cands:
                if a[j] > 0:
                    a[j] -= 1
                    for bb in cols[j]:
                        rem[bb] += 1
                    prog = True
                    if rem[b] >= 0:
                        break
            if not prog:
                raise RuntimeError(f"_round_safe failed on bin {b}, rem={rem[b]}")
    assert np.all(rem >= 0)
    # Phase 1: increment columns that fit (largest frac first)
    order = np.argsort(-frac)
    changed = True
    while changed and np.sum(rem) > 0:
        changed = False
        for j in order:
            cnt = Counter(cols[j])
            if all(rem[b] >= m for b, m in cnt.items()):
                a[j] += 1
                for b, m in cnt.items():
                    rem[b] -= m
                changed = True
    # Phase 2: pack residual demands
    extra = {}
    rem_tot = int(np.sum(rem))
    if rem_tot > 0:
        assert rem_tot % N == 0
        rem_idx = []
        for b in range(B):
            if rem[b] > 0:
                rem_idx.extend([b] * int(rem[b]))
        m_left = rem_tot // N
        for r_i in range(m_left):
            chosen = tuple(sorted(rem_idx[r_i + i * m_left] for i in range(N)))
            extra[chosen] = extra.get(chosen, 0) + 1
    items = [(cols[j], int(a[j])) for j in range(len(cols)) if a[j] > 0]
    for c, cnt_c in extra.items():
        items.append((c, int(cnt_c)))
    assert sum(v for _, v in items) == Q
    return Q, target, items


def _ir_l1_cleanup(B, N, w_k, cb_k, cd_k, rm=None):
    """Pure BLAS-3 Mehrotra IPM + Iteratively Reweighted L1 (zero HiGHS!) basis sparsifier.
    Drives degenerate/dust interior-point weights below 1e-10 while preserving marg_err < 1e-10
    and optimal objective to ~1e-8!"""
    import blas_ipm
    nc = len(cb_k)
    if rm is not None:
        all_cost = np.asarray(K3.eval_E_nq1(rm, np.array(cb_k, dtype=np.int32), np.array(cd_k, dtype=np.float64)), dtype=np.float64)
    else:
        all_cost = np.zeros(nc, dtype=np.float64)
    c_scale = max(float(np.std(all_cost)), 1.0)
    w = w_k / np.sum(w_k)
    best_out = (w, cb_k, cd_k)
    # Also tighten slightly in pass 0..2 with tiny concave penalty -> 1/(w + eps)
    for k, (alpha, eps) in enumerate(((2e-7, 1e-4), (1e-6, 5e-5), (5e-6, 2e-5))):
        t0 = time.time()
        c_mod = all_cost + (alpha * c_scale) * (1.0 / (w + eps))
        r = blas_ipm.solve_kantorovich_ipm(B, N, cb_k, c_mod, tol=1e-10, max_iter=100, time_limit=90.0)
        if not r.success or r.x is None:
            print(f"  [ir_l1 k={k}] failed ({time.time()-t0:.1f}s): {r.message}", flush=True)
            continue
        wk = r.x / np.sum(r.x)
        kp = np.where(wk > 1e-9)[0]
        marg = np.zeros(B, dtype=np.float64)
        for j in kp:
            for b in cb_k[j]:
                marg[b] += wk[j]
        tgt = float(N) / float(B)
        merr = float(np.max(np.abs(marg - tgt)) / tgt)
        dE = float(np.dot(all_cost, r.x) - np.dot(all_cost, w_k))
        print(f"  [ir_l1 k={k}] ok in {time.time()-t0:.1f}s: {nc} -> {len(kp)}/{B} cols, merr={merr:.2e}, dE={dE:+.2e}", flush=True)
        w = wk
        if len(kp) >= int(0.75 * B) and merr < 1e-6:
            ww = wk[kp] / np.sum(wk[kp])
            best_out = (ww, [cb_k[i] for i in kp], [cd_k[i] for i in kp])
            if len(kp) <= int(1.015 * B) and merr < 1e-8:
                break
    return best_out


def _highs_exact_cleanup(B, N, w_k, cb_k, cd_k, rm=None):
    if os.environ.get("KANT_CLEANUP_MODE", "ir_l1") == "ir_l1":
        return _ir_l1_cleanup(B, N, w_k, cb_k, cd_k, rm=rm)
    # Optional HiGHS cleanup for small B only
    nc = len(cb_k)
    rows = np.fromiter((b for c in cb_k for b in c), dtype=np.int32, count=nc * N)
    cols = np.repeat(np.arange(nc, dtype=np.int32), N)
    data = np.ones(nc * N, dtype=np.float64)
    A = csc_matrix((data, (rows, cols)), shape=(B, nc))
    rhs = np.full(B, float(N) / B, dtype=np.float64)
    cost = np.asarray(K3.eval_E_nq1(rm, np.array(cb_k, dtype=np.int32), np.array(cd_k, dtype=np.float64)), dtype=np.float64) if rm is not None else np.zeros(nc)
    r = linprog(cost, A_eq=A, b_eq=rhs, bounds=(0, None), method="highs-ds", options={"time_limit": 90.0, "primal_feasibility_tolerance": 1e-7, "dual_feasibility_tolerance": 1e-7})
    if r.success and r.x is not None:
        kp = np.where(r.x > 1e-12)[0]
        return r.x[kp] / np.sum(r.x[kp]), [cb_k[i] for i in kp], [cd_k[i] for i in kp]
    return _ir_l1_cleanup(B, N, w_k, cb_k, cd_k, rm=rm)


def compile_hi(N, B, R, w_act, cb_act, cd_act, out_json, max_dm=8192, rmax=10.0,
               restarts=4, kicks=6, steps=140, note="", rm=None):
    keep = [i for i, w in enumerate(w_act) if w > 1e-10]
    w_k = w_act[keep] / np.sum(w_act[keep]); cb_k = [cb_act[i] for i in keep]; cd_k = [cd_act[i] for i in keep]
    marg = np.zeros(B, dtype=np.float64)
    for j, c in enumerate(cb_k):
        for b in c:
            marg[b] += w_k[j]
    tgt_f = float(N) / float(B)
    m_err = float(np.max(np.abs(marg - tgt_f)) / tgt_f)
    if os.environ.get("KANT_EXACT_CLEANUP", "1") == "1" and (len(w_k) > B or m_err > 1e-8):
        print(f"  [compile] basis cleanup triggered (len={len(w_k)}, B={B}, marg_err={m_err:.2e})", flush=True)
        w_k, cb_k, cd_k = _highs_exact_cleanup(B, N, w_k, cb_k, cd_k, rm=rm)
    g = math.gcd(B, N)
    W_int = np.full(B, N // g, dtype=np.int64)
    Q_bin = B // g
    supp = [(float(w), c, d) for w, c, d in zip(w_k, cb_k, cd_k)]
    chosen = None
    for dm in (65536, 32768, 16384, 8192, 4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        if dm > max_dm:
            continue
        try:
            Q2, t2, it2 = K3.round_general_lp_exact(supp, W_int, Q_bin, N, D_mult=dm)
        except AssertionError as e:
            print(f"  [compile] dm={dm} using _round_safe ({e})", flush=True)
            Q2, t2, it2 = _round_safe(supp, W_int, Q_bin, N, dm)
        print(f"  [compile] try D_mult={dm}: Q={Q2} M={len(it2)} (M*N={len(it2)*N})", flush=True)
        if len(it2) * N <= 239000 and len(it2) <= 19800 and Q2 <= (1 << 38):
            chosen = (dm, Q2, t2, it2)
            break
        if chosen is None or len(it2) < len(chosen[3]):
            chosen = (dm, Q2, t2, it2)
    dm, Q, target, items = chosen
    # Temporarily call K3 helper logic inline via dm
    from collections import Counter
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
                st_row.append(int(cur[b])); sp_row.append(1)
                f0 = (cur[b] - T_new[b]) / float(target[b])
                f1 = (cur[b] + a_l - T_new[b]) / float(target[b])
            else:
                idx_m = seen_m.get(b, 0); seen_m[b] = idx_m + 1
                if idx_m % 2 == 0:
                    st_row.append(int(cur[b])); sp_row.append(int(m))
                    f0 = (cur[b] - T_new[b]) / float(target[b])
                    f1 = (cur[b] + m * a_l - T_new[b]) / float(target[b])
                else:
                    st_row.append(int(cur[b] + m * a_l)); sp_row.append(int(-m))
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
    assert np.array_equal(cur, T_new[1:]) and U[-1] == Q
    K3._KLIB.polish_pieces_gl4(N, L_p, r0_all.ctypes.data_as(K3._KDP), r1_all.ctypes.data_as(K3._KDP),
                                dirs_arr.ctypes.data_as(K3._KDP), restarts, kicks, steps, 24077)
    can_flip = np.ascontiguousarray([[1 if sp == 1 else 0 for sp in row] for row in speeds], dtype=np.int32)
    out_flips = np.zeros((L_p, N), dtype=np.int32)
    nfl = K3._LIB.flip_signs_gl4(N, L_p, r0_all, r1_all, dirs_arr, can_flip, out_flips, 8)
    for l in range(L_p):
        a_l = U[l + 1] - U[l]
        for i in range(N):
            if out_flips[l, i]:
                starts[l][i] += a_l
                speeds[l][i] = -1
    if nfl > 0:
        print(f"  [compile] GL4 sign-flip sweep flipped {nfl} electrons; re-polishing dirs", flush=True)
        K3._KLIB.polish_pieces_gl4(N, L_p, r0_all.ctypes.data_as(K3._KDP), r1_all.ctypes.data_as(K3._KDP),
                                    dirs_arr.ctypes.data_as(K3._KDP), 3, 6, steps, 24099)
    sc = rmax / R[-1]
    R_out = [float(f"{r * sc:.15g}") for r in R]
    R_out[0] = 0.0
    for k in range(len(R_out) - 1):
        if not (R_out[k + 1] > R_out[k]):
            R_out[k + 1] = math.nextafter(R_out[k], math.inf)
    obj = {
        "N": int(N), "Q": int(Q),
        "T": [int(x) for x in T_new], "R": R_out, "U": [int(x) for x in U],
        "start": starts, "speed": speeds,
        "dirs": [[[float(f"{x:.14g}") for x in dirs_arr[l, i]] for i in range(N)] for l in range(L_p)],
        "note": note,
    }
    with open(out_json, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    print(f"Wrote {out_json} (M={L_p}, K={B}, Q={Q}, dm={dm}, {os.path.getsize(out_json)/1024:.1f} KiB)", flush=True)


def run_resumed(N, B, R, rm, cols_b, cols_d, ref_E, rounds, trials, max_add, wall_min,
                seed, t0, tag, method="auto", time_limit=600.0, prune_mult=2.2, keep_mult=1.6,
                tol=1e-6, cd_passes=24, ang_steps=120, out_npz=None, out_json=None, max_dm=8192):
    D, I = K3.eval_DI(R, N)
    col_map = {c: i for i, c in enumerate(cols_b)}
    cols_E = list(K3.eval_E_nq1(rm, np.array(cols_b, dtype=np.int32), np.array(cols_d, dtype=np.float64)))
    if method == "auto":
        t1 = time.time(); r_ipm = solve_lp_opt(B, N, cols_b, cols_E, "highs-ipm", time_limit=240.0, tol=tol); dt_ipm = time.time() - t1
        t2 = time.time(); r_ds = solve_lp_opt(B, N, cols_b, cols_E, "highs-ds", time_limit=240.0, tol=tol); dt_ds = time.time() - t2
        print(f"  [bench B{B}] highs-ipm: ok={r_ipm.success} {dt_ipm:.1f}s | highs-ds: ok={r_ds.success} {dt_ds:.1f}s", flush=True)
        if r_ds.success and ((not r_ipm.success) or dt_ds <= dt_ipm * 1.1):
            method, res = "highs-ds", r_ds
        elif r_ipm.success:
            method, res = "highs-ipm", r_ipm
        else:
            raise RuntimeError(f"[{tag}] both ipm and ds failed!")
    else:
        t1 = time.time(); res = solve_lp_opt(B, N, cols_b, cols_E, method, time_limit=time_limit, tol=tol)
        print(f"  [lp0 B{B}] {method}: ok={res.success} {time.time()-t1:.1f}s", flush=True)
        if not res.success:
            fb = "highs-ds" if method == "highs-ipm" else "highs-ipm"
            t2 = time.time(); res = solve_lp_opt(B, N, cols_b, cols_E, fb, time_limit=time_limit, tol=tol)
            print(f"  [lp0 B{B}] fallback {fb}: ok={res.success} {time.time()-t2:.1f}s", flush=True)
            method = fb
            if not res.success:
                raise RuntimeError(f"[{tag}] LP0 failed: {res.message}")

    x_cur = res.x.copy(); raw_phi = res.eqlin.marginals.copy()
    act = np.where(x_cur > 1e-10)[0]
    phi_s = K3.fit_smooth_phi(B, rm, cols_b, cols_E, act)
    best_E = res.fun
    print(f"=== [{tag}] B={B} ({method}) seed_cols={len(cols_b)} nnz={len(act)} E={best_E:.6f} lam_avg={(D-best_E)/I:.12f} vs_ref={(ref_E-best_E)/I:+.2e} t={time.time()-t0:.1f}s ===", flush=True)

    stag = 0
    for rd in range(rounds):
        if wall_min > 0 and (time.time() - t0) > wall_min * 60.0:
            print(f"  [{tag}] wall_min ({wall_min:.1f}m) reached at rd {rd}", flush=True)
            break
        spiky = (not np.all(np.isfinite(raw_phi))) or (np.max(np.abs(np.diff(raw_phi[1:]))) > 150.0) or (np.max(np.abs(raw_phi)) > 2000.0)
        if spiky:
            phi_fit = K3.fit_smooth_phi(B, rm, cols_b, cols_E, act)
            phi_use = phi_chk = phi_fit; mode = "S"
        else:
            phi_use = 0.75 * raw_phi + 0.25 * phi_s
            phi_chk = raw_phi; phi_s = phi_use.copy(); mode = "R"
        sb = np.ascontiguousarray([cols_b[i] for i in act], dtype=np.int32)
        sd = np.ascontiguousarray([cols_d[i] for i in act], dtype=np.float64)
        ob = np.zeros((trials, N), dtype=np.int32)
        od = np.zeros((trials, N, 3), dtype=np.float64)
        oE = np.zeros(trials, dtype=np.float64)
        orc = np.zeros(trials, dtype=np.float64)
        t_pr = time.time()
        K3._LIB.price_columns(N, B, rm, phi_use, len(act), sb, sd,
                              trials, cd_passes, ang_steps, seed + 1009 * rd,
                              ob, od, oE, orc)
        dt_pr = time.time() - t_pr
        true_rc = np.array([oE[t] - float(np.sum(phi_chk[ob[t]])) for t in range(trials)])
        order = np.argsort(true_rc)
        min_rc = float(true_rc[order[0]])
        added = 0
        rc_cut = 1e9 if (spiky and rd < 2) else -1e-5
        for t in order:
            if true_rc[t] >= rc_cut: break
            cb_t = tuple(int(x) for x in ob[t])
            if cb_t in col_map:
                idx = col_map[cb_t]
                if oE[t] < cols_E[idx] - 1e-9:
                    cols_E[idx] = float(oE[t]); cols_d[idx] = od[t].copy(); added += 1
            else:
                col_map[cb_t] = len(cols_b)
                cols_b.append(cb_t); cols_d.append(od[t].copy()); cols_E.append(float(oE[t])); added += 1
            if added >= max_add: break
        if added == 0:
            print(f"  [{tag} rd {rd:2d}{mode}] CONVERGED min_rc={min_rc:+.5f} t={time.time()-t0:.1f}s", flush=True)
            break
        t_lp = time.time()
        res2 = solve_lp_opt(B, N, cols_b, cols_E, method=method, time_limit=time_limit, tol=tol)
        dt_lp = time.time() - t_lp
        if not res2.success:
            print(f"  [{tag} rd {rd:2d}{mode}] LP failed ({res2.message}) — keeping prev", flush=True)
            break
        gain = (best_E - res2.fun) / I
        best_E = min(best_E, res2.fun)
        x_cur = res2.x.copy(); raw_phi = res2.eqlin.marginals.copy()
        act = np.where(x_cur > 1e-10)[0]
        nnz = int(np.sum(x_cur > 1e-12))
        print(f"  [{tag} rd {rd:2d}{mode}] E={res2.fun:.6f} lam={(D-res2.fun)/I:.12f} dlam={gain:+.2e} vs_ref={(ref_E-res2.fun)/I:+.2e} min_rc={min_rc:+.4f} add={added:4d} nnz={nnz:4d} cols={len(cols_b):5d} pr={dt_pr:.1f}s lp={dt_lp:.1f}s t={time.time()-t0:.1f}s", flush=True)
        # Checkpoint every 3 rounds!
        if out_npz and (rd % 3 == 2 or rd == rounds - 1):
            wp = np.where(x_cur > 0)[0]
            wa = x_cur[wp] / np.sum(x_cur[wp])
            np.savez(out_npz, N=N, B=B, R=R, rm_avg=rm, weights=wa,
                     bins=np.array([cols_b[i] for i in wp], dtype=np.int32),
                     dirs=np.array([cols_d[i] for i in wp], dtype=np.float64),
                     D=D, E=best_E, I=I, lam=(D-best_E)/I)
        if gain < 1e-8 and not spiky:
            stag += 1
            if stag >= 6:
                print(f"  [{tag} rd {rd:2d}{mode}] PLATEAUED t={time.time()-t0:.1f}s", flush=True)
                break
        else:
            stag = 0
        if len(cols_b) > int(prune_mult * B) and rd + 1 < rounds:
            keep = set(int(i) for i in act)
            keep_extra = max(100, int(keep_mult * B) - len(keep))
            rcs = [cols_E[i] - float(np.sum(phi_chk[list(cols_b[i])])) for i in range(len(cols_b))]
            extra = [i for i in np.argsort(rcs) if i not in keep][:keep_extra]
            keep.update(int(i) for i in extra)
            ks = sorted(keep)
            old_to_new = {old_i: new_i for new_i, old_i in enumerate(ks)}
            cols_b = [cols_b[i] for i in ks]; cols_d = [cols_d[i] for i in ks]; cols_E = [cols_E[i] for i in ks]
            x_cur = np.array([x_cur[i] for i in ks], dtype=np.float64)
            act = np.array([old_to_new[int(i)] for i in act], dtype=np.int32)
            col_map = {c: i for i, c in enumerate(cols_b)}

    wp = np.where(x_cur > 0)[0]
    w_act = x_cur[wp] / np.sum(x_cur[wp])
    cb_act = [cols_b[i] for i in wp]
    cd_act = [cols_d[i] for i in wp]
    if out_npz:
        np.savez(out_npz, N=N, B=B, R=R, rm_avg=rm, weights=w_act,
                 bins=np.array(cb_act, dtype=np.int32),
                 dirs=np.array(cd_act, dtype=np.float64),
                 D=D, E=best_E, I=I, lam=(D-best_E)/I)
    if out_json:
        compile_hi(N, B, R, w_act, cb_act, cd_act, out_json, max_dm=max_dm,
                   note=f"OPB P35 N={N} Kantorovich LP resumed (B={B}, nnz={len(cb_act)})")
    return w_act, cb_act, cd_act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume_npz", required=True)
    ap.add_argument("--ref_lo", required=True)
    ap.add_argument("--R_from_json", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--trials", type=int, default=4096)
    ap.add_argument("--max_add", type=int, default=960)
    ap.add_argument("--method", default="auto")
    ap.add_argument("--time_limit", type=float, default=600.0)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--prune_mult", type=float, default=2.2)
    ap.add_argument("--keep_mult", type=float, default=1.6)
    ap.add_argument("--cd_passes", type=int, default=24)
    ap.add_argument("--wall_min", type=float, default=18.0)
    ap.add_argument("--max_dm", type=int, default=8192)
    ap.add_argument("--double_to_next", action="store_true")
    ap.add_argument("--next_rounds", type=int, default=6)
    ap.add_argument("--next_wall_min", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=24001)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    N, M, K_full, R_full, ref_bins, ref_dirs = K3.load_lo(args.ref_lo)
    if args.R_from_json and os.path.isfile(args.R_from_json):
        jo = json.load(open(args.R_from_json))
        assert jo["N"] == N
        t_j = np.array(jo["T"], dtype=np.float64) / float(jo["Q"])
        r_j = np.array(jo["R"], dtype=np.float64); r_j /= r_j[-1]
        t_u = np.linspace(0.0, float(N), K_full + 1)
        R_full = np.interp(t_u, t_j, r_j)
        R_full[0] = 0.0; R_full[-1] = 1.0
        for kk in range(len(R_full) - 1):
            if R_full[kk + 1] <= R_full[kk]:
                R_full[kk + 1] = math.nextafter(R_full[kk], math.inf)
        print(f"Loaded optimal R(t) from {args.R_from_json} (R1={R_full[1]:.3e}, 1-R[-2]={1-R_full[-2]:.3e})", flush=True)
    z = np.load(args.resume_npz)
    B = int(z["B"]); assert int(z["N"]) == N
    if args.R_from_json and os.path.isfile(args.R_from_json):
        R = R_full[::(K_full // B)].copy()
    else:
        R = z["R"].astype(np.float64)
    rm = K3.compute_rm_avg(R_full, B)
    col_d = {tuple(int(x) for x in c): d.copy() for c, d in zip(z["bins"], z["dirs"])}
    ref_map = K3.project_ref(ref_bins, ref_dirs, K_full, B)
    for c, d in ref_map.items():
        if c not in col_d: col_d[c] = d
    cols_b = list(col_d.keys()); cols_d = [col_d[c] for c in cols_b]
    ref_arr_b = np.array(list(ref_map.keys()), dtype=np.int32)
    ref_arr_d = np.array([ref_map[c] for c in ref_map.keys()], dtype=np.float64)
    ref_E = float(np.mean(K3.eval_E_nq1(rm, ref_arr_b, ref_arr_d)))

    w_act, cb_act, cd_act = run_resumed(
        N, B, R, rm, cols_b, cols_d, ref_E, args.rounds, args.trials, args.max_add,
        args.wall_min, args.seed, t0, f"B{B}", method=args.method, time_limit=args.time_limit,
        tol=args.tol, prune_mult=args.prune_mult, keep_mult=args.keep_mult, cd_passes=args.cd_passes,
        out_npz=os.path.join(args.out_dir, f"kantN{N}_B{B}.npz"),
        out_json=os.path.join(args.out_dir, f"N{N}_kant_B{B}.json"), max_dm=args.max_dm
    )
    if args.double_to_next:
        B2, R2, rm2, cb2, cd2, ref_E2 = K3.refine_2x_smart(
            N, R_full, B, cb_act, cd_act, ref_bins, ref_dirs, K_full
        )
        run_resumed(
            N, B2, R2, rm2, cb2, cd2, ref_E2, args.next_rounds, max(1024, args.trials // 2),
            max(600, args.max_add), args.next_wall_min, args.seed + 50000, t0, f"B{B2}",
            method="highs-ipm", time_limit=args.time_limit, tol=args.tol,
            out_npz=os.path.join(args.out_dir, f"kantN{N}_B{B2}.npz"),
            out_json=os.path.join(args.out_dir, f"N{N}_kant_B{B2}.json"), max_dm=args.max_dm
        )


if __name__ == "__main__":
    main()
