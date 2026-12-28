import os
#!/usr/bin/env python3
"""Multi-Basin, Multiplicity-Allowed (Thomson shells m<=max_mult!) Kantorovich LP v4
for OPB P35 N=60!

Discovered breakthroughs combined in one clean driver:
  1. Uses v4 C++/OpenMP pricer allowing same-shell multi-electron clusters
     (m = 2 antipodal pair, 3 triangle, 4 tetrahedron, ..., max_mult <= 12) —
     completely legal in check.py via counter-moving speed = +/-m (MAX_SPEED=64)!
  2. Optionally pools diverse basins at B=240 via --pool_npz and --pool_lo flags.
  3. Uses the supplied --R_from_json profile (for outer R(t) feedback).
  4. Runs exact rm_avg + refine_2x_smart (libkant60.so) + highs-ds (B<=480) ->
     highs-ipm (B>=960) + high-fidelity rounding (dm up to 65536) + GL4 sign-flips!
"""
import argparse, ctypes, glob, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kant_n60_ms_v3 as K3
import kant_resume_b as KR

_LIB4 = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libkant60_v4.so"))
_DP = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_IP = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_LIB4.price_columns_mm.argtypes = [
    ctypes.c_int, ctypes.c_int, _DP, _DP,
    ctypes.c_int, _IP, _DP,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    _IP, _DP, _DP, _DP,
]
_LIB4.price_columns_mm.restype = ctypes.c_int


def load_R_from_json(path, N, K_full):
    jo = json.load(open(path))
    assert jo["N"] == N
    t_j = np.array(jo["T"], dtype=np.float64) / float(jo["Q"])
    r_j = np.array(jo["R"], dtype=np.float64); r_j /= r_j[-1]
    t_u = np.linspace(0.0, float(N), K_full + 1)
    R_full = np.interp(t_u, t_j, r_j)
    R_full[0] = 0.0; R_full[-1] = 1.0
    for kk in range(len(R_full) - 1):
        if R_full[kk + 1] <= R_full[kk]:
            R_full[kk + 1] = math.nextafter(R_full[kk], math.inf)
    return R_full


def add_npz_to_pool(col_d, npz_path, B_tgt):
    if not os.path.isfile(npz_path):
        return 0
    z = np.load(npz_path)
    B_src = int(z["B"])
    kb = z["bins"]; kd = z["dirs"]
    added = 0
    if B_src == B_tgt:
        for c, d in zip(kb, kd):
            t = tuple(int(x) for x in c)
            if t not in col_d:
                col_d[t] = d.copy(); added += 1
    elif B_src > B_tgt and B_src % B_tgt == 0:
        fac = B_src // B_tgt
        for c, d in zip(kb, kd):
            ord_i = np.argsort(c)
            t = tuple(int(c[i] // fac) for i in ord_i)
            if t not in col_d:
                col_d[t] = d[ord_i].copy(); added += 1
    return added


def add_lo_to_pool(col_d, lo_path, B_tgt):
    if not os.path.isfile(lo_path):
        return 0
    N, M, K, _, bins, dirs = K3.load_lo(lo_path)
    if K % B_tgt != 0:
        return 0
    C = K // B_tgt
    added = 0
    for k in range(M):
        ord_i = np.argsort(bins[k])
        t = tuple(int(bins[k, i] // C) for i in ord_i)
        if t not in col_d:
            col_d[t] = np.array([dirs[k, i] for i in ord_i], dtype=np.float64)
            added += 1
    return added


def run_stage_mm(N, B, R, rm, cols_b, cols_d, rounds, trials, max_add, max_mult,
                 seed, t0, tag, method="highs-ds", stage_min=5.0, wall_min=20.0,
                 time_limit=360.0, prune_mult=2.5, keep_mult=1.7, cd_passes=28, ang_steps=130, ref_E=None):
    t_s0 = time.time()
    D, I = K3.eval_DI(R, N)
    col_map = {c: i for i, c in enumerate(cols_b)}
    cols_E = list(K3.eval_E_nq1(rm, np.array(cols_b, dtype=np.int32), np.array(cols_d, dtype=np.float64)))
    t_lp0 = time.time()
    res = KR.solve_lp_opt(B, N, cols_b, cols_E, method=method, time_limit=time_limit, tol=1e-6)
    if (not res.success) or (res.x is None):
        fb = "highs-ds" if method == "highs-ipm" else "highs-ipm"
        res = KR.solve_lp_opt(B, N, cols_b, cols_E, method=fb, time_limit=time_limit, tol=1e-6)
        method = fb
    if (not res.success) or (res.x is None):
        raise RuntimeError(f"[{tag}] LP0 failed: {res.message}")
    x_cur = res.x.copy(); raw_phi = res.eqlin.marginals.copy()
    _thr = 1e-7 if (os.environ.get("KANT_SOLVER", "highs") == "blas_ipm" or os.environ.get("HIGHS_CROSSOVER", "on") == "off") else 1e-10
    act = np.where(x_cur > _thr)[0]
    if len(act) > int(1.25 * B):
        act = np.argsort(x_cur)[-int(1.15 * B):]
    phi_s = K3.fit_smooth_phi(B, rm, cols_b, cols_E, act)
    best_E = res.fun
    ref_s = f" vs_ref={(ref_E-best_E)/I:+.2e}" if ref_E is not None else ""
    print(f"\n=== [{tag}] B={B} mm={max_mult} ({method}, lp0={time.time()-t_lp0:.1f}s) seed_cols={len(cols_b)} nnz={len(act)} E={best_E:.6f} lam={(D-best_E)/I:.12f}{ref_s} t={time.time()-t0:.1f}s ===", flush=True)

    stag = 0
    for rd in range(rounds):
        if (time.time() - t0) > wall_min * 60.0 or (time.time() - t_s0) > stage_min * 60.0:
            print(f"  [{tag}] budget hit at rd {rd}", flush=True)
            break
        # Tighter spike threshold (50 interior diff!) avoids noisy duals at B=960/1920!
        _dmax = float(os.environ.get("KANT_SPIKE_DIFF", "80.0"))
        _amax = float(os.environ.get("KANT_SPIKE_ABS", "1500.0"))
        spiky = (not np.all(np.isfinite(raw_phi))) or (np.max(np.abs(np.diff(raw_phi[1:]))) > _dmax) or (np.max(np.abs(raw_phi)) > _amax)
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
        _LIB4.price_columns_mm(N, B, rm, phi_use, len(act), sb, sd,
                               trials, cd_passes, ang_steps, max_mult, seed + 1009 * rd,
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
        res2 = KR.solve_lp_opt(B, N, cols_b, cols_E, method=method, time_limit=time_limit, tol=1e-6)
        dt_lp = time.time() - t_lp
        if (not res2.success) or (res2.x is None):
            print(f"  [{tag} rd {rd:2d}{mode}] LP failed ({res2.message}) — keeping prev", flush=True)
            break
        gain = (best_E - res2.fun) / I
        best_E = min(best_E, res2.fun)
        x_cur = res2.x.copy(); raw_phi = res2.eqlin.marginals.copy()
        _thr = 1e-7 if (os.environ.get("KANT_SOLVER", "highs") == "blas_ipm" or os.environ.get("HIGHS_CROSSOVER", "on") == "off") else 1e-10
        act = np.where(x_cur > _thr)[0]
        if len(act) > int(1.25 * B):
            act = np.argsort(x_cur)[-int(1.15 * B):]
        nnz = int(np.sum(x_cur > 1e-12))
        if rd % 4 == 0 or rd == rounds - 1 or gain > 1e-6 or dt_lp > 10.0:
            ref_s = f" vs_ref={(ref_E-res2.fun)/I:+.2e}" if ref_E is not None else ""
            # Count max multiplicity in active basis
            from collections import Counter
            mxm = max(max(Counter(cols_b[i]).values()) for i in act)
            print(f"  [{tag} rd {rd:2d}{mode}] E={res2.fun:.6f} lam={(D-res2.fun)/I:.12f} dlam={gain:+.2e}{ref_s} min_rc={min_rc:+.4f} add={added:4d} nnz={nnz:4d} mxm={mxm:2d} cols={len(cols_b):5d} pr={dt_pr:.1f}s lp={dt_lp:.1f}s t={time.time()-t0:.1f}s", flush=True)
        if gain < 1e-8 and not spiky:
            stag += 1
            if stag >= 8:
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

    if os.environ.get("HIGHS_CROSSOVER", "on") == "off" and int(np.sum(x_cur > 1e-10)) > int(1.15 * B):
        print(f"  [{tag}] final sparse cleanup ({int(np.sum(x_cur > 1e-10))} -> basic via highs-ds/ipm+xc)", flush=True)
        prev_xc = os.environ.get("HIGHS_CROSSOVER", "on")
        os.environ["HIGHS_CROSSOVER"] = "on"
        try:
            rf = KR.solve_lp_opt(B, N, cols_b, cols_E, method="highs-ipm", time_limit=time_limit, tol=1e-6)
            if rf.success and rf.x is not None:
                x_cur = rf.x.copy(); best_E = min(best_E, rf.fun)
        finally:
            os.environ["HIGHS_CROSSOVER"] = prev_xc
    wp = np.where(x_cur > 1e-10)[0]
    if len(wp) == 0:
        wp = np.where(x_cur > 0)[0]
    w_act = x_cur[wp] / np.sum(x_cur[wp])
    return w_act, [cols_b[i] for i in wp], [cols_d[i] for i in wp], (D - best_E) / I, D, best_E, I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_lo", required=True)
    ap.add_argument("--R_from_json", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_mult", type=int, default=12)
    ap.add_argument("--wall_min", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=28001)
    ap.add_argument("--pool_npz", default="", help="Comma-separated glob/paths of .npz checkpoints to pool")
    ap.add_argument("--pool_lo", default="", help="Comma-separated glob/paths of lo_opt .txt files to pool")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    N, M, K_full, _, ref_bins, ref_dirs = K3.load_lo(args.ref_lo)
    R_full = load_R_from_json(args.R_from_json, N, K_full)
    print(f"Loaded R(t) from {args.R_from_json} (R1={R_full[1]:.3e}, 1-R[-2]={1-R_full[-2]:.3e})", flush=True)

    # Seed pool at B=240: ref_lo plus any user-supplied --pool_npz / --pool_lo files.
    B = 240
    col_d = {}
    n_ref = add_lo_to_pool(col_d, args.ref_lo, B)
    n_npz = 0
    for pat in args.pool_npz.split(","):
        pat = pat.strip()
        if not pat:
            continue
        for npzp in sorted(glob.glob(pat)):
            n_npz += add_npz_to_pool(col_d, npzp, B)
    n_lo = 0
    for pat in args.pool_lo.split(","):
        pat = pat.strip()
        if not pat:
            continue
        for lp in sorted(glob.glob(pat)):
            n_lo += add_lo_to_pool(col_d, lp, B)
    print(f"Multi-basin pool B=240: ref={n_ref} npz={n_npz} lo={n_lo} -> total={len(col_d)}", flush=True)

    # Reference E at each B (v20d projected onto R_full)
    scales_cfg = [
        (240,  80, 8192, 400, "highs-ds",  2.5),
        (480,  55, 8192, 480, "highs-ds",  4.0),
        (960,  16, 8192, 800, "highs-ipm", 5.5),
        (1920, 10, 8192, 1200, "highs-ipm", 8.0),
    ]
    w_act = None; cols_b = list(col_d.keys()); cols_d = [col_d[c] for c in cols_b]
    for si, (B_tgt, rds, trs, madd, meth, smin) in enumerate(scales_cfg):
        if si > 0:
            B, R, rm, cols_b, cols_d, _ = K3.refine_2x_smart(
                N, R_full, B, cols_b, cols_d, ref_bins, ref_dirs, K_full
            )
            # Also merge any user-supplied --pool_npz files whose B is divisible by current B.
            cd_m = {c: d for c, d in zip(cols_b, cols_d)}
            for pat in args.pool_npz.split(","):
                pat = pat.strip()
                if not pat:
                    continue
                for npzp in sorted(glob.glob(pat)):
                    add_npz_to_pool(cd_m, npzp, B)
            cols_b = list(cd_m.keys()); cols_d = [cd_m[c] for c in cols_b]
        else:
            R = R_full[::(K_full // B_tgt)].copy()
            rm = K3.compute_rm_avg(R_full, B_tgt)
        ref_map = K3.project_ref(ref_bins, ref_dirs, K_full, B_tgt)
        ref_E = float(np.mean(K3.eval_E_nq1(rm, np.array(list(ref_map.keys()), dtype=np.int32),
                                            np.array([ref_map[c] for c in ref_map.keys()], dtype=np.float64))))
        w_act, cols_b, cols_d, lam, D, E, I = run_stage_mm(
            N, B_tgt, R, rm, cols_b, cols_d, rds, trs, madd, args.max_mult,
            args.seed + 10000 * si, t0, f"B{B_tgt}", method=meth, stage_min=smin,
            wall_min=args.wall_min, ref_E=ref_E
        )
        np.savez(os.path.join(args.out_dir, f"kantN{N}_v4_B{B_tgt}.npz"),
                 N=N, B=B_tgt, R=R, rm_avg=rm, weights=w_act,
                 bins=np.array(cols_b, dtype=np.int32),
                 dirs=np.array(cols_d, dtype=np.float64), D=D, E=E, I=I, lam=lam)
        if B_tgt == 1920:
            KR.compile_hi(N, B_tgt, R, w_act, cols_b, cols_d,
                          os.path.join(args.out_dir, f"N{N}_v4_B{B_tgt}.json"),
                          max_dm=65536, note=f"OPB P35 N={N} Kantorovich v4 multi-basin mm={args.max_mult} (B={B_tgt})")


if __name__ == "__main__":
    main()
