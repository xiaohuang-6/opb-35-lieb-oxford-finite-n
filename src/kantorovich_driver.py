#!/usr/bin/env python3
"""BLAZING-FAST Exact Multi-Marginal Kantorovich Column Generation + Joint R(t)
Optimizer + Exact check.py Compiler (with arbitrary non-uniform bins & |v| <= 64!).

Uses libkant.so (C++17/OpenMP) for pricing, global Coulomb angle optimization, and
exact L-BFGS R optimization, and scipy HiGHS for exact sparse multi-marginal LP!

Supports:
  - Non-uniform integer-weighted radial bins W_b (clustered near t=0 and t=N to
    resolve the t^(1/3) and (N-t)^(1/4) singularities directly!)
  - Arbitrary non-Monge fractional mixtures (exact integer tiling via D_int!)
  - Arbitrary multi-occupancy n_{l,b} >= 2 (exact speed |v| = m, optional counter-moving
    +m / -m!)
  - Optional sub-piece splitting of large-weight or high-multiplicity pieces (sub_f >= 1)
  - Exact GL4 direction polish on the compiled pieces!
  - Direct verification via unmodified official tests/check.py!
"""
import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

C_I = (4.0 * math.pi) ** (-1.0 / 3.0)

# Load libkant.so
_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libkant.so")
_LIB = ctypes.CDLL(_LIB_PATH)
_DP = ctypes.POINTER(ctypes.c_double)
_IP = ctypes.POINTER(ctypes.c_int32)

_LIB.eval_cols.argtypes = [ctypes.c_int, ctypes.c_int, _DP, _IP, _DP, _DP,
                           ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
_LIB.price_cols.argtypes = [ctypes.c_int, ctypes.c_int, _DP, _DP,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            _IP, _DP, _DP, ctypes.c_uint64, ctypes.c_int]
_LIB.optimize_R_for_lp.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _DP, _DP,
                                   _IP, _DP, _DP, ctypes.c_int, ctypes.c_double]
_LIB.optimize_R_for_lp.restype = ctypes.c_double
_LIB.polish_pieces_gl4.argtypes = [ctypes.c_int, ctypes.c_int, _DP, _DP, _DP,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]


def eval_DI(R, T):
    D = 0.0
    I = 0.0
    rc = np.cbrt(R)
    for k in range(len(T) - 1):
        dt = T[k + 1] - T[k]
        if dt <= 0:
            continue
        a, b = float(R[k]), float(R[k + 1])
        d = b - a
        sig = dt / d
        I += 3.0 * C_I * (sig ** (4.0 / 3.0)) * float(rc[k + 1] - rc[k])
        if a == 0.0:
            D += sig * dt
        else:
            rat = d / a
            if abs(rat) < 1e-4:
                x = rat
                s0 = 1.0 - x/2 + x*x/3 - x**3/4 + x**4/5
                s1 = 0.5 - x/3 + x*x/4 - x**3/5 + x**4/6
                D += dt / a * (float(T[k]) * s0 + dt * s1)
            else:
                D += sig * ((float(T[k]) - sig * a) * math.log1p(rat) + dt)
    return D, I


def make_adaptive_bins(N, B_core, B_left=0, B_right=0, q_base=1):
    """Build exact integer bin widths W_int[0..B-1] summing to N * Q_bin (uniform core +
    optional fine bins in [0, 1] and [N-1, N]!).
    Note: for simple uniform bins, B_left=0, B_right=0, B_core=N*M_bins, W_int=[1,...,1].
    Wait: for general non-uniform bins where all widths are exact positive integers:
      Use Q_bin = 1000 * M_bins (or similar) so near 0 we can cluster w ~ s^3 and near N
      cluster w ~ s^4!
    Actually, simpler & exact: make M_bins base chunks on [0, N] with B_core = N * M_bins,
    and subdivide the FIRST chunk(s) into sub-bins summing to the chunk width, and the
    LAST chunk(s) into sub-bins summing to the chunk width — using exact integer sub-weights!
    """
    assert B_core % N == 0
    M_bins = B_core // N
    if B_left == 0 and B_right == 0:
        W_int = np.ones(B_core, dtype=np.int64) * q_base
        Q_bin = M_bins * q_base
        T_int = np.zeros(B_core + 1, dtype=np.int64)
        T_int[1:] = np.cumsum(W_int)
        return Q_bin, T_int, W_int
    # Cluster B_left bins in [0, span_L] and B_right bins in [N-span_R, N]
    # Keep unit sum = Q_bin, total sum = N * Q_bin!
    # Cluster B_left/B_right bins with smooth power law; scale Q_bin safely below 2^40!
    q_scale = 2000 if B_core >= 800 else 10000
    Q_bin = max(q_base, q_scale) * M_bins
    NQ = N * Q_bin
    # Smooth monotone knot distribution t(s) on [0, N] with genuine clustering at BOTH ends!
    # Using f_lin=0.10 keeps interior well-resolved while shrinking endpoint dt dramatically:
    # near t=0, t ~ s^3 (R ~ s!); near t=N, N-t ~ (1-s)^4 (Rmax-R ~ 1-s!).
    B = B_core + B_left + B_right
    s = np.linspace(0.0, 1.0, B + 1)
    a = 3.0 if B_left > 0 else 1.0
    b = 4.0 if B_right > 0 else 1.0
    f_lin = 0.10
    f_pow = 1.0 - f_lin
    g_pow = (s ** a) / (s ** a + (1.0 - s) ** b)
    t_f = N * (f_lin * s + f_pow * g_pow)
    T_int = np.round(t_f * Q_bin).astype(np.int64)
    T_int[0] = 0
    T_int[-1] = NQ
    for k in range(1, B):
        if T_int[k] <= T_int[k - 1]:
            T_int[k] = T_int[k - 1] + 1
    for k in range(B - 1, 0, -1):
        if T_int[k] >= T_int[k + 1]:
            T_int[k] = T_int[k + 1] - 1
    W_int = np.diff(T_int)
    return Q_bin, T_int, W_int


def init_R_from_rho(T_f, N, kind="sqrtr_exp", r_core=0.0):
    rg = np.linspace(0.0, 1.0 if kind == "compact" else 40.0, 200001)
    if kind == "sqrtr_exp":
        rho = np.sqrt(rg) * np.exp(-rg)
    elif kind == "r_exp":
        rho = rg * np.exp(-rg)
    elif kind == "compact":
        rho = (rg ** 0.3) * ((1.0 - rg) ** 3)
    elif kind == "gauss":
        rho = np.exp(-rg * rg * 16.0)
    else:
        rho = np.sqrt(rg) * np.exp(-rg)
    w = 4.0 * math.pi * rg * rg * rho
    cum = np.zeros_like(rg)
    cum[1:] = np.cumsum(0.5 * (w[:-1] + w[1:]) * np.diff(rg))
    cum *= N / cum[-1]
    R = np.interp(T_f, cum, rg)
    R /= R[-1]
    if r_core > 0.0:
        R = r_core + (1.0 - r_core) * R
    else:
        R[0] = 0.0
    R[-1] = 1.0
    for k in range(len(R) - 1):
        if R[k + 1] <= R[k]:
            R[k + 1] = math.nextafter(R[k], math.inf)
    return np.ascontiguousarray(R, dtype=np.float64)


def round_general_lp_exact(supp, W_int, Q_bin, N, D_mult=64):
    """Exact rounding for ARBITRARY integer bin widths W_int (sum W_int = N * Q_bin)!
    Scales Q = D_mult * Q_bin, target demand per bin = target[b] = D_mult * W_int[b].
    Note: sum_b target[b] = N * Q, and for column l with integer duration a_l:
      sum_l a_l * n_{l,b} == target[b]  for all b = 0..B-1
      sum_l a_l == Q!
    """
    B = len(W_int)
    Q = int(D_mult) * int(Q_bin)
    target = D_mult * W_int.astype(np.int64)
    assert int(np.sum(target)) == N * Q

    cols = [tuple(int(x) for x in c) for _, c, _ in supp]
    ps = np.array([float(p) for p, _, _ in supp], dtype=np.float64)
    # Check sum(ps) == 1
    ps /= np.sum(ps)
    a = np.floor(ps * Q).astype(np.int64)
    rem = target.copy()
    for j, c in enumerate(cols):
        if a[j] > 0:
            for b in c:
                rem[b] -= a[j]
    assert np.all(rem >= 0), f"Negative rem: {rem.min()}"

    # Phase 1: increment existing columns that fit!
    frac = ps * Q - a
    order = np.argsort(-frac)
    changed = True
    while changed and np.sum(rem) > 0:
        changed = False
        for j in order:
            cnt = Counter(cols[j])
            if all(rem[b] >= m for b, m in cnt.items()):
                # Add max possible copies (Wait: 1 at a time prioritizes largest frac first)
                a[j] += 1
                for b, m in cnt.items():
                    rem[b] -= m
                changed = True

    # Phase 2: pack remaining demands into evenly-spread columns (multiplicity <= N <= 60 <= 64!)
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

    merged = {}
    for c, aj in zip(cols, a):
        if aj > 0:
            merged[c] = merged.get(c, 0) + int(aj)
    for c, aj in extra.items():
        merged[c] = merged.get(c, 0) + int(aj)

    items = sorted(merged.items(), key=lambda x: x[0])
    assert sum(aj for _, aj in items) == Q
    chk = np.zeros(B, dtype=np.int64)
    for c, aj in items:
        for b in c:
            chk[b] += aj
    assert np.array_equal(chk, target), "Rounding coverage mismatch!"
    return Q, target, items


def run_kant_solver(N, B_core, B_left, B_right, n_outer=8, n_cg=30, n_trials=2048,
                    cd_sweeps=4, ang_steps=80, restarts=6, kicks=10,
                    n_threads=16, D_mult=64, sub_max_frac=0.0, rho_kind="sqrtr_exp",
                    r_core=0.0, r_iters=160, out_json=None, out_state=None,
                    rmax=10.0, run_check=False, seed=42, max_pieces=19500,
                    warm_R_path=None, warm_lo_path=None, ep_refine=False):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    warm_lo_cols = None
    warm_lo_dirs = None
    if warm_lo_path and os.path.isfile(warm_lo_path):
        toks = open(warm_lo_path).read().split()
        it = iter(toks)
        N_lo = int(next(it)); M_lo = int(next(it)); K_lo = int(next(it))
        assert N_lo == N and K_lo == N * M_lo
        R_lo = np.array([float(next(it)) for _ in range(K_lo + 1)], dtype=np.float64)
        R_lo /= R_lo[-1]
        warm_lo_cols = []
        warm_lo_dirs = []
        for k in range(M_lo):
            br, dr = [], []
            for i in range(N):
                br.append(int(next(it))); next(it)
                vx, vy, vz = float(next(it)), float(next(it)), float(next(it))
                nm = math.sqrt(vx*vx + vy*vy + vz*vz) or 1.0
                dr.append([vx/nm, vy/nm, vz/nm])
            ord_i = np.argsort(br)
            warm_lo_cols.append(tuple(br[i] for i in ord_i))
            warm_lo_dirs.append(np.array([dr[i] for i in ord_i], dtype=np.float64))
        B = K_lo
        B_core, B_left, B_right = K_lo, 0, 0
        Q_bin = M_lo
        W_int = np.ones(B, dtype=np.int64)
        T_int_base = np.arange(B + 1, dtype=np.int64)
        T_f = np.ascontiguousarray(T_int_base.astype(np.float64) / float(Q_bin))
        w_rhs = W_int.astype(np.float64) / float(Q_bin)
        R = np.ascontiguousarray(R_lo, dtype=np.float64)
        if r_core > 0.0:
            R = np.maximum(R, r_core)
        else:
            R[0] = 0.0
        R[-1] = 1.0
        for k in range(len(R) - 1):
            if R[k + 1] <= R[k]:
                R[k + 1] = math.nextafter(R[k], math.inf)
        print(f"=== KANTOROVICH HYBRID FROM lo_opt ({warm_lo_path}): N={N}, M_lo={M_lo}, B={B}, threads={n_threads} ===", flush=True)
    else:
        Q_bin, T_int_base, W_int = make_adaptive_bins(N, B_core, B_left, B_right, q_base=1)
        B = len(W_int)
        T_f = np.ascontiguousarray(T_int_base.astype(np.float64) / float(Q_bin))
        w_rhs = W_int.astype(np.float64) / float(Q_bin)  # sum = N!
        if warm_R_path and os.path.isfile(warm_R_path):
            wd = np.load(warm_R_path)
            wT = wd["T_int"].astype(np.float64) / float(wd["Q_bin"])
            wR = wd["R"].astype(np.float64)
            R = np.interp(T_f, wT, wR)
            R /= R[-1]
            if r_core > 0.0:
                R = np.maximum(R, r_core)
            else:
                R[0] = 0.0
            R[-1] = 1.0
            for k in range(len(R) - 1):
                if R[k + 1] <= R[k]:
                    R[k + 1] = math.nextafter(R[k], math.inf)
            R = np.ascontiguousarray(R, dtype=np.float64)
            print(f"Warm-started R from {warm_R_path} (lam_prev={float(wd['lam']):.10f})", flush=True)
        else:
            R = init_R_from_rho(T_f, N, rho_kind, r_core=r_core)
        print(f"=== KANTOROVICH LP+R: N={N}, B={B} (core={B_core}, L={B_left}, R={B_right}), "
              f"threads={n_threads}, r_core={r_core}, rho={rho_kind} ===", flush=True)

    # Column pool: dict col_tuple -> (energy, dirs_flat[N*3])
    pool_cols = []
    pool_set = set()
    pool_dirs = []
    pool_en = []

    def add_and_eval(new_cols, eval_restarts=None, eval_kicks=None):
        uniq = []
        for c in new_cols:
            k = tuple(sorted(int(x) for x in c))
            if k not in pool_set:
                pool_set.add(k)
                uniq.append(k)
        if not uniq:
            return 0
        arr_c = np.ascontiguousarray(uniq, dtype=np.int32)
        arr_d = np.zeros((len(uniq), N, 3), dtype=np.float64)
        arr_e = np.zeros(len(uniq), dtype=np.float64)
        rm = np.ascontiguousarray(0.5 * (R[:-1] + R[1:]))
        _LIB.eval_cols(N, len(uniq), rm.ctypes.data_as(_DP), arr_c.ctypes.data_as(_IP),
                       arr_d.ctypes.data_as(_DP), arr_e.ctypes.data_as(_DP),
                       0, eval_restarts or restarts, eval_kicks or kicks, ang_steps + 40,
                       int(rng.integers(1, 2**60)))
        for j, k in enumerate(uniq):
            pool_cols.append(k)
            pool_dirs.append(arr_d[j].copy())
            pool_en.append(float(arr_e[j]))
        return len(uniq)

    if warm_lo_cols is not None:
        # Directly seed exact feasible permutation from lo_opt (ZERO pure fallback columns needed!)
        arr_c = np.ascontiguousarray(warm_lo_cols, dtype=np.int32)
        arr_d = np.ascontiguousarray(warm_lo_dirs, dtype=np.float64)
        arr_e = np.zeros(len(warm_lo_cols), dtype=np.float64)
        rm = np.ascontiguousarray(0.5 * (R[:-1] + R[1:]))
        _LIB.eval_cols(N, len(warm_lo_cols), rm.ctypes.data_as(_DP), arr_c.ctypes.data_as(_IP),
                       arr_d.ctypes.data_as(_DP), arr_e.ctypes.data_as(_DP),
                       1, 1, 2, ang_steps + 20, int(rng.integers(1, 2**60)))
        for j, k in enumerate(warm_lo_cols):
            if k not in pool_set:
                pool_set.add(k)
                pool_cols.append(k)
                pool_dirs.append(arr_d[j].copy())
                pool_en.append(float(arr_e[j]))
        print(f"Seeded {len(pool_cols)} feasible columns directly from lo_opt!", flush=True)
    else:
        # Seed pool with guaranteed feasible partitions covering ALL B bins!
        # Also add single-bin pure columns (with multiplicity N)? No, N<=60 <= 64 so pure single-bin cols ARE always feasible!
        pure_cols = [(b,) * N for b in range(B)]
        add_and_eval(pure_cols, eval_restarts=2, eval_kicks=4)
        # Seed with spread SGS-like columns covering quantiles roughly evenly
        spread_seeds = []
        for k_s in range(max(40, B // N)):
            u = (k_s + 0.5) / max(40, B // N)
            c1 = []
            c2 = []
            for i in range(N):
                t1 = i + u
                t2 = i + (1.0 - u if i % 2 == 1 else u)
                c1.append(int(np.clip(np.searchsorted(T_f, t1, side='right') - 1, 0, B - 1)))
                c2.append(int(np.clip(np.searchsorted(T_f, t2, side='right') - 1, 0, B - 1)))
            spread_seeds.append(c1)
            spread_seeds.append(c2)
        add_and_eval(spread_seeds, eval_restarts=4, eval_kicks=6)

    # Allocate pricing buffers
    p_cols = np.zeros((n_trials, N), dtype=np.int32)
    p_en = np.zeros(n_trials, dtype=np.float64)
    p_rc = np.zeros(n_trials, dtype=np.float64)

    best_lam = -1e9
    supp = None
    last_duals = None

    for outer in range(n_outer):
        # Re-evaluate all columns in pool on updated R!
        if outer > 0:
            rm = np.ascontiguousarray(0.5 * (R[:-1] + R[1:]))
            arr_c = np.ascontiguousarray(pool_cols, dtype=np.int32)
            arr_d = np.ascontiguousarray(pool_dirs, dtype=np.float64)
            arr_e = np.zeros(len(pool_cols), dtype=np.float64)
            _LIB.eval_cols(N, len(pool_cols), rm.ctypes.data_as(_DP), arr_c.ctypes.data_as(_IP),
                           arr_d.ctypes.data_as(_DP), arr_e.ctypes.data_as(_DP),
                           1, 1 if outer < n_outer - 1 else 3, 2 if outer < n_outer - 1 else 8,
                           ang_steps + 20, int(rng.integers(1, 2**60)))
            for j in range(len(pool_cols)):
                pool_en[j] = float(arr_e[j])
                pool_dirs[j] = arr_d[j].copy()

        D, I = eval_DI(R, T_f)
        rm = np.ascontiguousarray(0.5 * (R[:-1] + R[1:]))
        cg_iters_cur = n_cg if (outer == 0 or outer == n_outer - 1) else max(8, n_cg // 2)
        for cg in range(cg_iters_cur):
            L = len(pool_cols)
            c_obj = np.array(pool_en, dtype=np.float64)
            rows = []
            cidx = []
            vals = []
            for j, col in enumerate(pool_cols):
                for b in col:
                    rows.append(b)
                    cidx.append(j)
                    vals.append(1.0)
            A = csc_matrix((vals, (rows, cidx)), shape=(B, L))
            res = linprog(c_obj, A_eq=A, b_eq=w_rhs, bounds=(0, None), method='highs')
            if not res.success:
                raise RuntimeError(f"HiGHS failed: {res.message}")
            E_lp = float(res.fun)
            lam_lp = (D - E_lp) / I
            duals = np.ascontiguousarray(res.eqlin.marginals, dtype=np.float64)
            # Verify dual sign convention: c_j - sum duals[b] >= 0!
            test_rc = c_obj - np.sum(duals[np.array(pool_cols, dtype=np.int32)], axis=1)
            if np.min(test_rc) < -1e-5:
                duals = -duals
            last_duals = duals

            # C++/OpenMP parallel pricing!
            _LIB.price_cols(N, B, rm.ctypes.data_as(_DP), duals.ctypes.data_as(_DP),
                            n_trials, cd_sweeps, ang_steps,
                            p_cols.ctypes.data_as(_IP), p_en.ctypes.data_as(_DP), p_rc.ctypes.data_as(_DP),
                            int(rng.integers(1, 2**60)), n_threads)
            # Collect top unique negative-rc columns!
            order = np.argsort(p_rc)
            cands = []
            seen_c = set()
            min_rc = float(p_rc[order[0]])
            max_add = min(200, max(60, B // 2))
            for idx in order:
                if p_rc[idx] >= -1e-7:
                    break
                k = tuple(int(x) for x in p_cols[idx])
                if k in pool_set or k in seen_c:
                    continue
                seen_c.add(k)
                cands.append(k)
                if len(cands) >= max_add:
                    break
            n_add = add_and_eval(cands)
            p = res.x
            act = np.where(p > 1e-10)[0]
            dup = sum(1 for j in act if len(set(pool_cols[j])) < N)
            if cg < 3 or cg % 5 == 0 or n_add == 0:
                print(f"  [o{outer:2d} cg{cg:2d}] L={L:5d} act={len(act):4d} dup={dup:4d} "
                      f"lam={lam_lp:.10f} min_rc={min_rc:+.2e} add={n_add:3d} t={time.time()-t0:.1f}s", flush=True)
            if n_add == 0:
                break

        # Prune useless dead columns if pool got huge (keep all active + last 2000!)
        p = res.x
        act = np.where(p > 1e-11)[0]
        supp = [(float(p[j]), pool_cols[j], pool_en[j], pool_dirs[j]) for j in act]

        if outer < n_outer - 1 and r_iters > 0:
            # Optimize R[0..B] via C++ exact L-BFGS on the active LP basis!
            act_cols = np.ascontiguousarray([s[1] for s in supp], dtype=np.int32)
            act_p = np.ascontiguousarray([s[0] for s in supp], dtype=np.float64)
            act_d = np.ascontiguousarray([s[3] for s in supp], dtype=np.float64)
            lam_r = _LIB.optimize_R_for_lp(N, B, len(supp), T_f.ctypes.data_as(_DP),
                                           R.ctypes.data_as(_DP), act_cols.ctypes.data_as(_IP),
                                           act_p.ctypes.data_as(_DP), act_d.ctypes.data_as(_DP),
                                           r_iters, r_core)
            print(f"  [o{outer:2d} R-opt] lam={lam_r:.10f} (R1={R[1]:.3e}, 1-R[-2]={1-R[-2]:.3e}) t={time.time()-t0:.1f}s", flush=True)
            best_lam = max(best_lam, lam_r)
            if out_state:
                os.makedirs(os.path.dirname(os.path.abspath(out_state)), exist_ok=True)
                np.savez(out_state, N=N, B=B, Q_bin=Q_bin, T_int=T_int_base, W_int=W_int, R=R,
                         cols=act_cols, probs=act_p, dirs=act_d, lam=lam_r)
        else:
            best_lam = max(best_lam, lam_lp)

        # Periodically prune very old inactive columns so eval_cols stays blazingly fast
        if len(pool_cols) > max(4000, 8 * B):
            keep = set(int(j) for j in act)
            # Also keep top 2000 by lowest reduced cost
            rc_all = np.array(pool_en) - np.sum(last_duals[np.array(pool_cols, dtype=np.int32)], axis=1)
            for j in np.argsort(rc_all)[:max(2000, 4 * B)]:
                keep.add(int(j))
            keep_l = sorted(keep)
            pool_cols = [pool_cols[j] for j in keep_l]
            pool_dirs = [pool_dirs[j] for j in keep_l]
            pool_en = [pool_en[j] for j in keep_l]
            pool_set = set(pool_cols)

    # Save raw LP state if requested
    if out_state:
        os.makedirs(os.path.dirname(os.path.abspath(out_state)), exist_ok=True)
        np.savez(out_state, N=N, B=B, Q_bin=Q_bin, T_int=T_int_base, W_int=W_int, R=R,
                 cols=np.array([s[1] for s in supp], dtype=np.int32),
                 probs=np.array([s[0] for s in supp], dtype=np.float64),
                 dirs=np.array([s[3] for s in supp], dtype=np.float64),
                 lam=best_lam)
        print(f"Saved LP state to {out_state}", flush=True)

    # Compile to exact check.py JSON with exact integer tiling + GL4 polish!
    if out_json:
        supp_simple = [(s[0], s[1], s[2]) for s in supp]
        Q, target, items = round_general_lp_exact(supp_simple, W_int, Q_bin, N, D_mult=D_mult)
        # Note: if Q > 2^40, reduce D_mult!
        assert Q <= 2 ** 40, f"Q={Q} > 2^40"
        L_p = len(items)
        print(f"Rounding complete: Q={Q}, L_pieces={L_p}, pair_intervals={L_p * N * (N-1) // 2}", flush=True)
        assert L_p <= 20000 and L_p * N <= 240000

        # Build exact T_new = [0, target[0], target[0]+target[1], ..., N*Q]
        T_new = [0]
        for tg in target:
            T_new.append(T_new[-1] + int(tg))
        assert T_new[-1] == N * Q
        cur = [T_new[b] for b in range(B)]

        # Map column tuple -> warm-start dirs from supp
        dir_map = {s[1]: s[3] for s in supp}
        U = [0]
        starts = []
        speeds = []
        r0_all = np.empty((L_p, N), dtype=np.float64)
        r1_all = np.empty((L_p, N), dtype=np.float64)
        dirs_arr = np.zeros((L_p, N, 3), dtype=np.float64)

        for l, (col, a_l) in enumerate(items):
            U.append(U[-1] + a_l)
            cnt = Counter(col)
            st_row = []
            sp_row = []
            # Track counter-moving sign toggle for repeated bins (improves Jensen convexity!)
            seen_m = {}
            for i, b in enumerate(col):
                m = cnt[b]
                assert 1 <= m <= 64
                if m == 1:
                    # Single electron on [cur[b], cur[b] + a_l]
                    st_row.append(cur[b])
                    sp_row.append(1)
                    f0 = (cur[b] - T_new[b]) / float(target[b])
                    f1 = (cur[b] + a_l - T_new[b]) / float(target[b])
                else:
                    # Counter-moving pair/group inside [cur[b], cur[b] + m*a_l]!
                    idx_m = seen_m.get(b, 0)
                    seen_m[b] = idx_m + 1
                    if idx_m % 2 == 0:
                        st_row.append(cur[b])
                        sp_row.append(m)
                        f0 = (cur[b] - T_new[b]) / float(target[b])
                        f1 = (cur[b] + m * a_l - T_new[b]) / float(target[b])
                    else:
                        st_row.append(cur[b] + m * a_l)
                        sp_row.append(-m)
                        f0 = (cur[b] + m * a_l - T_new[b]) / float(target[b])
                        f1 = (cur[b] - T_new[b]) / float(target[b])
                r0_all[l, i] = (1.0 - f0) * R[b] + f0 * R[b + 1]
                r1_all[l, i] = (1.0 - f1) * R[b] + f1 * R[b + 1]
            for b, m in cnt.items():
                cur[b] += m * a_l
            starts.append(st_row)
            speeds.append(sp_row)
            if col in dir_map:
                dirs_arr[l] = dir_map[col]
            else:
                dirs_arr[l] = rng.normal(size=(N, 3))
                dirs_arr[l] /= np.linalg.norm(dirs_arr[l], axis=1, keepdims=True)

        for b in range(B):
            assert cur[b] == T_new[b + 1]
        assert U[-1] == Q

        # Optional check: split any piece with huge radial span (> 0.015 * R_max) into 2 sub-pieces!
        # Wait: ensure exact integer subdivision of a_l (only if a_l >= 2 and room in piece/pair limits)
        pair_cap = 11_000_000 // max(1, N * (N - 1) // 2)
        piece_cap = min(max_pieces, 235000 // N, pair_cap)
        if L_p * 2 <= piece_cap:
            new_U = [0]
            new_starts, new_speeds, new_r0, new_r1, new_dirs = [], [], [], [], []
            for l in range(L_p):
                du_l = U[l + 1] - U[l]
                span = float(np.max(np.abs(r1_all[l] - r0_all[l])))
                n_sp = 1
                if du_l >= 4 and span > 0.04:
                    n_sp = min(4, du_l // 2, 1 + int(span / 0.03))
                elif du_l >= 2 and span > 0.015:
                    n_sp = 2
                if len(new_starts) + n_sp + (L_p - l - 1) > piece_cap:
                    n_sp = 1
                if n_sp == 1:
                    new_U.append(new_U[-1] + du_l)
                    new_starts.append(starts[l])
                    new_speeds.append(speeds[l])
                    new_r0.append(r0_all[l].copy())
                    new_r1.append(r1_all[l].copy())
                    new_dirs.append(dirs_arr[l].copy())
                else:
                    # Split du_l into n_sp positive integers summing to du_l
                    base = du_l // n_sp
                    rem_d = du_l - base * n_sp
                    off = 0
                    for s_i in range(n_sp):
                        ds = base + (1 if s_i < rem_d else 0)
                        f0s = off / float(du_l)
                        f1s = (off + ds) / float(du_l)
                        new_U.append(new_U[-1] + ds)
                        new_starts.append([starts[l][i] + speeds[l][i] * off for i in range(N)])
                        new_speeds.append(list(speeds[l]))
                        new_r0.append((1.0 - f0s) * r0_all[l] + f0s * r1_all[l])
                        new_r1.append((1.0 - f1s) * r0_all[l] + f1s * r1_all[l])
                        new_dirs.append(dirs_arr[l].copy())
                        off += ds
            if len(new_starts) > L_p:
                print(f"Split wide pieces: {L_p} -> {len(new_starts)}", flush=True)
                U = new_U
                starts, speeds = new_starts, new_speeds
                r0_all = np.ascontiguousarray(new_r0, dtype=np.float64)
                r1_all = np.ascontiguousarray(new_r1, dtype=np.float64)
                dirs_arr = np.ascontiguousarray(new_dirs, dtype=np.float64)
                L_p = len(starts)

        # Polish directions with exact GL4 over every compiled piece!
        _LIB.polish_pieces_gl4(N, L_p, r0_all.ctypes.data_as(_DP), r1_all.ctypes.data_as(_DP),
                               dirs_arr.ctypes.data_as(_DP), max(4, restarts), max(6, kicks),
                               ang_steps + 60, int(rng.integers(1, 2**60)))

        # Rescale R cleanly to [0, rmax]
        sc = rmax / R[-1]
        R_out = [float(f"{r * sc:.15g}") for r in R]
        if R[0] == 0.0:
            R_out[0] = 0.0
        for k in range(len(R_out) - 1):
            if not R_out[k + 1] > R_out[k]:
                R_out[k + 1] = math.nextafter(R_out[k], math.inf)
        dirs_json = [[[round(float(x), 14) for x in v] for v in row] for row in dirs_arr]
        obj = {
            "N": N, "Q": int(Q), "T": T_new, "R": R_out, "U": U,
            "start": starts, "speed": speeds, "dirs": dirs_json,
            "note": f"Joint Kantorovich multi-marginal LP + R L-BFGS (N={N}, B={B}, L={L_p}, D_mult={D_mult}, non-Monge multi-speed)"
        }
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(obj, f, separators=(",", ":"))
        print(f"Wrote {out_json} ({os.path.getsize(out_json)/1024:.1f} KiB)", flush=True)

        if run_check:
            chk = os.environ.get("OPB_P35_CHECKER", "check.py")
            env = dict(os.environ)
            env["RSI_CHECK_PROCS"] = str(min(8, n_threads))
            rc = subprocess.run([sys.executable, "-I", chk, os.path.dirname(os.path.abspath(out_json))],
                                env=env, text=True, capture_output=True)
            print("=== OFFICIAL CHECKER ===", flush=True)
            print(rc.stdout, flush=True)
            if rc.stderr:
                print("STDERR:", rc.stderr, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--B_core", type=int, required=True)
    ap.add_argument("--B_left", type=int, default=0)
    ap.add_argument("--B_right", type=int, default=0)
    ap.add_argument("--outer", type=int, default=6)
    ap.add_argument("--cg", type=int, default=30)
    ap.add_argument("--trials", type=int, default=2048)
    ap.add_argument("--cd", type=int, default=4)
    ap.add_argument("--ang_steps", type=int, default=80)
    ap.add_argument("--restarts", type=int, default=6)
    ap.add_argument("--kicks", type=int, default=10)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--D_mult", type=int, default=64)
    ap.add_argument("--rho", default="sqrtr_exp")
    ap.add_argument("--r_core", type=float, default=0.0)
    ap.add_argument("--r_iters", type=int, default=160)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--out_state", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warm_R", default=None)
    ap.add_argument("--warm_lo", default=None)
    args = ap.parse_args()
    run_kant_solver(
        N=args.N, B_core=args.B_core, B_left=args.B_left, B_right=args.B_right,
        n_outer=args.outer, n_cg=args.cg, n_trials=args.trials, cd_sweeps=args.cd,
        ang_steps=args.ang_steps, restarts=args.restarts, kicks=args.kicks,
        n_threads=args.threads, D_mult=args.D_mult, rho_kind=args.rho,
        r_core=args.r_core, r_iters=args.r_iters, out_json=args.out_json,
        out_state=args.out_state, run_check=args.check, seed=args.seed,
        warm_R_path=args.warm_R, warm_lo_path=args.warm_lo,
    )
