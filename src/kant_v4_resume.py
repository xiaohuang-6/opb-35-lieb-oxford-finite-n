import os
#!/usr/bin/env python3
"""General Kantorovich LP v4 (max_mult<=64 Thomson shells + multi-basin + R-feedback!)
Supports:
  - Resuming directly from a saved kantN*_v4_B*.npz (e.g. N=60 B=1920 -> B=1920 or B=3840!)
  - Multi-scale start from one or more lo_opt .txt seeds (e.g. N=10 B=600->1200->2400->4800!)
"""
import argparse, glob, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kant_n60_ms_v3 as K3
import kant_resume_b as KR
import kant_v4_multibasin as K4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_lo", required=True)
    ap.add_argument("--extra_los", default="")
    ap.add_argument("--R_from_json", default="")
    ap.add_argument("--resume_npz", default="")
    ap.add_argument("--cold_start", action="store_true")
    ap.add_argument("--scales", default="1920")
    ap.add_argument("--rounds_list", default="10")
    ap.add_argument("--trials_list", default="16384")
    ap.add_argument("--max_add_list", default="1400")
    ap.add_argument("--stage_mins", default="12.0")
    ap.add_argument("--ipm_min_B", type=int, default=960)
    ap.add_argument("--max_mult", type=int, default=12)
    ap.add_argument("--max_dm", type=int, default=65536)
    ap.add_argument("--time_limit", type=float, default=480.0)
    ap.add_argument("--wall_min", type=float, default=14.0)
    ap.add_argument("--export_min_B", type=int, default=1920)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=29001)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    N, M, K_full, R_full, ref_bins, ref_dirs = K3.load_lo(args.ref_lo)
    if args.R_from_json and os.path.isfile(args.R_from_json):
        R_full = K4.load_R_from_json(args.R_from_json, N, K_full)
        print(f"Loaded R(t) from {args.R_from_json} (R1={R_full[1]:.3e}, 1-R[-2]={1-R_full[-2]:.3e})", flush=True)

    scales = [int(x) for x in args.scales.split(",")]
    rlist = [int(x) for x in args.rounds_list.split(",")]
    tlist = [int(x) for x in args.trials_list.split(",")]
    alist = [int(x) for x in args.max_add_list.split(",")]
    mlist = [float(x) for x in args.stage_mins.split(",")]

    B = scales[0]
    col_d = {}
    if args.cold_start:
        # Pure global cold start: generate 3*B stratified/shell-cluster Thomson configs with ZERO seed bias!
        R0 = R_full[::(K_full // B)].copy()
        rm0 = K3.compute_rm_avg(R_full, B)
        # Smooth physical dual guess phi(r) ~ c / r (repels core crowding)
        phi_g = 1.0 / np.maximum(rm0, 1e-3); phi_g = (phi_g - phi_g.mean()) * (0.2 if N <= 10 else 0.5)
        n_gen = max(600, min(3000, 3 * B))
        ob = np.zeros((n_gen, N), dtype=np.int32)
        od = np.zeros((n_gen, N, 3), dtype=np.float64)
        oE = np.zeros(n_gen, dtype=np.float64)
        orc = np.zeros(n_gen, dtype=np.float64)
        empty_i = np.zeros((1, N), dtype=np.int32); empty_d = np.zeros((1, N, 3), dtype=np.float64)
        K4._LIB4.price_columns_mm(N, B, rm0, phi_g, 0, empty_i, empty_d,
                                  n_gen, 24, 100, args.max_mult, args.seed, ob, od, oE, orc)
        for t in range(n_gen):
            tt = tuple(int(x) for x in ob[t])
            if tt not in col_d: col_d[tt] = od[t].copy()
        # Guarantee LP0 feasibility with zero seed bias: add B/N disjoint random-dir partitions!
        rng_c = np.random.default_rng(args.seed + 7)
        perm_b = rng_c.permutation(B)
        for j0 in range(0, B, N):
            chunk = tuple(sorted(int(x) for x in perm_b[j0:j0+N]))
            if len(chunk) == N and chunk not in col_d:
                dv = rng_c.normal(size=(N, 3)); dv /= np.linalg.norm(dv, axis=1, keepdims=True)
                col_d[chunk] = dv
        print(f"COLD START N={N} B={B} mm={args.max_mult}: generated {len(col_d)} unique Thomson-shell cols", flush=True)
    else:
        if args.resume_npz:
            for npzp in args.resume_npz.split(","):
                npzp = npzp.strip()
                if npzp and os.path.isfile(npzp):
                    n_res = K4.add_npz_to_pool(col_d, npzp, B)
                    print(f"Resumed {n_res} cols from {npzp} at B={B}", flush=True)
        K4.add_lo_to_pool(col_d, args.ref_lo, B)
        for pat in args.extra_los.split(","):
            pat = pat.strip()
            if not pat: continue
            for p in sorted(glob.glob(pat)):
                K4.add_lo_to_pool(col_d, p, B)
    cols_b = list(col_d.keys()); cols_d = [col_d[c] for c in cols_b]
    print(f"Initial pool N={N} B={B} mm={args.max_mult}: {len(cols_b)} cols", flush=True)

    for si, B_tgt in enumerate(scales):
        if si > 0:
            assert B_tgt == 2 * B
            B, R, rm, cols_b, cols_d, _ = K3.refine_2x_smart(
                N, R_full, B, cols_b, cols_d, ref_bins, ref_dirs, K_full
            )
            cd_m = {c: d for c, d in zip(cols_b, cols_d)}
            for pat in args.extra_los.split(","):
                pat = pat.strip()
                if not pat: continue
                for p in sorted(glob.glob(pat)):
                    K4.add_lo_to_pool(cd_m, p, B)
            cols_b = list(cd_m.keys()); cols_d = [cd_m[c] for c in cols_b]
        else:
            R = R_full[::(K_full // B_tgt)].copy()
            rm = K3.compute_rm_avg(R_full, B_tgt)
        ref_map = K3.project_ref(ref_bins, ref_dirs, K_full, B_tgt)
        ref_E = float(np.mean(K3.eval_E_nq1(rm, np.array(list(ref_map.keys()), dtype=np.int32),
                                            np.array([ref_map[c] for c in ref_map.keys()], dtype=np.float64))))
        rds = rlist[si] if si < len(rlist) else rlist[-1]
        trs = tlist[si] if si < len(tlist) else tlist[-1]
        madd = alist[si] if si < len(alist) else alist[-1]
        smin = mlist[si] if si < len(mlist) else mlist[-1]
        meth = "highs-ipm" if B_tgt >= args.ipm_min_B else "highs-ds"
        w_act, cols_b, cols_d, lam, D, E, I = K4.run_stage_mm(
            N, B_tgt, R, rm, cols_b, cols_d, rds, trs, madd, args.max_mult,
            args.seed + 10000 * si, t0, f"N{N}_B{B_tgt}", method=meth, stage_min=smin,
            wall_min=args.wall_min, time_limit=args.time_limit, ref_E=ref_E
        )
        np.savez(os.path.join(args.out_dir, f"kantN{N}_v4_B{B_tgt}.npz"),
                 N=N, B=B_tgt, R=R, rm_avg=rm, weights=w_act,
                 bins=np.array(cols_b, dtype=np.int32),
                 dirs=np.array(cols_d, dtype=np.float64), D=D, E=E, I=I, lam=lam)
        if B_tgt >= args.export_min_B or si == len(scales) - 1:
            KR.compile_hi(N, B_tgt, R, w_act, cols_b, cols_d,
                          os.path.join(args.out_dir, f"N{N}_v4_B{B_tgt}.json"),
                          max_dm=args.max_dm, note=f"OPB P35 N={N} Kantorovich v4 mm={args.max_mult} (B={B_tgt})", rm=rm)


if __name__ == "__main__":
    main()
