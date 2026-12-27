import os
#!/usr/bin/env python3
"""Driver for adaptive_refine_v2 (multi-cycle alternating R <-> dirs joint optimizer)."""
import argparse, json, math, os, subprocess, sys, tempfile
import numpy as np

BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adaptive_refine_v2")


def build_adaptive_mesh(T_old_int, N, Q_new, q_fac, target_K=19995,
                        merge_keep_every=2, t_left=0.05, t_right=0.05,
                        n_left=2000, n_right=2500, p_left=3.0, p_right=3.0):
    NQ = N * Q_new
    T_s = [int(t) * q_fac for t in T_old_int]
    tL_int = int(round(t_left * Q_new))
    tR_int = NQ - int(round(t_right * Q_new))
    mid_knots = []
    idx_m = 0
    for t in T_s:
        if tL_int < t < tR_int:
            if idx_m % merge_keep_every == 0:
                mid_knots.append(t)
            idx_m += 1
    left_set = {0, tL_int}
    for j in range(1, n_left):
        v = int(round(tL_int * ((j / float(n_left)) ** p_left)))
        if 0 < v < tL_int:
            left_set.add(v)
    spanR = NQ - tR_int
    right_set = {tR_int, NQ}
    for j in range(1, n_right):
        v = NQ - int(round(spanR * ((j / float(n_right)) ** p_right)))
        if tR_int < v < NQ:
            right_set.add(v)
    T_new = sorted(left_set) + mid_knots + sorted(right_set)
    T_u = [T_new[0]]
    for t in T_new[1:]:
        if t > T_u[-1]:
            T_u.append(t)
    if len(T_u) - 1 > target_K:
        # Auto-thin mid_knots evenly instead of crashing!
        n_end = len(left_set) + len(right_set)
        budget = max(10, target_K + 1 - n_end)
        idx = np.linspace(0, len(mid_knots) - 1, budget).round().astype(int)
        mid_t = [mid_knots[i] for i in sorted(set(idx.tolist()))]
        T_new = sorted(left_set) + mid_t + sorted(right_set)
        T_u = [T_new[0]]
        for t in T_new[1:]:
            if t > T_u[-1]:
                T_u.append(t)
    return T_u


def run_adaptive(in_json, out_json, merge_every=2, t_left=0.05, t_right=0.05,
                 n_left=2000, n_right=2500, p_left=3.0, p_right=3.0,
                 max_iter=1800, m_hist=80, polish_steps=100, polish_restarts=3,
                 cycles=3, r_core=-1.0, q_fac=100000000, run_check=False):
    data = json.load(open(in_json))
    N = data["N"]; Q = data["Q"]; T = data["T"]; R = data["R"]
    U = data["U"]; S = data["start"]; V = data["speed"]; D_vec = data["dirs"]
    M = len(U) - 1
    max_qfac = (2 ** 39) // Q
    if q_fac > max_qfac:
        q_fac = max(1, max_qfac)
    Q_new = Q * q_fac
    U_new = [int(u) * q_fac for u in U]
    S_new = [[int(a) * q_fac for a in row] for row in S]

    T_old_f = np.array(T, dtype=np.float64) / float(Q)
    R_old_f = np.array(R, dtype=np.float64)
    rmax = float(R_old_f[-1])
    R_old_n = R_old_f / rmax

    T_new = build_adaptive_mesh(T, N, Q_new, q_fac, target_K=19995,
                                merge_keep_every=merge_every, t_left=t_left, t_right=t_right,
                                n_left=n_left, n_right=n_right, p_left=p_left, p_right=p_right)
    K_new = len(T_new) - 1
    T_new_f = np.array(T_new, dtype=np.float64) / float(Q_new)
    R_new_n = np.interp(T_new_f, T_old_f, R_old_n)
    if R_old_n[0] == 0.0:
        r_ref = float(np.interp(t_left, T_old_f, R_old_n))
        lm = T_new_f <= t_left
        R_new_n[lm] = r_ref * (np.maximum(T_new_f[lm] / t_left, 0.0) ** (1.0 / 3.0))
    r_refR = float(np.interp(N - t_right, T_old_f, R_old_n))
    rm = T_new_f >= N - t_right
    R_new_n[rm] = 1.0 - (1.0 - r_refR) * (np.maximum((N - T_new_f[rm]) / t_right, 0.0) ** 0.25)
    R_new_n[-1] = 1.0
    if R_old_n[0] == 0.0 and r_core < 0.0:
        R_new_n[0] = 0.0
    for k in range(K_new):
        if R_new_n[k + 1] <= R_new_n[k]:
            R_new_n[k + 1] = math.nextafter(R_new_n[k], math.inf)

    print(f"Adaptive-v2 mesh N={N} M={M}: K {len(T)-1} -> {K_new} (merge={merge_every}, L:{n_left}@{t_left}^{p_left}, R:{n_right}@{t_right}^{p_right}, Q={Q_new}, cyc={cycles})", flush=True)

    with tempfile.TemporaryDirectory() as td:
        fin = os.path.join(td, "in.txt")
        fout = os.path.join(td, "out.txt")
        with open(fin, "w") as f:
            f.write(f"{N} {K_new} {M} {Q_new}\n")
            f.write(" ".join(str(x) for x in T_new) + "\n")
            f.write(" ".join(f"{x:.16g}" for x in R_new_n) + "\n")
            f.write(" ".join(str(x) for x in U_new) + "\n")
            for k in range(M):
                f.write(" ".join(str(x) for x in S_new[k]) + "\n")
                f.write(" ".join(str(x) for x in V[k]) + "\n")
                for i in range(N):
                    vx, vy, vz = D_vec[k][i]
                    f.write(f"{vx:.15g} {vy:.15g} {vz:.15g}" + ("\n" if i + 1 == N else " "))
        cmd = [BIN, "--in", fin, "--out", fout, "--max_iter", str(max_iter),
               "--m_hist", str(m_hist), "--polish_steps", str(polish_steps),
               "--polish_restarts", str(polish_restarts), "--cycles", str(cycles),
               "--r_core", str(r_core)]
        rc = subprocess.run(cmd, text=True)
        if rc.returncode != 0:
            raise RuntimeError(f"adaptive_refine_v2 exited with {rc.returncode}")
        lines = open(fout).read().splitlines()
        R_opt_n = [float(x) for x in lines[0].split()]
        dirs_opt = []
        for k in range(M):
            vals = [float(x) for x in lines[1 + k].split()]
            dirs_opt.append([[round(vals[3*i], 14), round(vals[3*i+1], 14), round(vals[3*i+2], 14)] for i in range(N)])

    R_sc = [r * rmax for r in R_opt_n]
    R_out = [float(f"{r:.16g}") for r in R_sc]
    if R_opt_n[0] == 0.0:
        R_out[0] = 0.0
    for k in range(K_new):
        if not R_out[k + 1] > R_out[k]:
            R_out[k + 1] = math.nextafter(R_out[k], math.inf)
    obj = {
        "N": N, "Q": Q_new, "T": T_new, "R": R_out, "U": U_new,
        "start": S_new, "speed": V, "dirs": dirs_opt,
        "note": (data.get("note", "") + f" + adapt2(m={merge_every},L={n_left}@{t_left}^{p_left},R={n_right}@{t_right}^{p_right},K={K_new},c={cycles})")[:1999]
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    print(f"Wrote {out_json} ({os.path.getsize(out_json)/1024:.1f} KiB)", flush=True)
    if run_check:
        import shutil
        chk = os.environ.get("OPB_P35_CHECKER", "check.py")
        env = dict(os.environ); env["RSI_CHECK_PROCS"] = "8"
        with tempfile.TemporaryDirectory() as td:
            shutil.copy2(out_json, os.path.join(td, f"N{N}.json"))
            r = subprocess.run([sys.executable, "-I", chk, td], env=env, text=True, capture_output=True)
        print(r.stdout, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_json", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--merge_every", type=int, default=2)
    ap.add_argument("--t_left", type=float, default=0.05)
    ap.add_argument("--t_right", type=float, default=0.05)
    ap.add_argument("--n_left", type=int, default=2500)
    ap.add_argument("--n_right", type=int, default=3500)
    ap.add_argument("--p_left", type=float, default=3.0)
    ap.add_argument("--p_right", type=float, default=3.0)
    ap.add_argument("--max_iter", type=int, default=1800)
    ap.add_argument("--m_hist", type=int, default=80)
    ap.add_argument("--polish_steps", type=int, default=100)
    ap.add_argument("--polish_restarts", type=int, default=3)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--r_core", type=float, default=-1.0)
    ap.add_argument("--q_fac", type=int, default=100000000)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    run_adaptive(args.in_json, args.out_json, args.merge_every, args.t_left, args.t_right,
                 args.n_left, args.n_right, args.p_left, args.p_right,
                 args.max_iter, args.m_hist, args.polish_steps, args.polish_restarts,
                 args.cycles, args.r_core, args.q_fac, args.check)
