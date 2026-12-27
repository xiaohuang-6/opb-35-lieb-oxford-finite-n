import os
#!/usr/bin/env python3
"""Split the widest constant-direction pieces of a certified OPB P35 JSON witness
into 2 exact sub-pieces (preserving exact marginal tiling!), then run C++/OpenMP
GL4 sign-flip sweep (on |speed|==1 halves!) + polish_pieces_gl4 so each half gets
independent optimal unit directions and traversal orientation!

Stays strictly within check.py limits:
  - M_new * N <= 239,000
  - est_elem_intervals <= 6,650 (pair_intervals <= 11.77M < 12.0M for N=60)
"""
import argparse, ctypes, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kantorovich_driver import _LIB as _KLIB, _DP as _KDP

_LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libkant60.so"))
_DP = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_IP = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_LIB.flip_signs_gl4.argtypes = [
    ctypes.c_int, ctypes.c_int, _DP, _DP, _DP, _IP, _IP, ctypes.c_int
]
_LIB.flip_signs_gl4.restype = ctypes.c_int


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_json", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--max_M", type=int, default=3800)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--kicks", type=int, default=8)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--seed", type=int, default=27077)
    args = ap.parse_args()

    o = json.load(open(args.in_json))
    N = o["N"]; Q = o["Q"]; T = o["T"]; R = o["R"]
    U = o["U"]; S = o["start"]; V = o["speed"]; D = o["dirs"]
    M = len(U) - 1
    max_M_lim = min(args.max_M, 239000 // N)
    # Also respect pair_intervals <= 11.7M for N=60 -> elem <= 6610
    npairs = N * (N - 1) // 2
    max_elem = 11_700_000 // npairs
    # Conservative estimate of current elem_intervals (piece boundaries + T knots)
    # Exact count: distinct u breakpoints of all T knots mapped into piece l
    T_f = np.array(T, dtype=np.float64)
    R_f = np.array(R, dtype=np.float64)
    # Count exact current elem_intervals
    elem_now = 0
    for l in range(M):
        u0, u1 = U[l], U[l + 1]
        pts = {u0, u1}
        for i in range(N):
            s = S[l][i]; v = V[l][i]
            e = s + v * (u1 - u0)
            lo, hi = (s, e) if s < e else (e, s)
            # binary search T for knots strictly inside (lo, hi)
            import bisect
            il = bisect.bisect_right(T, lo)
            ir = bisect.bisect_left(T, hi)
            for idx in range(il, ir):
                t = T[idx]
                if (t - s) % v == 0:
                    pts.add(u0 + (t - s) // v)
                else:
                    # fractional breakpoint
                    pts.add(u0 + (t - s) / float(v))
        elem_now += len(pts) - 1
    max_splits = min(max_M_lim - M, max(0, max_elem - elem_now))
    print(f"Input: N={N} M={M} K={len(T)-1} elem_now={elem_now} (pairs={elem_now*npairs/1e6:.2f}M) -> max_splits={max_splits}", flush=True)

    du = [U[l + 1] - U[l] for l in range(M)]
    # Pick widest pieces with du >= 2 (note: split at exact midpoint integer!)
    cands = sorted([l for l in range(M) if du[l] >= 2], key=lambda l: -du[l])
    split_set = set(cands[:max(0, max_splits)])
    # Ensure exact tiling: each split divides piece l into (du//2) and (du - du//2)
    U_new = [0]; S_new = []; V_new = []; D_new = []
    for l in range(M):
        if l in split_set:
            d1 = du[l] // 2
            d2 = du[l] - d1
            U_new.append(U_new[-1] + d1)
            S_new.append(list(S[l]))
            V_new.append(list(V[l]))
            D_new.append([list(x) for x in D[l]])
            U_new.append(U_new[-1] + d2)
            S_new.append([S[l][i] + V[l][i] * d1 for i in range(N)])
            V_new.append(list(V[l]))
            D_new.append([list(x) for x in D[l]])
        else:
            U_new.append(U_new[-1] + du[l])
            S_new.append(list(S[l]))
            V_new.append(list(V[l]))
            D_new.append([list(x) for x in D[l]])
    assert U_new[-1] == Q
    L_p = len(U_new) - 1
    print(f"Split {len(split_set)} pieces -> M_new={L_p} (M*N={L_p*N})", flush=True)

    # Evaluate exact piece endpoint radii and run GL4 sign-flip + polish!
    r0_all = np.zeros((L_p, N), dtype=np.float64)
    r1_all = np.zeros((L_p, N), dtype=np.float64)
    dirs_arr = np.array(D_new, dtype=np.float64)
    rmax = R_f[-1]
    R_n = R_f / rmax
    for l in range(L_p):
        dl = U_new[l + 1] - U_new[l]
        t0 = np.array(S_new[l], dtype=np.float64)
        t1 = t0 + np.array(V_new[l], dtype=np.float64) * dl
        r0_all[l] = np.interp(t0, T_f, R_n)
        r1_all[l] = np.interp(t1, T_f, R_n)

    can_flip = np.ascontiguousarray([[1 if abs(sp) == 1 else 0 for sp in row] for row in V_new], dtype=np.int32)
    out_flips = np.zeros((L_p, N), dtype=np.int32)
    nfl = _LIB.flip_signs_gl4(N, L_p, r0_all, r1_all, dirs_arr, can_flip, out_flips, 6)
    for l in range(L_p):
        dl = U_new[l + 1] - U_new[l]
        for i in range(N):
            if out_flips[l, i]:
                v = V_new[l][i]
                S_new[l][i] += v * dl
                V_new[l][i] = -v
    print(f"GL4 sign-flip sweep flipped {nfl} half-piece orientations; polishing dirs...", flush=True)
    _KLIB.polish_pieces_gl4(N, L_p, r0_all.ctypes.data_as(_KDP), r1_all.ctypes.data_as(_KDP),
                            dirs_arr.ctypes.data_as(_KDP), args.restarts, args.kicks, args.steps, args.seed)
    obj = {
        "N": N, "Q": Q, "T": T, "R": R, "U": U_new,
        "start": S_new, "speed": V_new,
        "dirs": [[[float(f"{x:.14g}") for x in dirs_arr[l, i]] for i in range(N)] for l in range(L_p)],
        "note": (o.get("note", "") + f" + split({L_p})")[:1999],
    }
    with open(args.out_json, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    print(f"Wrote {args.out_json} (M={L_p}, {os.path.getsize(args.out_json)/1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
