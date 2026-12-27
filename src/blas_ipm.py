import os
#!/usr/bin/env python3
"""Multi-threaded OpenBLAS/LibSci Mehrotra Predictor-Corrector Primal-Dual IPM
for Kantorovich LP:  min c^T x  s.t.  A x = b,  x >= 0.
Uses libipm_adat.so (OpenMP row-parallel A diag(d) A^T, zero atomics) and
scipy.linalg.cho_factor/cho_solve (multi-threaded BLAS-3 Cholesky!).
Returns a scipy.optimize.OptimizeResult-compatible SimpleNamespace.
"""
import ctypes, math, os, time
from types import SimpleNamespace
import numpy as np
from scipy.linalg import cho_factor, cho_solve

_SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libipm_adat.so")
_LIB = ctypes.CDLL(_SO)
_DP = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_IP = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_LIB.build_adat_rowpar.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _IP, _DP, ctypes.c_double, _DP]
_LIB.apply_A.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _IP, _DP, _DP]
_LIB.apply_AT.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _IP, _DP, _DP]


def _step_len(v, dv, eta=0.995):
    neg = dv < 0.0
    if not np.any(neg):
        return 1.0
    return float(min(1.0, eta * np.min(-v[neg] / dv[neg])))


def solve_kantorovich_ipm(B, N, cols_b, cols_E, tol=1e-7, max_iter=60, time_limit=300.0, verbose=False):
    t0 = time.time()
    nc = len(cols_b)
    cb = np.ascontiguousarray(cols_b, dtype=np.int32)
    c_raw = np.ascontiguousarray(cols_E, dtype=np.float64)
    b_scale = float(N) / float(B)
    b = np.ones(B, dtype=np.float64)

    # Shift c? Note sum_b A_{bj} = N for ALL cols, so shifting c by const shifts obj by const & y by const/N!
    # Shift c by min(c) so all scaled costs >= 0 (vastly better IPM conditioning on E ~ 13000!)
    c_shift = float(np.min(c_raw))
    c0 = c_raw - c_shift
    c_scale = float(max(np.max(c0), 1.0))
    c = c0 / c_scale

    # Feasible-scale initial point
    x = np.full(nc, float(B) / float(nc), dtype=np.float64)
    # Wait: scale x so A x ~ b (mean(Ax) = N * x0 * nc / B = 1 => x0 = B / (N*nc))
    x.fill(float(B) / (float(N) * float(nc)))
    y = np.zeros(B, dtype=np.float64)
    s = np.maximum(c + 0.1, 0.1)

    H = np.empty((B, B), dtype=np.float64)
    Ax = np.empty(B, dtype=np.float64)
    ATy = np.empty(nc, dtype=np.float64)
    ATdy = np.empty(nc, dtype=np.float64)
    rhs_y = np.empty(B, dtype=np.float64)

    reg_base = 1e-12
    reg = reg_base
    status = "max_iter"
    ok = False
    norm_b = math.sqrt(float(B))
    norm_c = max(float(np.linalg.norm(c)), 1.0)
    mu_hist = []

    for it in range(max_iter):
        if time.time() - t0 > time_limit:
            status = "time_limit"
            break
        _LIB.apply_A(B, N, nc, cb, x, Ax)
        _LIB.apply_AT(B, N, nc, cb, y, ATy)
        rp = b - Ax
        rd = c - ATy - s
        mu = float(np.dot(x, s)) / nc

        pinf = float(np.linalg.norm(rp)) / norm_b
        dinf = float(np.linalg.norm(rd)) / norm_c
        pobj = float(np.dot(c, x))
        dobj = float(np.dot(b, y))
        rel_gap = abs(pobj - dobj) / max(1.0, abs(pobj), abs(dobj))
        # Also compute unshifted objective for logging
        if verbose and (it % 5 == 0 or it < 3):
            real_p = (pobj * c_scale + c_shift * float(np.sum(x))) * b_scale
            print(f"    [ipm {it:2d}] p={real_p:.6f} pinf={pinf:.2e} dinf={dinf:.2e} gap={rel_gap:.2e} mu={mu:.2e} reg={reg:.1e} t={time.time()-t0:.2f}s", flush=True)
        if pinf < tol and dinf < tol and (rel_gap < max(tol * 10, 1e-8) or mu < 1e-11):
            ok = True
            status = "Optimal"
            break

        # Build normal matrix H = A diag(d) A^T + reg I with capped d for stability
        d = np.minimum(x / np.maximum(s, 1e-15), 1e13)
        d = np.maximum(d, 1e-13)
        cf = None
        for attempt in range(5):
            _LIB.build_adat_rowpar(B, N, nc, cb, d, reg, H)
            try:
                cf = cho_factor(H, lower=True, overwrite_a=True, check_finite=False)
                break
            except np.linalg.LinAlgError:
                reg = max(reg * 100.0, 1e-10)
        if cf is None:
            status = "cholesky_fail"
            break

        # Predictor (affine-scaling) step
        # rc_a = -x * s; (A D A^T) dy_a = rp + A (d * rd + x)
        v_a = d * rd + x  # since d * (-rc_a / x) = d * s = x
        _LIB.apply_A(B, N, nc, cb, v_a, rhs_y)
        rhs_y += rp
        dy_a = cho_solve(cf, rhs_y, check_finite=False)
        _LIB.apply_AT(B, N, nc, cb, dy_a, ATdy)
        ds_a = rd - ATdy
        dx_a = -x - d * ds_a

        ap_a = _step_len(x, dx_a, 1.0)
        ad_a = _step_len(s, ds_a, 1.0)
        mu_aff = float(np.dot(x + ap_a * dx_a, s + ad_a * ds_a)) / nc
        sigma = (max(0.0, mu_aff) / max(mu, 1e-30)) ** 3
        sigma = min(max(sigma, 1e-4), 0.8)

        # Corrector + centering step
        rc = -x * s - dx_a * ds_a + (sigma * mu)
        v_c = d * rd - rc / np.maximum(s, 1e-15)
        _LIB.apply_A(B, N, nc, cb, v_c, rhs_y)
        rhs_y += rp
        dy = cho_solve(cf, rhs_y, check_finite=False)
        _LIB.apply_AT(B, N, nc, cb, dy, ATdy)
        ds = rd - ATdy
        dx = rc / np.maximum(s, 1e-15) - d * ds

        eta = 0.995 if mu > 1e-8 else 0.99
        ap = _step_len(x, dx, eta)
        ad = _step_len(s, ds, eta)
        x = np.maximum(x + ap * dx, 1e-18)
        y = y + ad * dy
        s = np.maximum(s + ad * ds, 1e-18)
        # Slowly decay regularization if steps are healthy
        if min(ap, ad) > 0.2 and reg > reg_base:
            reg = max(reg_base, reg * 0.2)
        elif min(ap, ad) < 1e-3:
            reg = min(1e-6, reg * 10.0)
        mu_hist.append(mu)
        # Accept slightly looser convergence if stalled at numerical floor (pinf, dinf tiny)
        if pinf < max(tol * 20, 1e-6) and dinf < max(tol * 20, 1e-6) and rel_gap < 1e-7 and it > 15:
            if len(mu_hist) >= 4 and mu_hist[-1] > 0.7 * mu_hist[-4]:
                ok = True
                status = "Optimal_floor"
                break

    # Unscale back to original LP coordinates!
    x_out = x * b_scale
    y_out = y * c_scale + (c_shift / float(N))
    fun_out = float(np.dot(c_raw, x_out))
    # Ensure exact sign matching scipy linprog eqlin.marginals convention (c - A^T y >= 0, b^T y = c^T x)
    return SimpleNamespace(
        success=ok,
        x=x_out,
        fun=fun_out,
        eqlin=SimpleNamespace(marginals=y_out),
        message=f"blas_ipm {status} ({it+1} it, {time.time()-t0:.2f}s, pinf={pinf:.2e}, dinf={dinf:.2e}, gap={rel_gap:.2e})",
    )
