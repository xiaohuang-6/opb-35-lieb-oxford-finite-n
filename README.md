# OPB Problem 35: Lower Bounds on the Finite-N Lieb–Oxford Constant

Certified **L3 (`level: A`)** explicit multi-marginal electron couplings for $N \in \{2, 3, 4, 10, 60\}$ achieving a combined raw score of **`47.7193`** in the unmodified official checker (`records_version: "5a39e0d829d5"`), exceeding the best accepted multi-cell submission ([#768](https://github.com/OpenRSI-Foundation/physics-commons/issues/768), `43.8544`) by **`+3.8649`** points and beating `#768` on all five cells.

All witnesses were constructed from scratch without inspecting or copying any prior submission coordinate files, checker internals, or benchmark records.

## Certified Results

Checker verdict line (`check_output.txt`, byte-identical across two independent runs on Perlmutter CPU compute node `nid004323`, `RSI_CHECK_PROCS=16`):

```json
{"valid": true, "level": "A", "milestone": "L3", "score": 47.7193, "message": "certified ratios: N=2: 1.256557187630039, N=3: 1.286515546814955, N=4: 1.3129741075041739, N=10: 1.376788915079414, N=60: 1.423481472335058; using built-in records (records file not present)", "records_version": "5a39e0d829d5", "cells": {"2": {"ratio_certified": 1.256557187630039, "ratio_upper": 1.2565571876308244, "D": 7.944360046227089, "E_ee": 2.1691049055288234, "int_rho43": 4.596094151185451, "enclosures": {"D": ["7.944360046227089", "7.944360046227089"], "E_ee": ["2.169104905527019", "2.1691049055306273"], "I": ["4.596094151185451", "4.596094151185451"]}}, "3": {"ratio_certified": 1.286515546814955, "ratio_upper": 1.2865155468150324, "D": 2.0373913406339517, "E_ee": 0.8765306037500425, "int_rho43": 0.9023293498145699, "enclosures": {"D": ["2.0373913406339517", "2.0373913406339517"], "E_ee": ["0.8765306037500077", "0.8765306037500774"], "I": ["0.9023293498145699", "0.9023293498145699"]}}, "4": {"ratio_certified": 1.3129741075041739, "ratio_upper": 1.3129741075043921, "D": 3.8303565541656317, "E_ee": 1.9922992107732198, "int_rho43": 1.3999189571881299, "enclosures": {"D": ["3.8303565541656317", "3.8303565541656317"], "E_ee": ["1.9922992107730673", "1.9922992107733724"], "I": ["1.3999189571881299", "1.3999189571881299"]}}, "10": {"ratio_certified": 1.376788915079414, "ratio_upper": 1.376788915083147, "D": 69.81940884372622, "E_ee": 49.77202641373648, "int_rho43": 14.560970247793007, "enclosures": {"D": ["69.81940884372622", "69.81940884372622"], "E_ee": ["49.772026413709305", "49.77202641376365"], "I": ["14.560970247793007", "14.560970247793007"]}}, "60": {"ratio_certified": 1.423481472335058, "ratio_upper": 1.4234814725339857, "D": 1450.9461108670707, "E_ee": 1326.9341003908567, "int_rho43": 87.11880897481691, "enclosures": {"D": ["1450.9461108670707", "1450.9461108670707"], "E_ee": ["1326.9341003821914", "1326.9341003995216"], "I": ["87.11880897481691", "87.11880897481691"]}}}}
```

| $N$ | Accepted `#768` | Accepted `#1194` | Open `#139` (`needs-changes`) | **This Submission** | Delta vs `#768` | Pieces $M$ | Density segs $K$ | Pair-intervals | Size (bytes) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1.25655550 | 1.2565571879612358 | 1.256557187946811 | **1.256557187630039** | `+1.69e-6` | 1 | 20,000 | 19,999 | 646,197 |
| 3 | 1.28632904 | — | 1.2865157130393978 | **1.286515546814955** | `+186.5e-6` | 9,798 | 18,628 | 59,349 | 2,480,396 |
| 4 | 1.31294885 | — | 1.3129744003452328 | **1.3129741075041739** | `+25.3e-6` | 10,088 | 18,630 | 120,450 | 3,600,615 |
| 10 | 1.37387642 | — | 1.3767897410755159 | **1.376788915079414** | `+2,912.5e-6` | 12,217 | 11,501 | 864,180 | 9,201,113 |
| 60 | 1.42263610 | — | 1.4235420823652498 | **1.423481472335058** | `+845.4e-6` | 3,940 | 5,459 | 9,977,490 | 17,101,758 |
| **Raw** | **43.8544** | — | **47.7600** | **47.7193** | **`+3.8649`** | — | — | **11,041,468** | **33,030,079** |

All checker limits are satisfied with comfortable margins:
- Single file size max: `17,101,758` bytes (`16.3 MiB <= 40 MiB`).
- Pair-intervals total: `11,041,468 <= 30,000,000` (max single file `9,977,490 <= 12,000,000`).
- $M \cdot N$ max: `3940 * 60 = 236,400 <= 240,000`; $M \le 20,000$; $K \le 20,000$; $Q \le 2^{40}$; $|v| \le 64$.
- Adversarial tamper verification (`src/make_tamper_tests.py`): **`20/20` passed** (baseline valid + 19 invalid mutations spanning schema keys, `Q`, `T`, `R`, `U`, `speed`, exact marginal coverage, direction norms, 45-digit integer, and `NaN`).

Note: Open issue `#139` (`47.7600`, `needs-changes`) remains unaccepted; this submission is independently built from scratch and achieves `47.7193` (`+3.8649` over the best accepted multi-cell submission `#768` and `+13.8996` over accepted `#1010` at `33.8197`). For $N=2$, `#1194` (accepted) establishes the sharp radial value `1.2565571879612358`, within `3.3e-10` of our `N2.json`.

## Method

1. **$N=2$ (`n2_deboor_q128.cpp`):** Quad-precision (`__float128`) De Boor mesh equidistribution with antipodal 1-piece coupling ($K=20,000$, $M=1$, $Q=2^{39}$-scale integer grid).
2. **Multi-basin initialization (`lo_turbo_sa_v6.cpp`):** Simulated annealing over piecewise-linear radial quantiles and multi-electron angular configurations, plus a 16-topology exploration (`v17_topo`) for $N=60$.
3. **Multi-scale Kantorovich LP column generation with same-shell Thomson clusters (`kant_n60_pricer_v4.cpp`, `kant_n60_ms_v3.py`, `kant_v4_multibasin.py`, `kant_v4_resume.py`):**
   - Uses bin-averaged radii `rm_avg` instead of bin midpoints (eliminating cusp/tail bias at `b=0` and `b=B-1`) and greedy half-bin sign flipping (`refine_2x_flip`) when doubling $B \to 2B$.
   - Allows $m$-electron clusters sharing the same radial bin ($1 \le m \le \text{max\_mult}$, realized exactly via counter-moving integer speeds $\pm m$), producing a major gain for $N=60$ (`+22.3e-6` in one run) and smaller gains for $N=3,4,10$.
   - Pools multiple basins from prior SA and Kantorovich scales.
4. **Multi-threaded BLAS-3 Mehrotra predictor-corrector IPM + IR-$\ell_1$ sparsification (`ipm_adat.cpp`, `blas_ipm.py`, `kant_resume_b.py`):**
   - Single-threaded HiGHS in `scipy 1.18.1` timed out at $B=3840$ ($N=60$) and $B=4800$ ($N=10$) and rejected `parallel=True, threads>=2`.
   - Our custom OpenMP row-parallel normal-matrix builder (`build_adat_rowpar`, zero atomics) paired with multi-threaded BLAS-3 Cholesky (`scipy.linalg.cho_factor`) solved $N=60, B=1920$ in `0.20s` (vs `81.5s` in HiGHS, matching to `1e-8`), enabling $N=60, B=3840$ (`~5-7s/LP`) and $N=10, B=4800$ (`~2-3s/LP`) to scale freely.
   - Pure BLAS-3 iteratively reweighted $\ell_1$ (IR-$\ell_1$) sparsification compresses interior-point solutions (`8,528 -> 3,838 / 3,840` columns in `~33s`, marginal error `1.77e-9`), bypassing HiGHS crossover timeouts and unlocking high-precision `D_mult` integer rounding (`_round_safe` / `round_general_lp_exact`) + GL4 sign-flip polishing.
5. **Wide-endpoint adaptive refinement (`adaptive_refine_v2.cpp`, `adaptive_refine_driver_v2.py`):** Jointly optimizes non-uniform quantile knots concentrated in the steep core/tail bins and piecewise-constant unit direction vectors before exporting exact integer `T`, `U`, `start`, `speed`.

## Repository Contents

- `submission/N{2,3,4,10,60}.json` — Certified witnesses (all 5 cells).
- `check_output.txt` — Unmodified official checker output (`valid: true, level: A, milestone: L3, score: 47.7193`).
- `src/` — Clean original C++/OpenMP and Python source files plus `Makefile` (no compiled binaries, no `.so`, no `__pycache__`, no official checker files).
- `trace/` — Redacted `pc-trace/1` AI session trajectory (`session.jsonl` + `manifest.json`).
- `log.md` — Chronological development log with real UTC timestamps, Slurm JobIDs, and dead ends.
- `manifest.json` — SHA-256 checksums for all files in this repository.

## Rebuilding and Verification

Compile the C++/OpenMP helper binaries and shared libraries (requires `g++` with OpenMP and Python 3.13 + `numpy` + `scipy`):

```bash
cd src && make
```

To verify `submission/` independently, download the official unmodified Problem 35 checker (`check.py`) from OpenPhysics-Bench (not redistributed here) and run:

```bash
RSI_CHECK_PROCS=16 python3 -I path/to/check.py submission
```

To run the 20 adversarial tamper checks (pointing `CHECKER` in `src/make_tamper_tests.py` to your local `check.py`):

```bash
python3 src/make_tamper_tests.py submission
```
