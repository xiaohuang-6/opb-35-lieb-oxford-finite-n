# Work Log — OPB Problem 35 (`lieb-oxford-finite-n`)

All runs executed on NERSC Perlmutter CPU nodes (`-A m5446 -C cpu`, AMD EPYC 7763 Milan). Timestamps are UTC (converted from `sacct` PST where noted). No prior submission coordinate files or benchmark internals were read or copied.

## Phase 1: Initial Exploration, $N=2$ Quad-Precision & Turbo-SA (2026-12-26 to 2026-12-27 09:22 UTC)

- `63965894` (`p35_lp1`, `nid004074`, 2026-12-26T22:26Z, `00:00:06`, COMPLETED): Initial LP probe verifying pipeline and checker format.
- `63967260`–`63975512` (`p35_kant_mega` through `p35_v8_crush`, 2026-12-26T23:01Z–2026-12-27T01:57Z): Iteratively replaced initial Kantorovich prototypes and adaptive refinement with C++/OpenMP simulated annealing (`lo_turbo_sa`–`v2`), cancelled/superseded as faster variants came online.
- `63976498` (`p35_v9_turbo`, `nid004781`, 2026-12-27T02:52Z, `00:52:54`, COMPLETED): First full 5-cell L3 milestone: `W = 47.5141` (`N=2: 1.256557187616068`, `N=3: 1.286513341191071`, `N=4: 1.3129721262877958`, `N=10: 1.376777058713125`, `N=60: 1.42318972534846`).
- `63984119` (`p35_v11_nova`, `nid004686`, 2026-12-27T04:21Z, `00:53:20`, COMPLETED): Built **`N2_deboor_q128.json`** (`n2_deboor_q128.cpp`, quad-precision De Boor equidistribution, `K=20000`, `M=1`) certifying **`1.256557187630039`** (retained in final submission). Combined score jumped to `W = 47.6161` (`N=60: 1.423345862359108`).
- `63996077` (`p35_v13_dbg`, `nid005756`, 2026-12-27T06:27Z, `00:22:05`, COMPLETED): `W = 47.6288` (`N=3: 1.2865143120233569`, `N=60: 1.423365468856007`).
- `63997472` (`p35_v14_dbg`, `nid004833`, 2026-12-27T06:54Z, `00:25:22`, COMPLETED): Continued Turbo-SA v3 refinement.
- `63998573` (`p35_v15_v4d`, `nid004722`, 2026-12-27T07:20Z, `00:23:38`, COMPLETED): Turbo-SA v4 (`v4_960.txt` later used as multi-basin seed for $N=10$).
- `63999743` (`p35_v16_v5d`, `nid005521`, 2026-12-27T07:47Z, `00:25:00`, COMPLETED): Turbo-SA v5 (`N=3: 1.2865143433450419`, `N=4: 1.312973006482739`, `N=60: 1.423402543972099`).
- `64000708` (`p35_v17_topo`, `nid006773`, 2026-12-27T08:19Z, `00:22:54`, COMPLETED): Explored 16 distinct $N=60$ coupling topologies (all 16 later pooled into the Kantorovich LP v4 multi-basin seed).
- `64001530` (`p35_v19_v6d`, `nid004305`, 2026-12-27T08:51Z, `00:26:35`, COMPLETED) and `64002451` (`p35_v20_v6d`, `nid004830`, 2026-12-27T09:22Z, `00:26:25`, COMPLETED): Turbo-SA v6 pushed $N=60$ to **`1.423414954116155`** (`v20_h4_0.62.txt`).

## Phase 2: Multi-Scale Kantorovich LP Breakthrough (2026-12-27 09:50–12:50 UTC)

- `64003918` (`p35_v21_k60`, `nid004936`, 2026-12-27T09:50Z, `00:05:43`, COMPLETED): First large-$N$ Kantorovich LP prototype on $N=60$.
- `64004587` (`p35_v22_k60v2`, `nid006101`, 2026-12-27T10:17Z, `00:22:15`, COMPLETED): Certified `N=60: 1.423224209096206`. Diagnosed two major bugs: midpoint radius `rm_mid` caused severe cusp/tail bias (`b=0` and `b=B-1`), and blind checkerboard half-bin refinement dropped quality sharply; also $B=3840$ timed out in HiGHS.
- `64005846` (`p35_v23_k60v3`, `nid004155`, 2026-12-27T11:01Z, `00:27:28`, COMPLETED): Switched to bin-averaged radii `rm_avg` + greedy half-bin sign flipping (`refine_2x_flip` in `libkant60.so`). $N=60$ jumped **`+180.5e-6`** to **`1.423404716080426`**.
- `64008244` (`p35_v24_k1920`, `nid004964`, 2026-12-27T11:38Z, `00:23:02`, COMPLETED): Benchmarked `highs-ipm` (`81.5s`) vs `highs-ds` (`181.8s`, `2.23x` speedup) at $B=1920$ and increased `D_mult` from `2048 -> 8192`. Certified **`1.4234236632475799`** (`+19.0e-6`, beating Turbo-SA `v20d`!).
- `64010671` (`p35_v26_wide`, `nid004879`, 2026-12-27T12:06Z, `00:25:04`, COMPLETED): Switched to wide-endpoint `adaptive_refine_driver_v2` (refining `b=0..19` and `b=1900..1919`, not just `b=0` and `b=1919`) and `D_mult=32768`. Certified **`1.423432730773312`** (`v24` re-refined) and **`1.4234366819761899`** (`v26`).
- `64012483` (`p35_v27_split`, `nid005002`, 2026-12-27T12:38Z, `00:22:50`, COMPLETED): Splitting widest constant-direction pieces (`M: 2024->3800`) gained only `+6.0e-8` (`1.4234367422462129`), proving angular resolution inside pieces was already saturated; outer $R(t)$-feedback at $B=1920$ (`D_mult=65536`) gave **`1.423437505223907`**.

## Phase 3: Multi-Basin `max_mult` Thomson Shells Across $N=3,4,10,60$ (2026-12-27 13:10–16:40 UTC)

- `64015225` (`p35_v28_v4mb`, `nid005497`, 2026-12-27T13:10Z, `00:20:56`, COMPLETED): Built `kant_n60_pricer_v4.cpp` (`libkant60_v4.so`) allowing same-shell multi-electron clusters (`1 <= m <= max_mult <= 64`, encoded legally as counter-moving `speed=±m`) and pooled `v20d + v22 + v23 + v26 + 16 v17_topo` topologies. $N=60$ jumped **`+22.34e-6`** in one run to **`1.423459846656122`**!
- `64017061` (`p35_v29_v4r2`, `nid005873`, 2026-12-27T13:38Z, `00:30:10`, TIMEOUT): Certified `N=60: 1.4234601577468888` and generated $N=10$ `kant_v4` checkpoints `B=600,1200,2400` before timing out in $N=10, B=4800$ `LP0`.
- `64017979` (`p35_v31_n10`, `nid005941`, 2026-12-27T14:11Z, `00:24:42`, COMPLETED): Certified `N=10: 1.376786858306141` (`+9.80e-6` over `v9`).
- `64018639` (`p35_v32_n10`, `nid006899`, 2026-12-27T14:39Z, `00:18:24`, COMPLETED): `N=10: 1.3767877124961718` -> `split5k` **`1.3767879753052419`**.
- `64019301` (`p35_v33_all`, `nid005871`, 2026-12-27T15:04Z, `00:21:45`, COMPLETED): `N=3: 1.286515502470025`, `N=4: 1.3129740962906808`, `N=60: 1.423460228825858`.
- `64020097` (`p35_v34_n3410`, `nid005550`, 2026-12-27T15:37Z, `00:25:14`, COMPLETED): Certified final **`N3.json`** (**`1.286515546814955`**) and **`N4.json`** (**`1.3129741075041739`**) at $B=9600$, plus `N=10: 1.3767881845423389`.
- `64017064` (`p35_v30_v4d`, `nid006546`, 2026-12-27T15:37Z, `01:00:11`, TIMEOUT): Saved `N60_v30_B1920_wide_ad2.json` (later certified **`1.423460341014855`** inside `v36`) and $N=10$ `B=1200,2400` checkpoints.
- `64021113` (`p35_v35_cold`, `nid004201`, 2026-12-27T16:10Z, `00:25:49`, COMPLETED): Cold-start ablation (zero seed bias). $N=60$ stalled at `1.4234038359409769` (confirming multi-basin seeding adds `+56.5e-6`), while $N=10$ cold-start `B=2400` achieved `vs_ref=+8.10e-5` (pooled into `v37`).

## Phase 4: Custom BLAS-3 Mehrotra IPM + IR-$\ell_1$ Sparsification (2026-12-27 16:43–19:20 UTC)

- `64022033` (`p35_v36_par`, `nid004329`, 2026-12-27T16:43Z, `00:07:43`, CANCELLED): Certified `v30` `N=60` (`1.423460341014855`). Benchmark proved `scipy 1.18.1` HiGHS 1.12.0 rejects `parallel=True, threads>=2` with `HiGHS Status 0: Not Set` (explaining all prior $B=3840$/$B=4800$ timeouts!). Cancelled immediately after diagnosis.
- `64023057` (`p35_v37_ipm`, `nid006569`, 2026-12-27T17:04Z, `00:09:52`, COMPLETED): Built `ipm_adat.cpp` (`libipm_adat.so`, OpenMP row-parallel $A\,\mathrm{diag}(d)\,A^\top$) + `blas_ipm.py` (multi-threaded BLAS-3 Mehrotra predictor-corrector primal-dual IPM).
  - $N=60, B=1920$: solved in **`0.20s`** (vs `81.5s` single-threaded HiGHS, **`407x` speedup**), objective `13046.90124562` vs HiGHS `13046.90124561` (`1e-8` exact).
  - $N=60, B=3840$ (`mm=12`): `lp0=3.7s`, 25 rounds pushed `vs_ref` to `+74.6e-6` (`997/3916` `mult>1` cols).
  - $N=10, B=4800$ (`pooled v34+v30+v35_cold`): `lp=2.0s`, converged to `min_rc=-0.0000` in `103.5s`.
  - Rounding triggered `Negative rem` due to `1.02*B` interior-point clipping; fixed via exact support retention + `_round_safe`.
- `64023895` (`p35_v38_smash`, `nid007002`, 2026-12-27T17:17Z, `00:30:05`, TIMEOUT):
  - Certified final **`N10.json`** (**`1.376788915079414`**, `+0.731e-6` over `v34`, `12,217` pieces, `0.86M` pair-intervals, `W = 47.7056`).
  - Pushed $N=60, B=3840$ 45 more rounds (`vs_ref=+81.2e-6`, `marg_err=2.31e-12`), though HiGHS basis cleanup timed out on `8,128` interior-point cols and fell back to `dm=2048` (`1.4234549`).
- `64024969` (`p35_v39_60_10`, `nid004894`, 2026-12-27T17:49Z, `00:10:31`, CANCELLED): Confirmed HiGHS cannot even clean `3840 x 3979` ($N=60$) within `105s` per solve; replaced HiGHS cleanup entirely with pure BLAS-3 iteratively reweighted $\ell_1$ (`_ir_l1_cleanup`).
- `64025256` (`p35_v40_ir`, `nid006468`, 2026-12-27T18:02Z, `00:29:01`, COMPLETED):
  - `_ir_l1_cleanup` sparsified `v38`'s $N=60, B=3840$ (`8,128 -> 3,842/3,840` cols, `merr=2.16e-7`) in **`9.6s`**, jumping $N=60$ to **`1.4234693224517778`**.
  - 58 more `blas_ipm` rounds pushed `vs_ref` to `+91.3e-6`, certifying **`1.4234769152774258`** (`W = 47.7164`).
  - Experimental $N=10, B=9600$ ran `lp0=17.3s` on `26,354` cols but exceeded `check.py`'s `20,000`-piece cap (`M=21,645`).
- `64026263` (`p35_v41_fin`, `regular_1`, cancelled while pending) -> replaced by `debug` job `64026474` (`p35_v41a_n60`, `nid006171`, 2026-12-27T18:43Z, `00:25:43`, COMPLETED): Pushed $N=60, B=3840$ 86 more rounds (`vs_ref=+98.8e-6`). `IR-L1 k=2` compressed `8,528 -> 3,838/3,840` cols (`merr=1.77e-9`), but a `len(kp) >= B` guard rejected `3,838` and fell back to `dm=4096` (`1.4234767433146218`).
- `64027595` (`p35_v42_cert`, `nid004323`, 2026-12-27T19:16Z, `00:03:56`, COMPLETED): Fixed guard to `len(kp) >= int(0.75 * B)`, re-exported `v41a` (`3,838` cols, `dm=8192`, `M=3,940`, `K=5,459`), certifying final **`N60.json`** (**`1.423481472335058`**, `16.3 MiB`). Assembled all 5 final witnesses into `publish/submission/`, executed two independent `check.py` runs (**`DOUBLE_RUN_JSON_BYTE_IDENTICAL=True`**, **`score = 47.7193`**, `valid: true, level: A, milestone: L3`), and passed **`TAMPER_RESULT: 20/20`**.
