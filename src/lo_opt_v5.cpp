// High-performance C++17 + OpenMP joint optimizer for finite-N radial Lieb-Oxford
// lower bounds inside the OpenPhysics-Bench Problem 35 class.
//
// Supports:
//   - Any N (3, 4, 10, 60, ...)
//   - Any M pieces covering [0, N] with exact |v|=1 permutation couplings
//     (bins[k*N + i] is a permutation of 0..N*M-1, with optional bin subdivision sub >= 1
//      and optional orientation sgn[k*N + i] in {+1, -1})
//   - Exact analytic D[R], I[R], and exact radial gradients dD/dR, dI/dR
//   - Global multi-start Riemannian BB angle optimization on (S^2)^N with
//     shell-rotation kicks, pair direction swaps, and continuation
//   - Cross-layer AND per-layer exact Jonker-Volgenant / Hungarian M x M assignment
//   - Simulated Annealing cross-layer 2-opt bin swaps with live angle relaxation
//   - Joint L-BFGS optimization of R[0..K] (including empty-core probe R[0] >= 0!)
//   - Both fast midpoint mode and exact 4-point Gauss-Legendre piece-integral mode!
//
// Build: g++ -O3 -march=native -fopenmp -std=c++17 lo_opt.cpp -o lo_opt
// Run:   ./lo_opt --N 10 --M 200 --seed 42 --out state.txt ...

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

static constexpr double PI = 3.141592653589793238462643383279502884197;
static const double C_I = std::pow(4.0 * PI, -1.0 / 3.0);

struct Vec3 {
    double x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(double a, double b, double c) : x(a), y(b), z(c) {}
    double dot(const Vec3& o) const { return x*o.x + y*o.y + z*o.z; }
    double norm2() const { return x*x + y*y + z*z; }
    double norm() const { return std::sqrt(norm2()); }
    Vec3 operator+(const Vec3& o) const { return {x+o.x, y+o.y, z+o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x-o.x, y-o.y, z-o.z}; }
    Vec3 operator*(double s) const { return {x*s, y*s, z*s}; }
    Vec3& operator+=(const Vec3& o) { x+=o.x; y+=o.y; z+=o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x-=o.x; y-=o.y; z-=o.z; return *this; }
    void normalize() {
        double n = norm();
        if (n > 0) { double inv = 1.0/n; x*=inv; y*=inv; z*=inv; }
    }
};

struct State {
    int N = 0;
    int M = 0;
    int K = 0; // K = N * M (uniform T_k = k / M)
    std::vector<double> T;     // size K+1, [0, N]
    std::vector<double> R;     // size K+1, 0 <= R[0] < R[1] < ... < R[K] = 1
    std::vector<int> bins;     // size M*N, permutation of 0..K-1 (when K=N*M)
    std::vector<int8_t> sgn;   // size M*N, +1 or -1
    std::vector<Vec3> dirs;    // size M*N, unit vectors
};

// Exact D[R], I[R] and optional gradients gD, gI (size K+1)
double eval_DI(const State& st, double& D, double& I,
               std::vector<double>* gD = nullptr, std::vector<double>* gI = nullptr) {
    int K = st.K;
    D = 0.0;
    I = 0.0;
    if (gD) gD->assign(K + 1, 0.0);
    if (gI) gI->assign(K + 1, 0.0);
    std::vector<double> rc(K + 1);
    for (int k = 0; k <= K; ++k) rc[k] = std::cbrt(st.R[k]);

    for (int k = 0; k < K; ++k) {
        double dt = st.T[k+1] - st.T[k];
        if (dt <= 0.0) continue;
        double a = st.R[k], b = st.R[k+1];
        double d = b - a;
        double sig = dt / d;
        double ta = st.T[k];
        double drc = rc[k+1] - rc[k];
        double dm43 = std::pow(d, -4.0 / 3.0);
        double dt43 = std::pow(dt, 4.0 / 3.0);
        I += 3.0 * C_I * dt43 * dm43 * drc;
        if (gI) {
            double cI = 3.0 * C_I * dt43;
            double dm73 = dm43 / d;
            (*gI)[k+1] += cI * (-4.0 / 3.0 * dm73 * drc + dm43 / (3.0 * rc[k+1] * rc[k+1]));
            if (a > 0.0) {
                (*gI)[k] += cI * (4.0 / 3.0 * dm73 * drc - dm43 / (3.0 * rc[k] * rc[k]));
            }
        }
        if (a == 0.0) {
            // Segment starts at r=0 (must have ta==0): D_0 = dt^2 / b
            D += sig * dt;
            if (gD) (*gD)[k+1] += -(dt * dt) / (b * b);
        } else {
            double rat = d / a;
            double L = std::log1p(rat);
            double Dk;
            if (std::abs(rat) < 1e-4) {
                // Dk = dt * int_0^1 (ta + dt*s) / (a*(1+rat*s)) ds
                double x = rat;
                double s0 = 1.0 - x/2.0 + x*x/3.0 - x*x*x/4.0 + x*x*x*x/5.0 - x*x*x*x*x/6.0;
                double s1 = 0.5 - x/3.0 + x*x/4.0 - x*x*x/5.0 + x*x*x*x/6.0 - x*x*x*x*x/7.0;
                Dk = dt / a * (ta * s0 + dt * s1);
            } else {
                Dk = sig * ((ta - sig * a) * L + dt);
            }
            D += Dk;
            if (gD) {
                double J0 = 1.0 / (a * b);
                double J1, J2;
                if (std::abs(rat) < 1e-4) {
                    double x = rat, a2 = a * a;
                    J1 = (0.5 - (2.0/3.0)*x + 0.75*x*x - 0.8*x*x*x + (5.0/6.0)*x*x*x*x) / a2;
                    J2 = (1.0/3.0 - 0.5*x + 0.6*x*x - (4.0/6.0)*x*x*x + (5.0/7.0)*x*x*x*x) / a2;
                } else {
                    J1 = (L / d - 1.0 / b) / d;
                    J2 = (1.0 - 2.0 * a * L / d + a / b) / (d * d);
                }
                (*gD)[k+1] += -dt * (ta * J1 + dt * J2);
                (*gD)[k]   += -dt * (ta * (J0 - J1) + dt * (J1 - J2));
            }
        }
    }
    return D;
}

// Gauss-Legendre 4-point nodes and weights on [0, 1]
// Gauss-Legendre 4-point and 8-point nodes and weights on [0, 1]
static constexpr int NG = 4;
static constexpr double GL_X[NG] = {
    0.06943184420297371239, 0.33000947820757186760,
    0.66999052179242813240, 0.93056815579702628761
};
static constexpr double GL_W[NG] = {
    0.17392742256872692869, 0.32607257743127307131,
    0.32607257743127307131, 0.17392742256872692869
};
static constexpr int NG8 = 8;
static constexpr double GL8_X[NG8] = {
    0.01985507175123188416, 0.10166676129318663020,
    0.23723379504183550709, 0.40828267875217509753,
    0.59171732124782490247, 0.76276620495816449291,
    0.89833323870681336980, 0.98014492824876811584
};
static constexpr double GL8_W[NG8] = {
    0.05061426814518812958, 0.11119051722668723527,
    0.15685332293894364369, 0.18134189168918099148,
    0.18134189168918099148, 0.15685332293894364369,
    0.11119051722668723527, 0.05061426814518812958
};

// Piece energy and gradient wrt dirs[i] (projected onto tangent space) at midpoint OR 4-pt GL
inline double piece_energy_grad_dir(int N, const double* r0, const double* r1,
                                    Vec3* e, Vec3* gT, int nquad) {
    for (int i = 0; i < N; ++i) gT[i] = {0, 0, 0};
    double E = 0.0;
    if (nquad == 1) {
        double r[64];
        Vec3 X[64];
        for (int i = 0; i < N; ++i) {
            r[i] = 0.5 * (r0[i] + r1[i]);
            X[i] = e[i] * r[i];
        }
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                Vec3 d = X[i] - X[j];
                double d2 = d.norm2();
                if (d2 < 1e-26) return 1e18;
                double inv = 1.0 / std::sqrt(d2);
                double inv3 = inv / d2;
                E += inv;
                Vec3 f = d * inv3;
                gT[i] -= f * r[i];
                gT[j] += f * r[j];
            }
        }
    } else {
        double r[64];
        Vec3 X[64];
        const double* qx = (nquad == 8) ? GL8_X : GL_X;
        const double* qw = (nquad == 8) ? GL8_W : GL_W;
        int nq = (nquad == 8) ? NG8 : NG;
        for (int q = 0; q < nq; ++q) {
            double s = qx[q], w = qw[q];
            for (int i = 0; i < N; ++i) {
                r[i] = r0[i] + (r1[i] - r0[i]) * s;
                X[i] = e[i] * r[i];
            }
            for (int i = 0; i < N; ++i) {
                for (int j = i + 1; j < N; ++j) {
                    Vec3 d = X[i] - X[j];
                    double d2 = d.norm2();
                    if (d2 < 1e-26) return 1e18;
                    double inv = 1.0 / std::sqrt(d2);
                    double inv3 = w * inv / d2;
                    E += w * inv;
                    Vec3 f = d * inv3;
                    gT[i] -= f * r[i];
                    gT[j] += f * r[j];
                }
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        double dp = gT[i].dot(e[i]);
        gT[i] -= e[i] * dp;
    }
    return E;
}

inline double piece_energy_only(int N, const double* r0, const double* r1,
                                const Vec3* e, int nquad) {
    double E = 0.0;
    if (nquad == 1) {
        double r[64]; Vec3 X[64];
        for (int i = 0; i < N; ++i) { r[i] = 0.5*(r0[i]+r1[i]); X[i] = e[i]*r[i]; }
        for (int i = 0; i < N; ++i)
            for (int j = i+1; j < N; ++j) {
                double d2 = (X[i]-X[j]).norm2();
                if (d2 < 1e-26) return 1e18;
                E += 1.0 / std::sqrt(d2);
            }
    } else {
        double r[64]; Vec3 X[64];
        const double* qx = (nquad == 8) ? GL8_X : GL_X;
        const double* qw = (nquad == 8) ? GL8_W : GL_W;
        int nq = (nquad == 8) ? NG8 : NG;
        for (int q = 0; q < nq; ++q) {
            double s = qx[q], w = qw[q];
            for (int i = 0; i < N; ++i) { r[i] = r0[i] + (r1[i]-r0[i])*s; X[i] = e[i]*r[i]; }
            for (int i = 0; i < N; ++i)
                for (int j = i+1; j < N; ++j) {
                    double d2 = (X[i]-X[j]).norm2();
                    if (d2 < 1e-26) return 1e18;
                    E += w / std::sqrt(d2);
                }
        }
    }
    return E;
}

// Optimize angles of a single piece with Riemannian Barzilai-Borwein + backtracking
double relax_piece_angles(int N, const double* r0, const double* r1,
                          Vec3* e, int max_steps, int nquad, double gtol = 1e-11) {
    Vec3 g[64], g_new[64], pe[64], pg[64], enew[64];
    double E = piece_energy_grad_dir(N, r0, r1, e, g, nquad);
    if (E >= 1e17) return E;
    double step = 0.25;
    bool has_prev = false;
    for (int it = 0; it < max_steps; ++it) {
        double g2 = 0.0, gmax = 0.0;
        for (int i = 0; i < N; ++i) {
            double ni = g[i].norm2();
            g2 += ni;
            if (ni > gmax) gmax = ni;
        }
        if (std::sqrt(g2) < gtol) break;
        if (has_prev) {
            double sy = 0.0, ss = 0.0;
            for (int i = 0; i < N; ++i) {
                Vec3 s = e[i] - pe[i];
                Vec3 y = g[i] - pg[i];
                sy += s.dot(y);
                ss += s.norm2();
            }
            if (sy > 1e-22 && ss > 1e-26) {
                step = std::clamp(ss / sy, 1e-6, 10.0);
            }
        }
        double alpha = std::min(step, 0.45 / std::max(std::sqrt(gmax), 1e-12));
        bool ok = false;
        double Enew = E;
        for (int bt = 0; bt < 14; ++bt) {
            for (int i = 0; i < N; ++i) {
                enew[i] = e[i] - g[i] * alpha;
                enew[i].normalize();
            }
            Enew = piece_energy_grad_dir(N, r0, r1, enew, g_new, nquad);
            if (Enew <= E - 1e-15 * alpha * g2 || Enew < E) { ok = true; break; }
            alpha *= 0.35;
        }
        if (!ok) {
            if (Enew < E) {
                for (int i = 0; i < N; ++i) { pe[i] = e[i]; pg[i] = g[i]; e[i] = enew[i]; g[i] = g_new[i]; }
                E = Enew; has_prev = true;
            }
            break;
        }
        for (int i = 0; i < N; ++i) {
            pe[i] = e[i]; pg[i] = g[i];
            e[i] = enew[i]; g[i] = g_new[i];
        }
        E = Enew;
        has_prev = true;
    }
    return E;
}

static inline Vec3 rand_unit(std::mt19937_64& rng, bool planar) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Vec3 v(nd(rng), nd(rng), planar ? 0.0 : nd(rng));
    if (v.norm2() < 1e-12) v = {1, 0, 0};
    v.normalize();
    return v;
}

static inline Vec3 rot_axis(const Vec3& v, const Vec3& axis, double ang) {
    double c = std::cos(ang), s = std::sin(ang);
    double dp = axis.dot(v);
    Vec3 cr(axis.y*v.z - axis.z*v.y, axis.z*v.x - axis.x*v.z, axis.x*v.y - axis.y*v.x);
    return v*c + cr*s + axis*(dp*(1.0-c));
}

// Get [r0, r1] endpoints for piece k respecting sgn
inline void piece_radii(const State& st, int k, double* r0, double* r1) {
    int N = st.N;
    for (int i = 0; i < N; ++i) {
        int b = st.bins[k*N + i];
        int8_t sg = st.sgn[k*N + i];
        if (sg > 0) { r0[i] = st.R[b]; r1[i] = st.R[b+1]; }
        else        { r0[i] = st.R[b+1]; r1[i] = st.R[b]; }
    }
}

// Global multi-start angle optimizer for a single piece
double optimize_piece_global(int N, const double* r0, const double* r1,
                             Vec3* best_e, int n_restarts, int n_kicks, int steps,
                             int nquad, std::mt19937_64& rng,
                             const Vec3* seed_alt = nullptr) {
    bool planar = (N == 3);
    double best_E = relax_piece_angles(N, r0, r1, best_e, steps, nquad);
    Vec3 cand[64];
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (seed_alt) {
        for (int i = 0; i < N; ++i) cand[i] = seed_alt[i];
        double Ec = relax_piece_angles(N, r0, r1, cand, steps, nquad);
        if (Ec < best_E) { best_E = Ec; for (int i=0;i<N;++i) best_e[i]=cand[i]; }
    }
    for (int r = 0; r < n_restarts; ++r) {
        for (int i = 0; i < N; ++i) cand[i] = rand_unit(rng, planar);
        double Ec = relax_piece_angles(N, r0, r1, cand, steps, nquad);
        if (Ec < best_E) { best_E = Ec; for (int i=0;i<N;++i) best_e[i]=cand[i]; }
    }
    // Perturbation kicks: shell rotations, direction swaps, random shakes
    for (int kk = 0; kk < n_kicks; ++kk) {
        for (int i = 0; i < N; ++i) cand[i] = best_e[i];
        int mode = kk % 3;
        if (mode == 0 && !planar && N >= 4) {
            // Rotate inner m electrons rigidly around random axis!
            int m = 1 + (int)(u01(rng) * (N - 2));
            Vec3 ax = rand_unit(rng, false);
            double ang = (2.0 * u01(rng) - 1.0) * PI;
            // Sort indices by midpoint radius
            int ord[64];
            for (int i = 0; i < N; ++i) ord[i] = i;
            std::sort(ord, ord + N, [&](int a, int b) {
                return (r0[a]+r1[a]) < (r0[b]+r1[b]);
            });
            for (int j = 0; j < m; ++j) cand[ord[j]] = rot_axis(cand[ord[j]], ax, ang);
        } else if (mode == 1 && N >= 3) {
            // Swap directions of 2 random electrons
            int a = (int)(u01(rng) * N);
            int b = (int)(u01(rng) * N);
            if (a != b) std::swap(cand[a], cand[b]);
        } else {
            // Shake a few electrons
            int cnt = std::max(1, N / 5);
            for (int c = 0; c < cnt; ++c) {
                int a = (int)(u01(rng) * N);
                cand[a] = cand[a] + rand_unit(rng, planar) * (0.2 + 0.8 * u01(rng));
                cand[a].normalize();
            }
        }
        double Ec = relax_piece_angles(N, r0, r1, cand, steps, nquad);
        if (Ec < best_E - 1e-13) {
            best_E = Ec;
            for (int i = 0; i < N; ++i) best_e[i] = cand[i];
        }
    }
    return best_E;
}

double optimize_all_angles(State& st, int n_restarts, int n_kicks, int steps,
                           int nquad, uint64_t seed, bool continuation = true) {
    int M = st.M, N = st.N;
    double E_tot = 0.0;
    #pragma omp parallel for reduction(+:E_tot) schedule(dynamic, 4)
    for (int k = 0; k < M; ++k) {
        std::mt19937_64 rng(seed ^ (0x9e3779b97f4a7c15ULL * (k + 1)));
        double r0[64], r1[64];
        piece_radii(st, k, r0, r1);
        double ek = optimize_piece_global(N, r0, r1, &st.dirs[k*N],
                                          n_restarts, n_kicks, steps, nquad, rng);
        E_tot += ek;
    }
    if (continuation && M > 1) {
        // Forward and backward sweeps passing neighbor optimal angles
        double r0[64], r1[64], E_sw;
        Vec3 cand[64];
        for (int dir = 0; dir < 2; ++dir) {
            int start = (dir == 0) ? 1 : M - 2;
            int end   = (dir == 0) ? M : -1;
            int step  = (dir == 0) ? 1 : -1;
            for (int k = start; k != end; k += step) {
                int kn = k - step;
                piece_radii(st, k, r0, r1);
                double Ecur = piece_energy_only(N, r0, r1, &st.dirs[k*N], nquad);
                for (int i = 0; i < N; ++i) cand[i] = st.dirs[kn*N + i];
                double Ec = relax_piece_angles(N, r0, r1, cand, steps, nquad);
                if (Ec < Ecur - 1e-13) {
                    for (int i = 0; i < N; ++i) st.dirs[k*N + i] = cand[i];
                }
            }
        }
        E_sw = 0.0;
        #pragma omp parallel for reduction(+:E_sw)
        for (int k = 0; k < M; ++k) {
            double rr0[64], rr1[64];
            piece_radii(st, k, rr0, rr1);
            E_sw += piece_energy_only(N, rr0, rr1, &st.dirs[k*N], nquad);
        }
        E_tot = E_sw;
    }
    return E_tot / M;
}

double eval_total(const State& st, int nquad, double& D, double& E, double& I) {
    eval_DI(st, D, I);
    int M = st.M, N = st.N;
    double Es = 0.0;
    #pragma omp parallel for reduction(+:Es)
    for (int k = 0; k < M; ++k) {
        double r0[64], r1[64];
        piece_radii(st, k, r0, r1);
        Es += piece_energy_only(N, r0, r1, &st.dirs[k*N], nquad);
    }
    E = Es / M;
    return (D - E) / I;
}

// Exact Jonker-Volgenant / Hungarian O(n^3) minimum-cost linear assignment
// Cost matrix C is n x n, row-major. Returns col assignment p[row] = col.
std::vector<int> hungarian(int n, const std::vector<double>& C) {
    const double INF = 1e300;
    std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);
    std::vector<int> p(n + 1, 0), way(n + 1, 0);
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(n + 1, INF);
        std::vector<uint8_t> used(n + 1, 0);
        do {
            used[j0] = 1;
            int i0 = p[j0], j1 = 0;
            double delta = INF;
            const double* row = &C[(i0 - 1) * n];
            for (int j = 1; j <= n; ++j) {
                if (!used[j]) {
                    double cur = row[j - 1] - u[i0] - v[j];
                    if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                    if (minv[j] < delta) { delta = minv[j]; j1 = j; }
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else         { minv[j] -= delta; }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0);
    }
    std::vector<int> ans(n, 0);
    for (int j = 1; j <= n; ++j) ans[p[j] - 1] = j - 1;
    return ans;
}

// Hungarian sweep: either layer-by-layer (mode=0) or random cross-layer slices (mode=1)
int hungarian_pass(State& st, int mode, int n_slices, uint64_t seed) {
    int M = st.M, N = st.N;
    std::vector<double> rm(st.K);
    for (int b = 0; b < st.K; ++b) rm[b] = 0.5 * (st.R[b] + st.R[b+1]);
    std::mt19937_64 rng(seed);
    std::vector<double> C((size_t)M * M);
    int total_moved = 0;
    int ns = (mode == 0) ? N : n_slices;
    for (int sl = 0; sl < ns; ++sl) {
        std::vector<int> slot(M);
        if (mode == 0) {
            std::fill(slot.begin(), slot.end(), sl);
        } else {
            // Pick one slot per piece (mix of full-random and nearby-pair slices!)
            int base = sl % N;
            for (int k = 0; k < M; ++k) {
                if ((sl / N) % 2 == 0) slot[k] = (int)(rng() % N);
                else slot[k] = (base + (int)(rng() % 2)) % N;
            }
        }
        std::vector<int> pool_bins(M);
        std::vector<int8_t> pool_sgn(M);
        for (int k = 0; k < M; ++k) {
            pool_bins[k] = st.bins[k*N + slot[k]];
            pool_sgn[k] = st.sgn[k*N + slot[k]];
        }
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < M; ++k) {
            int s = slot[k];
            Vec3 ei = st.dirs[k*N + s];
            Vec3 xo[64];
            double r2o[64], doto[64];
            int cnt = 0;
            for (int p = 0; p < N; ++p) {
                if (p == s) continue;
                Vec3 x = st.dirs[k*N + p] * rm[st.bins[k*N + p]];
                xo[cnt] = x;
                r2o[cnt] = x.norm2();
                doto[cnt] = ei.dot(x);
                cnt++;
            }
            double* row = &C[(size_t)k * M];
            for (int j = 0; j < M; ++j) {
                double rj = rm[pool_bins[j]];
                double rj2 = rj * rj;
                double sum = 0.0;
                for (int p = 0; p < cnt; ++p) {
                    double d2 = rj2 - 2.0 * rj * doto[p] + r2o[p];
                    sum += 1.0 / std::sqrt(std::max(d2, 1e-24));
                }
                row[j] = sum;
            }
        }
        std::vector<int> assign = hungarian(M, C);
        int moved = 0;
        for (int k = 0; k < M; ++k) {
            int j = assign[k];
            if (pool_bins[j] != st.bins[k*N + slot[k]]) moved++;
            st.bins[k*N + slot[k]] = pool_bins[j];
            st.sgn[k*N + slot[k]] = pool_sgn[j];
        }
        total_moved += moved;
    }
    return total_moved;
}


// Fast O(M * W^2) overlapping-window layer Hungarian for large M (e.g. M=4096..6666)!
int hungarian_banded_pass(State& st, int win, int stride, uint64_t seed) {
    int M = st.M, N = st.N;
    if (win >= M) return hungarian_pass(st, 0, N, seed);
    std::vector<double> rm(st.K);
    for (int b = 0; b < st.K; ++b) rm[b] = 0.5 * (st.R[b] + st.R[b+1]);
    std::mt19937_64 rng(seed);
    int total_moved = 0;
    for (int sl = 0; sl < N; ++sl) {
        // Order pieces by their current bin in slot sl so adjacent radii compete!
        std::vector<int> ord(M);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return st.bins[a*N + sl] < st.bins[b*N + sl];
        });
        int off = (int)(rng() % std::max(1, stride));
        for (int start = -off; start < M; start += stride) {
            int lo = std::max(0, start), hi = std::min(M, start + win);
            int w = hi - lo;
            if (w < 2) continue;
            std::vector<int> pool_bins(w);
            std::vector<int8_t> pool_sgn(w);
            for (int a = 0; a < w; ++a) {
                int k = ord[lo + a];
                pool_bins[a] = st.bins[k*N + sl];
                pool_sgn[a]  = st.sgn[k*N + sl];
            }
            std::vector<double> C((size_t)w * w);
            #pragma omp parallel for schedule(static) if(w >= 64)
            for (int a = 0; a < w; ++a) {
                int k = ord[lo + a];
                Vec3 ei = st.dirs[k*N + sl];
                Vec3 xo[64]; double r2o[64], doto[64]; int cnt = 0;
                for (int p = 0; p < N; ++p) {
                    if (p == sl) continue;
                    Vec3 x = st.dirs[k*N + p] * rm[st.bins[k*N + p]];
                    xo[cnt] = x; r2o[cnt] = x.norm2(); doto[cnt] = ei.dot(x); cnt++;
                }
                double* row = &C[(size_t)a * w];
                for (int j = 0; j < w; ++j) {
                    double rj = rm[pool_bins[j]], rj2 = rj * rj, sum = 0.0;
                    for (int p = 0; p < cnt; ++p) {
                        double d2 = rj2 - 2.0 * rj * doto[p] + r2o[p];
                        sum += 1.0 / std::sqrt(std::max(d2, 1e-24));
                    }
                    row[j] = sum;
                }
            }
            std::vector<int> assign = hungarian(w, C);
            for (int a = 0; a < w; ++a) {
                int k = ord[lo + a];
                int j = assign[a];
                if (pool_bins[j] != st.bins[k*N + sl]) total_moved++;
                st.bins[k*N + sl] = pool_bins[j];
                st.sgn[k*N + sl]  = pool_sgn[j];
            }
        }
    }
    return total_moved;
}

// Simulated Annealing cross-layer 2-opt swaps WITH live angle relaxation!
// (Fastest way to discover completely new non-SGS / cross-shell topologies!)
int sa_swaps(State& st, int n_iters, double T_start, double T_end,
             int rel_steps, int nquad, uint64_t seed) {
    int M = st.M, N = st.N;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> piece_E(M);
    for (int k = 0; k < M; ++k) {
        double r0[64], r1[64];
        piece_radii(st, k, r0, r1);
        piece_E[k] = piece_energy_only(N, r0, r1, &st.dirs[k*N], nquad);
    }
    int accepted = 0;
    double r0a[64], r1a[64], r0b[64], r1b[64];
    Vec3 ea[64], eb[64];
    for (int it = 0; it < n_iters; ++it) {
        double frac = (double)it / std::max(1, n_iters - 1);
        double Temp = T_start * std::pow(T_end / T_start, frac);
        int k1 = (int)(rng() % M);
        int k2 = (int)(rng() % M);
        if (k1 == k2) continue;
        int i1 = (int)(rng() % N);
        int i2;
        if (it % 2 == 0) i2 = i1;
        else i2 = (int)(rng() % N);
        // Swap bins (and optionally test swapping directions too!)
        int b1 = st.bins[k1*N + i1], b2 = st.bins[k2*N + i2];
        if (b1 == b2) continue;
        std::swap(st.bins[k1*N + i1], st.bins[k2*N + i2]);
        std::swap(st.sgn[k1*N + i1], st.sgn[k2*N + i2]);
        piece_radii(st, k1, r0a, r1a);
        piece_radii(st, k2, r0b, r1b);
        for (int i = 0; i < N; ++i) { ea[i] = st.dirs[k1*N + i]; eb[i] = st.dirs[k2*N + i]; }
        double Ea = relax_piece_angles(N, r0a, r1a, ea, rel_steps, nquad, 1e-8);
        double Eb = relax_piece_angles(N, r0b, r1b, eb, rel_steps, nquad, 1e-8);
        double dE = (Ea + Eb) - (piece_E[k1] + piece_E[k2]);
        if (dE <= 0.0 || (Temp > 0.0 && u01(rng) < std::exp(-dE / Temp))) {
            piece_E[k1] = Ea;
            piece_E[k2] = Eb;
            for (int i = 0; i < N; ++i) { st.dirs[k1*N + i] = ea[i]; st.dirs[k2*N + i] = eb[i]; }
            accepted++;
        } else {
            std::swap(st.bins[k1*N + i1], st.bins[k2*N + i2]);
            std::swap(st.sgn[k1*N + i1], st.sgn[k2*N + i2]);
        }
    }
    return accepted;
}

// Compute -lambda and gradient wrt z (dR_k = exp(z_k), R[0] fixed, R[K]=1)
double eval_obj_grad_R(State& st, const std::vector<double>& z, double r_core,
                       int nquad, std::vector<double>& gz_out,
                       double& D, double& E, double& I) {
    int K = st.K, M = st.M, N = st.N;
    double zmax = *std::max_element(z.begin(), z.end());
    std::vector<double> p(K);
    double S = 0.0;
    for (int k = 0; k < K; ++k) { p[k] = std::exp(z[k] - zmax); S += p[k]; }
    double invS = 1.0 / S;
    double scale = 1.0 - r_core;
    st.R[0] = r_core;
    double acc = r_core;
    for (int k = 0; k < K; ++k) {
        p[k] *= invS;
        acc += scale * p[k];
        st.R[k+1] = acc;
    }
    st.R[K] = 1.0;

    std::vector<double> gD, gI;
    eval_DI(st, D, I, &gD, &gI);

    // Parallel E and gE wrt R
    int nth = omp_get_max_threads();
    std::vector<std::vector<double>> gE_loc(nth, std::vector<double>(K + 1, 0.0));
    double Es = 0.0;
    #pragma omp parallel reduction(+:Es)
    {
        int tid = omp_get_thread_num();
        auto& gEl = gE_loc[tid];
        double r0[64], r1[64], r[64], gr[64];
        Vec3 X[64];
        #pragma omp for schedule(static)
        for (int k = 0; k < M; ++k) {
            const Vec3* e = &st.dirs[k*N];
            piece_radii(st, k, r0, r1);
            if (nquad == 1) {
                for (int i = 0; i < N; ++i) { r[i] = 0.5*(r0[i]+r1[i]); X[i] = e[i]*r[i]; gr[i] = 0.0; }
                for (int i = 0; i < N; ++i) {
                    for (int j = i+1; j < N; ++j) {
                        Vec3 d = X[i] - X[j];
                        double d2 = d.norm2();
                        double inv = 1.0 / std::sqrt(d2);
                        double inv3 = inv / d2;
                        Es += inv;
                        Vec3 f = d * inv3;
                        gr[i] -= f.dot(e[i]);
                        gr[j] += f.dot(e[j]);
                    }
                }
                for (int i = 0; i < N; ++i) {
                    int b = st.bins[k*N + i];
                    double c = 0.5 * gr[i] / M;
                    gEl[b] += c;
                    gEl[b+1] += c;
                }
            } else {
                double gr0[64] = {0}, gr1[64] = {0};
                for (int q = 0; q < nquad; ++q) {
                    double s = GL_X[q], w = GL_W[q];
                    for (int i = 0; i < N; ++i) { r[i] = r0[i]+(r1[i]-r0[i])*s; X[i] = e[i]*r[i]; gr[i] = 0.0; }
                    for (int i = 0; i < N; ++i) {
                        for (int j = i+1; j < N; ++j) {
                            Vec3 d = X[i] - X[j];
                            double d2 = d.norm2();
                            double inv = 1.0 / std::sqrt(d2);
                            double inv3 = w * inv / d2;
                            Es += w * inv;
                            Vec3 f = d * inv3;
                            gr[i] -= f.dot(e[i]);
                            gr[j] += f.dot(e[j]);
                        }
                    }
                    for (int i = 0; i < N; ++i) {
                        gr0[i] += (1.0 - s) * gr[i];
                        gr1[i] += s * gr[i];
                    }
                }
                for (int i = 0; i < N; ++i) {
                    int b = st.bins[k*N + i];
                    if (st.sgn[k*N + i] > 0) {
                        gEl[b]   += gr0[i] / M;
                        gEl[b+1] += gr1[i] / M;
                    } else {
                        gEl[b+1] += gr0[i] / M;
                        gEl[b]   += gr1[i] / M;
                    }
                }
            }
        }
    }
    E = Es / M;
    std::vector<double> gR(K + 1, 0.0);
    double lam = (D - E) / I;
    for (int k = 0; k <= K; ++k) {
        double gEk = 0.0;
        for (int t = 0; t < nth; ++t) gEk += gE_loc[t][k];
        gR[k] = ((gD[k] - gEk) - lam * gI[k]) / I;
    }
    // gp[j] = scale * sum_{k=j+1}^K gR[k]
    std::vector<double> gp(K, 0.0);
    double rsum = 0.0;
    for (int j = K - 1; j >= 0; --j) {
        rsum += gR[j+1];
        gp[j] = scale * rsum;
    }
    double p_dot_gp = 0.0;
    for (int j = 0; j < K; ++j) p_dot_gp += p[j] * gp[j];
    gz_out.resize(K);
    for (int j = 0; j < K; ++j) gz_out[j] = -p[j] * (gp[j] - p_dot_gp);
    return -lam;
}

// Clean L-BFGS optimizer for R (z = log dR)
double optimize_R_lbfgs(State& st, int max_iter, int nquad, double r_core = 0.0, int m_hist = 20) {
    int K = st.K;
    std::vector<double> z(K), g(K), z_new(K), g_new(K);
    double zmean = 0.0;
    for (int k = 0; k < K; ++k) {
        z[k] = std::log(std::max(st.R[k+1] - st.R[k], 1e-12));
        zmean += z[k];
    }
    zmean /= K;
    for (int k = 0; k < K; ++k) z[k] -= zmean;

    double D, E, I;
    double f = eval_obj_grad_R(st, z, r_core, nquad, g, D, E, I);
    std::vector<std::vector<double>> S_hist, Y_hist;
    std::vector<double> rho_hist;
    if (m_hist < 40) m_hist = 40;

    for (int it = 0; it < max_iter; ++it) {
        double gnorm = 0.0;
        for (int k = 0; k < K; ++k) gnorm += g[k]*g[k];
        gnorm = std::sqrt(gnorm);
        if (gnorm < 1e-11) break;

        // Two-loop L-BFGS direction
        std::vector<double> q = g;
        int hm = (int)S_hist.size();
        std::vector<double> alpha(hm, 0.0);
        for (int j = hm - 1; j >= 0; --j) {
            double dp = 0.0;
            for (int k = 0; k < K; ++k) dp += S_hist[j][k] * q[k];
            alpha[j] = rho_hist[j] * dp;
            for (int k = 0; k < K; ++k) q[k] -= alpha[j] * Y_hist[j][k];
        }
        double gamma = (it == 0) ? (0.1 / std::max(gnorm, 1e-6)) : 1.0;
        if (hm > 0) {
            double sy = 0.0, yy = 0.0;
            for (int k = 0; k < K; ++k) {
                sy += S_hist.back()[k] * Y_hist.back()[k];
                yy += Y_hist.back()[k] * Y_hist.back()[k];
            }
            if (yy > 1e-24 && sy > 1e-24) gamma = sy / yy;
        }
        std::vector<double> dir(K);
        for (int k = 0; k < K; ++k) dir[k] = gamma * q[k];
        for (int j = 0; j < hm; ++j) {
            double dp = 0.0;
            for (int k = 0; k < K; ++k) dp += Y_hist[j][k] * dir[k];
            double beta = rho_hist[j] * dp;
            for (int k = 0; k < K; ++k) dir[k] += S_hist[j][k] * (alpha[j] - beta);
        }
        double dg = 0.0;
        for (int k = 0; k < K; ++k) { dir[k] = -dir[k]; dg += dir[k] * g[k]; }
        if (dg >= 0.0) {
            S_hist.clear(); Y_hist.clear(); rho_hist.clear();
            for (int k = 0; k < K; ++k) dir[k] = -g[k];
            dg = -gnorm * gnorm;
        }
        // Clip max step in log-space for safety
        double dmax = 0.0;
        for (int k = 0; k < K; ++k) dmax = std::max(dmax, std::abs(dir[k]));
        double step = (dmax > 2.0) ? (2.0 / dmax) : 1.0;
        bool ok = false;
        double fn = f;
        for (int ls = 0; ls < 18; ++ls) {
            for (int k = 0; k < K; ++k) z_new[k] = z[k] + step * dir[k];
            fn = eval_obj_grad_R(st, z_new, r_core, nquad, g_new, D, E, I);
            if (std::isfinite(fn) && fn <= f + 1e-4 * step * dg) { ok = true; break; }
            step *= 0.4;
        }
        if (!ok) break;
        std::vector<double> sk(K), yk(K);
        double sy = 0.0;
        for (int k = 0; k < K; ++k) {
            sk[k] = z_new[k] - z[k];
            yk[k] = g_new[k] - g[k];
            sy += sk[k] * yk[k];
        }
        if (sy > 1e-22) {
            if ((int)S_hist.size() == m_hist) {
                S_hist.erase(S_hist.begin());
                Y_hist.erase(Y_hist.begin());
                rho_hist.erase(rho_hist.begin());
            }
            S_hist.push_back(std::move(sk));
            Y_hist.push_back(std::move(yk));
            rho_hist.push_back(1.0 / sy);
        }
        z.swap(z_new); g.swap(g_new);
        double df = f - fn;
        f = fn;
        if (df < 1e-16) break;
    }
    // Restore exact best R
    eval_obj_grad_R(st, z, r_core, nquad, g, D, E, I);
    return -f;
}

void init_density(State& st, const std::string& kind) {
    int K = st.K, N = st.N;
    st.T.resize(K + 1);
    for (int k = 0; k <= K; ++k) st.T[k] = (double)N * k / K;
    st.R.resize(K + 1);
    int ng = 200000;
    double rmax = (kind == "compact") ? 1.0 : (kind == "gauss" ? 10.0 : ((kind.rfind("pow",0)==0 || kind.rfind("core_tail",0)==0 || kind.rfind("er0",0)==0 || kind=="n10_2sh" || kind=="n60_3sh") ? 120.0 : 40.0));
    std::vector<double> rg(ng + 1), cum(ng + 1, 0.0);
    for (int i = 0; i <= ng; ++i) rg[i] = rmax * i / ng;
    auto rho_fn = [&](double r) -> double {
        if (kind == "sqrtr_exp") return std::sqrt(r) * std::exp(-r);
        if (kind == "r_exp")     return r * std::exp(-r);
        if (kind == "exp")       return std::exp(-r);
        if (kind == "gauss")     return std::exp(-r * r);
        if (kind == "compact")   return std::pow(r, 0.3) * std::pow(1.0 - r, 3.0);
        if (kind == "pow5")      return std::pow(1.0 + r, -5.0);
        if (kind == "pow4")      return std::pow(1.0 + r, -4.0);
        if (kind == "core_tail") return std::exp(-r) + 0.005 * std::exp(-r / 5.0);
        if (kind == "er04")      return std::exp(-std::pow(r, 0.4));
        if (kind == "er03")      return std::exp(-std::pow(r, 0.3));
        if (kind == "er05")      return std::exp(-std::pow(r, 0.5));
        if (kind == "er06")      return std::exp(-std::pow(r, 0.6));
        if (kind == "pow35")     return std::pow(1.0 + r, -3.5);
        if (kind == "pow6")      return std::pow(1.0 + r, -6.0);
        if (kind == "core_tail_h") return std::exp(-r) + 0.02 * std::exp(-r / 8.0);
        if (kind == "core_tail_l") return std::exp(-r) + 0.001 * std::exp(-r / 4.0);
        if (kind == "core_tail_2") return std::exp(-r) + 0.01 * std::exp(-r / 10.0);
        if (kind == "core_tail_3") return std::exp(-r) + 0.003 * std::exp(-r / 12.0);
        if (kind == "n10_2sh")   return std::exp(-2.0 * r) + 0.008 * r * r * std::exp(-r / 2.5);
        if (kind == "n60_3sh")   return std::exp(-1.5 * r) + 0.05 * std::exp(-0.4 * r) + 0.002 * std::exp(-0.12 * r);
        if (kind == "shell")     return (0.3 + 2.0*r*r*std::exp(-2.0*r)) * std::pow(std::max(0.0, 1.0 - r/40.0), 3.0);
        return std::sqrt(r) * std::exp(-r);
    };
    for (int i = 1; i <= ng; ++i) {
        double r0 = rg[i-1], r1 = rg[i];
        double f0 = 4*PI*r0*r0*rho_fn(r0);
        double f1 = 4*PI*r1*r1*rho_fn(r1);
        cum[i] = cum[i-1] + 0.5*(f0+f1)*(r1-r0);
    }
    double tot = cum[ng];
    for (int i = 0; i <= ng; ++i) cum[i] *= (double)N / tot;
    int j = 0;
    st.R[0] = 0.0;
    for (int k = 1; k < K; ++k) {
        double t = st.T[k];
        while (j + 1 < ng && cum[j+1] < t) j++;
        double frac = (t - cum[j]) / std::max(cum[j+1] - cum[j], 1e-30);
        st.R[k] = (rg[j] + frac * (rg[j+1] - rg[j])) / rmax;
    }
    st.R[K] = 1.0;
}

void init_coupling(State& st, const std::string& pattern, uint64_t seed) {
    int N = st.N, M = st.M;
    st.bins.assign((size_t)M * N, 0);
    st.sgn.assign((size_t)M * N, 1);
    st.dirs.resize((size_t)M * N);
    std::mt19937_64 rng(seed);
    bool planar = (N == 3);
    if (pattern == "rand") {
        std::vector<int> perm(N * M);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < M; ++k)
            for (int i = 0; i < N; ++i) {
                st.bins[k*N + i] = perm[k*N + i];
                st.sgn[k*N + i] = (rng() % 2 == 0) ? 1 : -1;
            }
    } else if (pattern == "block_rand") {
        for (int i = 0; i < N; ++i) {
            std::vector<int> perm(M);
            std::iota(perm.begin(), perm.end(), i * M);
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int k = 0; k < M; ++k) {
                st.bins[k*N + i] = perm[k];
                st.sgn[k*N + i] = (rng() % 2 == 0) ? 1 : -1;
            }
        }
    } else {
        for (int i = 0; i < N; ++i) {
            bool fl = false;
            if (pattern == "sgs") fl = (i % 2 == 1);
            else if (pattern == "sgs_flip") fl = (i % 2 == 1) || (i == N - 1);
            else if (pattern == "all_fwd") fl = false;
            else if (pattern == "alt_rev") fl = (i % 2 == 0);
            else if (pattern == "half_rev") fl = (i >= N / 2);
            else if (pattern == "outer_rev") fl = (i == N - 1);
            else if (pattern == "pair2_flip") fl = ((i / 2) % 2 == 1);
            else if (pattern == "pair3_flip") fl = ((i / 3) % 2 == 1);
            else if (pattern == "pair4_flip") fl = ((i / 4) % 2 == 1);
            else if (pattern == "pair5_flip") fl = ((i / 5) % 2 == 1);
            else if (pattern == "pair6_flip") fl = ((i / 6) % 2 == 1);
            else if (pattern == "pair8_flip") fl = ((i / 8) % 2 == 1);
            else if (pattern == "pair10_flip") fl = ((i / 10) % 2 == 1);
            else if (pattern == "pair12_flip") fl = ((i / 12) % 2 == 1);
            else if (pattern == "pair15_flip") fl = ((i / 15) % 2 == 1);
            else if (pattern == "pair20_flip") fl = ((i / 20) % 2 == 1);
            else if (pattern == "pair30_flip") fl = ((i / 30) % 2 == 1);
            else if (pattern == "pair2_rev") fl = ((i / 2) % 2 == 0);
            else if (pattern == "pair3_sgs") fl = ((i % 3) == 1);
            else if (pattern == "sgs_pair2") fl = ((i % 2 == 1) != ((i / 4) % 2 == 1));
            else if (pattern == "half_sgs") fl = ((i >= N / 2) != (i % 2 == 1));
            else if (pattern == "rand_flips") fl = (rng() % 2 == 0);
            else if (pattern == "first_rev") fl = (i == 0) || (i % 2 == 0);
            int blk = i;
            if (pattern == "pair2_shift") { blk = (i % 2 == 0) ? (i / 2) : (N - 1 - i / 2); fl = (i % 2 == 1); }
            for (int k = 0; k < M; ++k) {
                if (fl) { st.bins[k*N + i] = (blk+1)*M - 1 - k; st.sgn[k*N + i] = -1; }
                else    { st.bins[k*N + i] = blk*M + k;         st.sgn[k*N + i] = +1; }
            }
        }
    }
    for (size_t idx = 0; idx < st.dirs.size(); ++idx) st.dirs[idx] = rand_unit(rng, planar);
}

void save_state(const State& st, const std::string& path) {
    std::ofstream out(path);
    out << std::setprecision(17);
    out << st.N << " " << st.M << " " << st.K << "\n";
    for (int k = 0; k <= st.K; ++k) out << st.R[k] << (k == st.K ? "\n" : " ");
    for (int k = 0; k < st.M; ++k) {
        for (int i = 0; i < st.N; ++i)
            out << st.bins[k*st.N + i] << " " << (int)st.sgn[k*st.N + i] << " "
                << st.dirs[k*st.N + i].x << " " << st.dirs[k*st.N + i].y << " " << st.dirs[k*st.N + i].z
                << (i + 1 == st.N ? "\n" : " ");
    }
}

bool load_state(State& st, const std::string& path) {
    std::ifstream in(path);
    if (!in) return false;
    in >> st.N >> st.M >> st.K;
    st.T.resize(st.K + 1);
    for (int k = 0; k <= st.K; ++k) st.T[k] = (double)st.N * k / st.K;
    st.R.resize(st.K + 1);
    for (int k = 0; k <= st.K; ++k) in >> st.R[k];
    st.bins.resize((size_t)st.M * st.N);
    st.sgn.resize((size_t)st.M * st.N);
    st.dirs.resize((size_t)st.M * st.N);
    for (int k = 0; k < st.M; ++k) {
        for (int i = 0; i < st.N; ++i) {
            int sg;
            in >> st.bins[k*st.N + i] >> sg
               >> st.dirs[k*st.N + i].x >> st.dirs[k*st.N + i].y >> st.dirs[k*st.N + i].z;
            st.sgn[k*st.N + i] = (int8_t)sg;
            st.dirs[k*st.N + i].normalize();
        }
    }
    return true;
}

// Upsample a converged state (N, M) -> (N, M_new = fac * M) keeping exact topology!
State upsample_state(const State& old, int fac) {
    State nw;
    nw.N = old.N;
    nw.M = old.M * fac;
    nw.K = nw.N * nw.M;
    nw.T.resize(nw.K + 1);
    for (int k = 0; k <= nw.K; ++k) nw.T[k] = (double)nw.N * k / nw.K;
    nw.R.resize(nw.K + 1);
    for (int k = 0; k <= nw.K; ++k) {
        double pos = (double)k / fac;
        int i0 = std::min(old.K - 1, (int)pos);
        double frac = pos - i0;
        nw.R[k] = old.R[i0] + frac * (old.R[i0+1] - old.R[i0]);
    }
    nw.R[0] = old.R[0];
    nw.R[nw.K] = old.R[old.K];
    nw.bins.resize((size_t)nw.M * nw.N);
    nw.sgn.resize((size_t)nw.M * nw.N);
    nw.dirs.resize((size_t)nw.M * nw.N);
    for (int k = 0; k < old.M; ++k) {
        for (int f = 0; f < fac; ++f) {
            int nk = k * fac + f;
            for (int i = 0; i < old.N; ++i) {
                int ob = old.bins[k*old.N + i];
                int8_t sg = old.sgn[k*old.N + i];
                nw.bins[nk*nw.N + i] = (sg > 0) ? (ob * fac + f) : (ob * fac + fac - 1 - f);
                nw.sgn[nk*nw.N + i] = sg;
                nw.dirs[nk*nw.N + i] = old.dirs[k*old.N + i];
            }
        }
    }
    return nw;
}

int main(int argc, char** argv) {
    int N = 3, M = 100, outer = 15, n_restarts = 8, n_kicks = 12, ang_steps = 120;
    int sa_iters = 0, r_iters = 100, upsample = 1, nquad = 1, final_quad = 4;
    int cross_slices = 8, mode_ang_only = 0, hung_max_m = 600, band_win = 192, r_iters_final = 0, skip_final_ang = 0;
    double sa_t0 = 1e-2, sa_t1 = 1e-6, r_core = 0.0;
    uint64_t seed = 42;
    std::string init_pat = "sgs_flip", init_rho = "sqrtr_exp", out_path = "", in_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() -> std::string { return (i+1 < argc) ? argv[++i] : ""; };
        if (a == "--N") N = std::stoi(nxt());
        else if (a == "--M") M = std::stoi(nxt());
        else if (a == "--outer") outer = std::stoi(nxt());
        else if (a == "--restarts") n_restarts = std::stoi(nxt());
        else if (a == "--kicks") n_kicks = std::stoi(nxt());
        else if (a == "--ang_steps") ang_steps = std::stoi(nxt());
        else if (a == "--sa") sa_iters = std::stoi(nxt());
        else if (a == "--sa_t0") sa_t0 = std::stod(nxt());
        else if (a == "--sa_t1") sa_t1 = std::stod(nxt());
        else if (a == "--r_iters") r_iters = std::stoi(nxt());
        else if (a == "--r_core") r_core = std::stod(nxt());
        else if (a == "--upsample") upsample = std::stoi(nxt());
        else if (a == "--nquad") nquad = std::stoi(nxt());
        else if (a == "--final_quad") final_quad = std::stoi(nxt());
        else if (a == "--cross") cross_slices = std::stoi(nxt());
        else if (a == "--hung_max_m") hung_max_m = std::stoi(nxt());
        else if (a == "--band_win") band_win = std::stoi(nxt());
        else if (a == "--r_iters_final") r_iters_final = std::stoi(nxt());
        else if (a == "--skip_final_ang") skip_final_ang = 1;
        else if (a == "--ang_only") mode_ang_only = 1;
        else if (a == "--seed") seed = std::stoull(nxt());
        else if (a == "--pattern") init_pat = nxt();
        else if (a == "--rho") init_rho = nxt();
        else if (a == "--in") in_path = nxt();
        else if (a == "--out") out_path = nxt();
    }

    State st;
    if (!in_path.empty()) {
        if (!load_state(st, in_path)) {
            std::cerr << "Failed to load " << in_path << "\n";
            return 1;
        }
        N = st.N; M = st.M;
        if (upsample > 1) {
            st = upsample_state(st, upsample);
            M = st.M;
            std::cout << "Upsampled to N=" << N << " M=" << M << " K=" << st.K << "\n";
        }
        if (r_core > 0.0 && st.R[0] == 0.0) {
            for (int k = 0; k <= st.K; ++k) st.R[k] = r_core + (1.0 - r_core) * st.R[k];
        }
    } else {
        st.N = N; st.M = M; st.K = N * M;
        init_density(st, init_rho);
        if (r_core > 0.0) {
            for (int k = 0; k <= st.K; ++k) st.R[k] = r_core + (1.0 - r_core) * st.R[k];
        }
        init_coupling(st, init_pat, seed);
    }

    double t0 = omp_get_wtime();
    double D, E, I;
    optimize_all_angles(st, n_restarts, n_kicks, ang_steps, nquad, seed, true);
    double lam = eval_total(st, nquad, D, E, I);
    std::cout << std::fixed << std::setprecision(12)
              << "[init] N=" << N << " M=" << M << " pat=" << init_pat
              << " rho=" << init_rho << " threads=" << omp_get_max_threads()
              << " lam=" << lam << " (D=" << D << " E=" << E << " I=" << I << ")"
              << " t=" << std::setprecision(2) << (omp_get_wtime()-t0) << "s\n" << std::flush;

    double best_lam = lam;
    State best_st = st;

    for (int it = 0; it < outer; ++it) {
        if (!mode_ang_only) {
            // 1. Per-layer exact Hungarian
            int mv0 = 0;
            if (hung_max_m > 0 && M <= hung_max_m) mv0 = hungarian_pass(st, 0, N, seed + 1000 * it + 1);
            else if (band_win > 0) mv0 = hungarian_banded_pass(st, band_win, std::max(1, band_win / 2), seed + 1000 * it + 1);
            // 2. Cross-layer exact Hungarian slices
            int mv1 = (cross_slices > 0 && hung_max_m > 0 && M <= hung_max_m) ? hungarian_pass(st, 1, cross_slices, seed + 1000 * it + 2) : 0;
            // 3. Optional Simulated Annealing cross-layer swaps with live angle relax
            int acc = 0;
            if (sa_iters > 0 && it < outer - 1) {
                double t_cur = sa_t0 * std::pow(sa_t1 / sa_t0, (double)it / std::max(1, outer - 2));
                acc = sa_swaps(st, sa_iters, t_cur, t_cur * 0.2, 20, nquad, seed + 1000 * it + 3);
            }
            // Extra shell-boundary flip check on top of cross-layer Hungarian!
            optimize_all_angles(st, std::max(1, n_restarts / 2), n_kicks, ang_steps, nquad, seed + 1000*it + 4, true);
            if (r_iters > 0) {
                optimize_R_lbfgs(st, r_iters, nquad, r_core);
            }
            optimize_all_angles(st, std::max(1, n_restarts / 2), n_kicks, ang_steps, nquad, seed + 1000*it + 5, true);
            lam = eval_total(st, nquad, D, E, I);
            std::cout << std::fixed << std::setprecision(12)
                      << "[it " << std::setw(2) << it << "] lam=" << lam
                      << " mv=(" << mv0 << "," << mv1 << ") sa_acc=" << acc
                      << " R1=" << std::scientific << std::setprecision(2) << st.R[1]
                      << " t=" << std::fixed << std::setprecision(1) << (omp_get_wtime()-t0) << "s\n" << std::flush;
        } else {
            optimize_all_angles(st, n_restarts, n_kicks, ang_steps, nquad, seed + 1000*it + 6, true);
            lam = eval_total(st, nquad, D, E, I);
            std::cout << std::fixed << std::setprecision(12)
                      << "[ang " << std::setw(2) << it << "] lam=" << lam
                      << " t=" << std::setprecision(1) << (omp_get_wtime()-t0) << "s\n" << std::flush;
        }
        if (lam > best_lam) {
            best_lam = lam; best_st = st;
            if (!out_path.empty()) save_state(best_st, out_path);
        }
    }

    // Final exact Gauss-Legendre polish of angles AND R!
    if (final_quad > 1) {
        st = best_st;
        int rf = (r_iters_final > 0) ? r_iters_final : r_iters;
        if (!skip_final_ang)
            optimize_all_angles(st, n_restarts, n_kicks, ang_steps + 60, final_quad, seed + 99999, true);
        if (!mode_ang_only && rf > 0) {
            optimize_R_lbfgs(st, rf, final_quad, r_core);
            if (!skip_final_ang)
                optimize_all_angles(st, std::max(2, n_restarts / 2), n_kicks, ang_steps + 60, final_quad, seed + 199999, true);
        }
        lam = eval_total(st, final_quad, D, E, I);
        std::cout << std::fixed << std::setprecision(12)
                  << "[final GL" << final_quad << "] lam=" << lam
                  << " (D=" << D << " E=" << E << " I=" << I << ")"
                  << " t=" << std::setprecision(1) << (omp_get_wtime()-t0) << "s\n" << std::flush;
        if (lam > best_lam || nquad != final_quad) { best_lam = lam; best_st = st; }
    }

    if (!out_path.empty()) {
        save_state(best_st, out_path);
        std::cout << "Saved " << out_path << "\n";
    }
    return 0;
}
