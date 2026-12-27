// Turbo-SA v3 (OPB P35): Parallel multi-chain + adaptive bin-windowed 2-opt /
// 3-cycle / coupled 2-particle breathing swaps + cyclic sawtooth reheating +
// exact M x M Hungarian (nq=1 AND GL4!) + multi-pass single & pair GL4 sign-flip
// sweeps + analytic R[0..K] L-BFGS + wall-time safety cutoff!
//
// Major upgrades over lo_turbo_sa_v2.cpp (which jumped N=60 +0.000504 total!):
//   1. --chains P: runs P parallel independent turbo_sa chains across OMP threads
//      with temperature ladder spanning [0.35*T, 2.2*T], picking the lowest-E chain
//      (or lowest-E improving state) every iteration — P-times more moves at ZERO extra wall time!
//   2. Adaptive bin-windowed proposals (O(1) by_bin bijection when K == M*N):
//      at low T, focuses proposals inside |rank(b1)-rank(b2)| <= W(T) instead of
//      rejecting 90%+ of distant-shell swaps!
//   3. Coupled 2-particle breathing swaps (swap two particles simultaneously between
//      pieces k1 and k2, crossing correlated alternating-shell barriers!).
//   4. --final_gl4_iters G: true GL4-exact outer polish loop (GL4 Hungarian +
//      multi-pass single & pairwise GL4 sign-flip sweeps + GL4 R-LBFGS + GL4 angles!),
//      directly attacking the ~1.9e-5 nq=1 -> GL4 gap!
//   5. --wall_min W: cleanly exits main loop with time left for final GL4 polish + save.
//
// Build: g++ -O3 -march=native -fopenmp -std=c++17 src/lo_turbo_sa_v3.cpp -o src/lo_turbo_sa_v3

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

static constexpr double PI = 3.141592653589793238462643383279502884197;
static const double C_I = std::pow(4.0 * PI, -1.0 / 3.0);
static const double GL4_X[4] = {0.06943184420297371, 0.33000947820757187,
                                0.66999052179242813, 0.93056815579702629};
static const double GL4_W[4] = {0.17392742256872693, 0.32607257743127307,
                                0.32607257743127307, 0.17392742256872693};

struct Vec3 {
    double x, y, z;
    Vec3(double a=0, double b=0, double c=0) : x(a), y(b), z(c) {}
    inline double dot(const Vec3& o) const { return x*o.x + y*o.y + z*o.z; }
    inline double norm2() const { return x*x + y*y + z*z; }
    inline Vec3 operator+(const Vec3& o) const { return {x+o.x, y+o.y, z+o.z}; }
    inline Vec3 operator-(const Vec3& o) const { return {x-o.x, y-o.y, z-o.z}; }
    inline Vec3 operator*(double s) const { return {x*s, y*s, z*s}; }
    inline Vec3& operator+=(const Vec3& o) { x+=o.x; y+=o.y; z+=o.z; return *this; }
    inline Vec3& operator-=(const Vec3& o) { x-=o.x; y-=o.y; z-=o.z; return *this; }
    inline void normalize() { double n = std::sqrt(norm2()); if (n > 0) { double iv = 1.0/n; x*=iv; y*=iv; z*=iv; } }
};

struct State {
    int N = 0, M = 0, K = 0;
    std::vector<double> R;
    std::vector<int> bins;
    std::vector<int8_t> sgn;
    std::vector<Vec3> dirs;
};

void eval_DI(const State& st, double& D, double& I,
             std::vector<double>* gD = nullptr, std::vector<double>* gI = nullptr) {
    int K = st.K, N = st.N; double dt = (double)N / K;
    D = 0.0; I = 0.0;
    if (gD) gD->assign(K + 1, 0.0);
    if (gI) gI->assign(K + 1, 0.0);
    std::vector<double> rc(K + 1);
    for (int k = 0; k <= K; ++k) rc[k] = std::cbrt(st.R[k]);
    double dt43 = std::pow(dt, 4.0 / 3.0), cI = 3.0 * C_I * dt43;
    for (int k = 0; k < K; ++k) {
        double a = st.R[k], b = st.R[k + 1], d = b - a, ta = dt * k;
        double drc = rc[k + 1] - rc[k], dm43 = std::pow(d, -4.0 / 3.0);
        I += cI * dm43 * drc;
        if (gI) {
            double dm73 = dm43 / d;
            (*gI)[k + 1] += cI * (-4.0/3.0 * dm73 * drc + dm43 / (3.0 * rc[k+1] * rc[k+1]));
            if (a > 0.0) (*gI)[k] += cI * (4.0/3.0 * dm73 * drc - dm43 / (3.0 * rc[k] * rc[k]));
        }
        if (a == 0.0) {
            D += (dt / d) * dt;
            if (gD) (*gD)[k + 1] += -(dt * dt) / (b * b);
        } else {
            double rat = d / a;
            if (std::abs(rat) < 1e-3) {
                double x = rat, x2 = x*x, x3 = x2*x, x4 = x3*x, x5 = x4*x, x6 = x5*x;
                D += (dt / a) * (ta * (1.0 - x/2 + x2/3 - x3/4 + x4/5 - x5/6 + x6/7)
                               + dt * (0.5 - x/3 + x2/4 - x3/5 + x4/6 - x5/7 + x6/8));
                if (gD) {
                    double a2 = a*a, J0 = 1.0/(a*b);
                    double J1 = (0.5 - (2.0/3)*x + (3.0/4)*x2 - (4.0/5)*x3 + (5.0/6)*x4 - (6.0/7)*x5) / a2;
                    double J2 = (1.0/3 - (2.0/4)*x + (3.0/5)*x2 - (4.0/6)*x3 + (5.0/7)*x4 - (6.0/8)*x5) / a2;
                    (*gD)[k + 1] += -dt * (ta * J1 + dt * J2);
                    (*gD)[k]     += -dt * (ta * (J0 - J1) + dt * (J1 - J2));
                }
            } else {
                double L = std::log1p(rat), sig = dt / d;
                D += sig * ((ta - sig * a) * L + dt);
                if (gD) {
                    double J0 = 1.0/(a*b), J1 = (L/d - 1.0/b) / d, J2 = (1.0 - 2.0*a*L/d + a/b) / (d*d);
                    (*gD)[k + 1] += -dt * (ta * J1 + dt * J2);
                    (*gD)[k]     += -dt * (ta * (J0 - J1) + dt * (J1 - J2));
                }
            }
        }
    }
}

inline void piece_radii(const State& st, int k, double* r0, double* r1) {
    int N = st.N;
    for (int i = 0; i < N; ++i) {
        int b = st.bins[k*N + i]; double ra = st.R[b], rb = st.R[b + 1];
        if (st.sgn[k*N + i] > 0) { r0[i] = ra; r1[i] = rb; } else { r0[i] = rb; r1[i] = ra; }
    }
}

double piece_E_grad_dir(int N, const double* r0, const double* r1, const Vec3* e, Vec3* g, int nq) {
    for (int i = 0; i < N; ++i) g[i] = {0, 0, 0};
    double E = 0.0, r[64]; Vec3 X[64];
    for (int q = 0; q < nq; ++q) {
        double s = (nq == 1) ? 0.5 : GL4_X[q], w = (nq == 1) ? 1.0 : GL4_W[q];
        for (int i = 0; i < N; ++i) { r[i] = r0[i] + (r1[i] - r0[i]) * s; X[i] = e[i] * r[i]; }
        for (int i = 0; i < N; ++i) for (int j = i + 1; j < N; ++j) {
            Vec3 d = X[i] - X[j]; double d2 = d.norm2(); if (d2 < 1e-28) return 1e18;
            double inv = 1.0 / std::sqrt(d2), inv3 = w * inv / d2; E += w * inv;
            Vec3 f = d * inv3; g[i] -= f * r[i]; g[j] += f * r[j];
        }
    }
    for (int i = 0; i < N; ++i) g[i] -= e[i] * g[i].dot(e[i]);
    return E;
}

double piece_E_only(int N, const double* r0, const double* r1, const Vec3* e, int nq) {
    double E = 0.0, r[64]; Vec3 X[64];
    for (int q = 0; q < nq; ++q) {
        double s = (nq == 1) ? 0.5 : GL4_X[q], w = (nq == 1) ? 1.0 : GL4_W[q];
        for (int i = 0; i < N; ++i) { r[i] = r0[i] + (r1[i] - r0[i]) * s; X[i] = e[i] * r[i]; }
        for (int i = 0; i < N; ++i) for (int j = i + 1; j < N; ++j) {
            double d2 = (X[i] - X[j]).norm2(); if (d2 < 1e-28) return 1e18;
            E += w / std::sqrt(d2);
        }
    }
    return E;
}

double relax_piece(int N, const double* r0, const double* r1, Vec3* e, int steps, int nq, double gtol = 1e-11) {
    Vec3 g[64], gn[64], pe[64], pg[64], en[64];
    double E = piece_E_grad_dir(N, r0, r1, e, g, nq); if (E >= 1e17) return E;
    double step = 0.25; bool hp = false;
    for (int it = 0; it < steps; ++it) {
        double g2 = 0.0, gm = 0.0;
        for (int i = 0; i < N; ++i) { double ni = g[i].norm2(); g2 += ni; if (ni > gm) gm = ni; }
        if (std::sqrt(g2) < gtol) break;
        if (hp) {
            double sy = 0, ss = 0;
            for (int i = 0; i < N; ++i) { Vec3 s = e[i]-pe[i], y = g[i]-pg[i]; sy += s.dot(y); ss += s.norm2(); }
            if (sy > 1e-22 && ss > 1e-26) step = std::clamp(ss/sy, 1e-6, 15.0);
        }
        double alpha = std::min(step, 0.45 / std::max(std::sqrt(gm), 1e-12));
        bool ok = false; double En = E;
        for (int bt = 0; bt < 14; ++bt) {
            for (int i = 0; i < N; ++i) { en[i] = e[i] - g[i]*alpha; en[i].normalize(); }
            En = piece_E_grad_dir(N, r0, r1, en, gn, nq);
            if (En < E) { ok = true; break; }
            alpha *= 0.35;
        }
        if (!ok) break;
        for (int i = 0; i < N; ++i) { pe[i]=e[i]; pg[i]=g[i]; e[i]=en[i]; g[i]=gn[i]; }
        E = En; hp = true;
    }
    return E;
}

void optimize_angles(State& st, int restarts, int kicks, int steps, int nq, uint64_t seed) {
    int M = st.M, N = st.N; bool planar = (N == 3);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int k = 0; k < M; ++k) {
        std::mt19937_64 rng(seed ^ (0x9e3779b97f4a7c15ULL * (k + 1)));
        std::normal_distribution<double> nd(0.0, 1.0);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double r0[64], r1[64]; piece_radii(st, k, r0, r1);
        Vec3* be = &st.dirs[k*N];
        double bE = relax_piece(N, r0, r1, be, steps, nq);
        Vec3 c[64];
        for (int r = 0; r < restarts; ++r) {
            for (int i = 0; i < N; ++i) { c[i] = {nd(rng), nd(rng), planar ? 0.0 : nd(rng)}; c[i].normalize(); }
            double Ec = relax_piece(N, r0, r1, c, steps, nq);
            if (Ec < bE) { bE = Ec; for (int i = 0; i < N; ++i) be[i] = c[i]; }
        }
        for (int kk = 0; kk < kicks; ++kk) {
            for (int i = 0; i < N; ++i) c[i] = be[i];
            int a = (int)(u01(rng) * N), b = (int)(u01(rng) * N);
            if (kk % 2 == 0 && a != b) std::swap(c[a], c[b]);
            else { c[a] = c[a] + Vec3(nd(rng), nd(rng), planar ? 0.0 : nd(rng)) * (0.2 + 0.6*u01(rng)); c[a].normalize(); }
            double Ec = relax_piece(N, r0, r1, c, steps, nq);
            if (Ec < bE - 1e-13) { bE = Ec; for (int i = 0; i < N; ++i) be[i] = c[i]; }
        }
    }
}

int flip_sgn_sweep(State& st, int nq, int rel_steps, int max_passes = 5, bool do_pairs = true) {
    int M = st.M, N = st.N, tot_fl = 0;
    for (int pass = 0; pass < max_passes; ++pass) {
        int fl = 0;
        #pragma omp parallel for reduction(+:fl) schedule(dynamic, 8)
        for (int k = 0; k < M; ++k) {
            double r0[64], r1[64]; Vec3 e[64], ec[64];
            for (int i = 0; i < N; ++i) e[i] = st.dirs[k*N+i];
            piece_radii(st, k, r0, r1);
            double curE = piece_E_only(N, r0, r1, e, nq);
            for (int i = 0; i < N; ++i) {
                st.sgn[k*N+i] = -st.sgn[k*N+i]; std::swap(r0[i], r1[i]);
                for (int j = 0; j < N; ++j) ec[j] = e[j];
                double Etry = (rel_steps > 0) ? relax_piece(N, r0, r1, ec, rel_steps, nq, 1e-9)
                                              : piece_E_only(N, r0, r1, ec, nq);
                if (Etry < curE - 1e-12) { curE = Etry; for (int j = 0; j < N; ++j) e[j] = ec[j]; fl++; }
                else { st.sgn[k*N+i] = -st.sgn[k*N+i]; std::swap(r0[i], r1[i]); }
            }
            if (do_pairs && pass == 0 && N >= 2) {
                // Pairwise sign flips among radially neighboring or angularly closest pairs
                int ord[64]; for (int i = 0; i < N; ++i) ord[i] = i;
                std::sort(ord, ord + N, [&](int a, int b) { return (r0[a]+r1[a]) < (r0[b]+r1[b]); });
                for (int p = 0; p + 1 < N; ++p) {
                    int i = ord[p], j = ord[p + 1];
                    st.sgn[k*N+i] = -st.sgn[k*N+i]; std::swap(r0[i], r1[i]);
                    st.sgn[k*N+j] = -st.sgn[k*N+j]; std::swap(r0[j], r1[j]);
                    double Etry = piece_E_only(N, r0, r1, e, nq);
                    if (Etry < curE - 1e-12) {
                        if (rel_steps > 0) {
                            for (int m = 0; m < N; ++m) ec[m] = e[m];
                            Etry = relax_piece(N, r0, r1, ec, rel_steps, nq, 1e-9);
                            if (Etry < curE - 1e-12) { curE = Etry; for (int m = 0; m < N; ++m) e[m] = ec[m]; fl++; continue; }
                        } else { curE = Etry; fl++; continue; }
                    }
                    st.sgn[k*N+i] = -st.sgn[k*N+i]; std::swap(r0[i], r1[i]);
                    st.sgn[k*N+j] = -st.sgn[k*N+j]; std::swap(r0[j], r1[j]);
                }
            }
            for (int i = 0; i < N; ++i) st.dirs[k*N+i] = e[i];
        }
        tot_fl += fl;
        if (fl < 5) break;
    }
    return tot_fl;
}

inline double pair_E(const Vec3& a, const Vec3& b) {
    double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    double d2 = dx*dx + dy*dy + dz*dz;
    return (d2 < 1e-28) ? 1e18 : 1.0 / std::sqrt(d2);
}

inline double single_E(int N, const Vec3* Xk, int skip, const Vec3& x) {
    double s = 0.0;
    for (int p = 0; p < N; ++p) {
        if (p == skip) continue;
        double dx = x.x - Xk[p].x, dy = x.y - Xk[p].y, dz = x.z - Xk[p].z;
        double d2 = dx*dx + dy*dy + dz*dz;
        if (d2 < 1e-28) return 1e18;
        s += 1.0 / std::sqrt(d2);
    }
    return s;
}

inline double single_E2(int N, const Vec3* Xk, int skip1, int skip2, const Vec3& x) {
    double s = 0.0;
    for (int p = 0; p < N; ++p) {
        if (p == skip1 || p == skip2) continue;
        double dx = x.x - Xk[p].x, dy = x.y - Xk[p].y, dz = x.z - Xk[p].z;
        double d2 = dx*dx + dy*dy + dz*dz;
        if (d2 < 1e-28) return 1e18;
        s += 1.0 / std::sqrt(d2);
    }
    return s;
}

inline double reaim_one(int N, const Vec3* Xk, int skip, double r, Vec3& e, int nsteps = 4) {
    double E = 0.0;
    for (int it = 0; it < nsteps; ++it) {
        double rx = e.x*r, ry = e.y*r, rz = e.z*r;
        double gx = 0, gy = 0, gz = 0; E = 0.0;
        for (int p = 0; p < N; ++p) {
            if (p == skip) continue;
            double dx = rx - Xk[p].x, dy = ry - Xk[p].y, dz = rz - Xk[p].z;
            double d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < 1e-28) return 1e18;
            double inv = 1.0 / std::sqrt(d2), inv3 = inv / d2;
            E += inv; gx -= dx * inv3 * r; gy -= dy * inv3 * r; gz -= dz * inv3 * r;
        }
        double dp = gx*e.x + gy*e.y + gz*e.z;
        gx -= e.x*dp; gy -= e.y*dp; gz -= e.z*dp;
        double gn = std::sqrt(gx*gx + gy*gy + gz*gz);
        if (gn < 1e-10) break;
        double step = std::min(it == 0 ? 0.25 : 0.15, (it == 0 ? 0.35 : 0.25) / gn);
        Vec3 en(e.x - gx*step, e.y - gy*step, e.z - gz*step); en.normalize();
        double En = single_E(N, Xk, skip, en * r);
        if (En < E) { e = en; E = En; }
        else {
            en = {e.x - gx*step*0.25, e.y - gy*step*0.25, e.z - gz*step*0.25}; en.normalize();
            En = single_E(N, Xk, skip, en * r);
            if (En < E) { e = en; E = En; } else break;
        }
    }
    return E;
}

double total_E_nq1(const State& st) {
    int M = st.M, N = st.N;
    std::vector<double> rm(st.K);
    for (int b = 0; b < st.K; ++b) rm[b] = 0.5 * (st.R[b] + st.R[b + 1]);
    double E = 0.0;
    for (int k = 0; k < M; ++k) {
        Vec3 X[64];
        for (int i = 0; i < N; ++i) X[i] = st.dirs[k*N+i] * rm[st.bins[k*N+i]];
        for (int i = 0; i < N; ++i) for (int j = i + 1; j < N; ++j) E += pair_E(X[i], X[j]);
    }
    return E / M;
}

int turbo_sa_one(State& st, int64_t n_sweeps, double T0, double T1, int reaim_steps,
                 int mode_local_prob, int block_prob, double win_prob_base, uint64_t seed) {
    int M = st.M, N = st.N, K = st.K, MN = M * N;
    std::vector<double> rm(K);
    for (int b = 0; b < K; ++b) rm[b] = 0.5 * (st.R[b] + st.R[b + 1]);
    std::vector<Vec3> X((size_t)MN);
    bool use_by_bin = (K == MN);
    std::vector<int> by_bin;
    if (use_by_bin) {
        by_bin.assign(K, -1);
        for (int u = 0; u < MN; ++u) {
            int b = st.bins[u];
            if (b < 0 || b >= K || by_bin[b] != -1) { use_by_bin = false; break; }
            by_bin[b] = u;
        }
    }
    for (int k = 0; k < M; ++k) for (int i = 0; i < N; ++i)
        X[k*N + i] = st.dirs[k*N + i] * rm[st.bins[k*N + i]];

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int acc = 0;
    double log_ratio = std::log(std::max(T1, 1e-18) / std::max(T0, 1e-18));
    bool use_local = (reaim_steps > 0);
    int win_min = std::max(32, std::min(K - 1, 2 * M));

    for (int64_t it = 0; it < n_sweeps; ++it) {
        double frac = (double)it / std::max((int64_t)1, n_sweeps - 1);
        double Temp = (T0 > 0.0) ? (T0 * std::exp(log_ratio * frac)) : 0.0;
        // Adaptive radial window: full K when hot, tighter band when cold
        int W = K;
        if (use_by_bin) {
            double tscale = std::clamp(std::log10(std::max(Temp, 1e-6) / 1e-5) / 5.0, 0.0, 1.0);
            W = win_min + (int)((K - 1 - win_min) * tscale * tscale);
        }
        int r100 = (int)(rng() % 100);

        // [Mode 1] Coupled 2-particle breathing swap between pieces k1 and k2!
        if (r100 < block_prob && N >= 4) {
            int k1 = (int)(rng() % M), k2 = (int)(rng() % M); if (k1 == k2) continue;
            int i1 = (int)(rng() % N), i2 = (i1 + 1 + (int)(rng() % std::min(6, N - 1))) % N;
            int j1, j2;
            if (use_by_bin && u01(rng) < win_prob_base) {
                int b1 = st.bins[k1*N+i1];
                int db = 1 + (int)(rng() % std::max(1, W / 2));
                int b1t = std::clamp(b1 + ((rng() & 1) ? db : -db), 0, K - 1);
                int u2a = by_bin[b1t];
                k2 = u2a / N; j1 = u2a % N;
                if (k2 == k1) continue;
                int b2 = st.bins[k1*N+i2];
                int db2 = 1 + (int)(rng() % std::max(1, W / 2));
                int b2t = std::clamp(b2 + ((rng() & 1) ? db2 : -db2), 0, K - 1);
                int u2b = by_bin[b2t];
                if (u2b / N != k2 || u2b % N == j1) j2 = (j1 + 1 + (int)(rng() % std::min(6, N - 1))) % N;
                else j2 = u2b % N;
            } else {
                j1 = ((int)(rng() % 100) < mode_local_prob) ? i1 : (int)(rng() % N);
                j2 = ((int)(rng() % 100) < mode_local_prob) ? i2 : (j1 + 1 + (int)(rng() % std::min(6, N - 1))) % N;
            }
            if (i1 == i2 || j1 == j2) continue;
            int u1a = k1*N+i1, u1b = k1*N+i2, u2a = k2*N+j1, u2b = k2*N+j2;
            int b1a = st.bins[u1a], b1b = st.bins[u1b], b2a = st.bins[u2a], b2b = st.bins[u2b];
            double r1a = rm[b1a], r1b = rm[b1b], r2a = rm[b2a], r2b = rm[b2b];
            Vec3 e1a = st.dirs[u1a], e1b = st.dirs[u1b], e2a = st.dirs[u2a], e2b = st.dirs[u2b];
            double Eold = single_E2(N, &X[k1*N], i1, i2, X[u1a]) + single_E2(N, &X[k1*N], i1, i2, X[u1b]) + pair_E(X[u1a], X[u1b])
                        + single_E2(N, &X[k2*N], j1, j2, X[u2a]) + single_E2(N, &X[k2*N], j1, j2, X[u2b]) + pair_E(X[u2a], X[u2b]);
            Vec3 n1a = e1a*r2a, n1b = e1b*r2b, n2a = e2a*r1a, n2b = e2b*r1b;
            double Enew = single_E2(N, &X[k1*N], i1, i2, n1a) + single_E2(N, &X[k1*N], i1, i2, n1b) + pair_E(n1a, n1b)
                        + single_E2(N, &X[k2*N], j1, j2, n2a) + single_E2(N, &X[k2*N], j1, j2, n2b) + pair_E(n2a, n2b);
            double dE = Enew - Eold;
            if (dE <= 0.0 || (Temp > 0.0 && dE < 30.0*Temp && u01(rng) < std::exp(-dE / Temp))) {
                std::swap(st.bins[u1a], st.bins[u2a]); std::swap(st.sgn[u1a], st.sgn[u2a]);
                std::swap(st.bins[u1b], st.bins[u2b]); std::swap(st.sgn[u1b], st.sgn[u2b]);
                if (use_by_bin) {
                    by_bin[st.bins[u1a]] = u1a; by_bin[st.bins[u2a]] = u2a;
                    by_bin[st.bins[u1b]] = u1b; by_bin[st.bins[u2b]] = u2b;
                }
                X[u1a] = n1a; X[u1b] = n1b; X[u2a] = n2a; X[u2b] = n2b;
                acc++;
            }
            continue;
        }

        // [Mode 2] 3-cycle swap (with optional bin window!)
        if ((it & 7) == 0 && N >= 3) {
            int k1 = (int)(rng() % M), i1 = (int)(rng() % N);
            int u1 = k1*N + i1, u2, u3;
            int b1 = st.bins[u1];
            if (use_by_bin && u01(rng) < win_prob_base) {
                int db1 = 1 + (int)(rng() % W);
                int db2 = 1 + (int)(rng() % W);
                u2 = by_bin[std::clamp(b1 + ((rng() & 1) ? db1 : -db1), 0, K - 1)];
                u3 = by_bin[std::clamp(b1 + ((rng() & 1) ? db2 : -db2), 0, K - 1)];
            } else {
                int k2 = (int)(rng() % M), k3 = (int)(rng() % M);
                int i2 = ((int)(rng() % 100) < mode_local_prob) ? i1 : (int)(rng() % N);
                int i3 = ((int)(rng() % 100) < mode_local_prob) ? i1 : (int)(rng() % N);
                u2 = k2*N + i2; u3 = k3*N + i3;
            }
            int k2 = u2 / N, i2 = u2 % N, k3 = u3 / N, i3 = u3 % N;
            if (k1 == k2 || k2 == k3 || k1 == k3) continue;
            int b2 = st.bins[u2], b3 = st.bins[u3];
            double r1 = rm[b1], r2 = rm[b2], r3 = rm[b3];
            Vec3 e1 = st.dirs[u1], e2 = st.dirs[u2], e3 = st.dirs[u3];
            double Eold = single_E(N, &X[k1*N], i1, X[u1])
                        + single_E(N, &X[k2*N], i2, X[u2])
                        + single_E(N, &X[k3*N], i3, X[u3]);
            double Enew = single_E(N, &X[k1*N], i1, e1*r3)
                        + single_E(N, &X[k2*N], i2, e2*r1)
                        + single_E(N, &X[k3*N], i3, e3*r2);
            double dE = Enew - Eold;
            if (dE <= 0.0 || (Temp > 0.0 && dE < 30.0*Temp && u01(rng) < std::exp(-dE / Temp))) {
                int8_t s1 = st.sgn[u1], s2 = st.sgn[u2], s3 = st.sgn[u3];
                st.bins[u1]=b3; st.sgn[u1]=s3; X[u1]=e1*r3;
                st.bins[u2]=b1; st.sgn[u2]=s1; X[u2]=e2*r1;
                st.bins[u3]=b2; st.sgn[u3]=s2; X[u3]=e3*r2;
                if (use_by_bin) { by_bin[b3]=u1; by_bin[b1]=u2; by_bin[b2]=u3; }
                acc++;
            }
            continue;
        }

        // [Mode 3] 2-swap (with adaptive bin window + optional direction swap + tangent re-aim!)
        int k1 = (int)(rng() % M), i1 = (int)(rng() % N);
        int u1 = k1*N + i1, u2;
        int b1 = st.bins[u1];
        double wprob = win_prob_base + (1.0 - win_prob_base) * (0.65 * frac);
        if (use_by_bin && u01(rng) < wprob) {
            int db = 1 + (int)(rng() % W);
            int b2t = std::clamp(b1 + ((rng() & 1) ? db : -db), 0, K - 1);
            u2 = by_bin[b2t];
        } else {
            int k2 = (int)(rng() % M), roll = (int)(rng() % 100);
            int i2 = (roll < mode_local_prob) ? i1
                   : (roll < mode_local_prob + 25) ? std::clamp(i1 + ((rng()&1)?1:-1)*(1+(int)(rng()%4)), 0, N-1)
                   : (int)(rng() % N);
            u2 = k2*N + i2;
        }
        int k2 = u2 / N, i2 = u2 % N; if (k1 == k2) continue;
        int b2 = st.bins[u2];
        double r1 = rm[b1], r2 = rm[b2];
        Vec3 e1 = st.dirs[u1], e2 = st.dirs[u2];
        double Eold = single_E(N, &X[k1*N], i1, X[u1]) + single_E(N, &X[k2*N], i2, X[u2]);
        double Enew_k = single_E(N, &X[k1*N], i1, e1*r2) + single_E(N, &X[k2*N], i2, e2*r1);
        double Enew_s = single_E(N, &X[k1*N], i1, e2*r2) + single_E(N, &X[k2*N], i2, e1*r1);
        bool sw_e = (Enew_s < Enew_k);
        Vec3 ne1 = sw_e ? e2 : e1, ne2 = sw_e ? e1 : e2;
        double Enew = sw_e ? Enew_s : Enew_k;
        if (use_local && (Enew - Eold) < 12.0 * std::max(Temp, 1e-2)) {
            Enew = reaim_one(N, &X[k1*N], i1, r2, ne1, reaim_steps)
                 + reaim_one(N, &X[k2*N], i2, r1, ne2, reaim_steps);
        }
        double dE = Enew - Eold;
        if (dE <= 0.0 || (Temp > 0.0 && dE < 30.0*Temp && u01(rng) < std::exp(-dE / Temp))) {
            std::swap(st.bins[u1], st.bins[u2]);
            std::swap(st.sgn[u1],  st.sgn[u2]);
            if (use_by_bin) { by_bin[st.bins[u1]] = u1; by_bin[st.bins[u2]] = u2; }
            st.dirs[u1]=ne1; st.dirs[u2]=ne2;
            X[u1]=ne1*r2; X[u2]=ne2*r1;
            acc++;
        }
    }
    return acc;
}

int turbo_sa_parallel(State& st, int n_chains, int64_t n_sweeps, double T0, double T1,
                      int reaim_steps, int mode_local_prob, int block_prob,
                      double win_prob_base, uint64_t seed) {
    if (n_chains <= 1) {
        return turbo_sa_one(st, n_sweeps, T0, T1, reaim_steps, mode_local_prob, block_prob, win_prob_base, seed);
    }
    std::vector<State> ch(n_chains, st);
    std::vector<double> Es(n_chains, 1e300);
    std::vector<int> accs(n_chains, 0);
    #pragma omp parallel for schedule(static, 1)
    for (int c = 0; c < n_chains; ++c) {
        // Temperature ladder around T0 spanning [0.35*T0, 2.2*T0]
        double tmul = (n_chains == 1) ? 1.0 : std::exp(std::log(0.35) + (std::log(2.2) - std::log(0.35)) * c / (n_chains - 1));
        int bp = (c % 2 == 0) ? block_prob : (block_prob / 2);
        double wp = (c % 3 == 0) ? 0.0 : win_prob_base;
        accs[c] = turbo_sa_one(ch[c], n_sweeps, T0 * tmul, T1 * tmul, reaim_steps,
                               mode_local_prob, bp, wp, seed + 1315423911ULL * (c + 1));
        Es[c] = total_E_nq1(ch[c]);
    }
    int best = 0;
    for (int c = 1; c < n_chains; ++c) if (Es[c] < Es[best]) best = c;
    st = std::move(ch[best]);
    return accs[best];
}

std::vector<int> hungarian(int n, const std::vector<double>& C) {
    const double INF = 1e300;
    std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);
    std::vector<int> p(n + 1, 0), way(n + 1, 0);
    for (int i = 1; i <= n; ++i) {
        p[0] = i; int j0 = 0;
        std::vector<double> minv(n + 1, INF); std::vector<char> used(n + 1, 0);
        do {
            used[j0] = 1; int i0 = p[j0], j1 = 0; double delta = INF;
            const double* row = &C[(size_t)(i0 - 1) * n];
            for (int j = 1; j <= n; ++j) if (!used[j]) {
                double cur = row[j - 1] - u[i0] - v[j];
                if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                if (minv[j] < delta) { delta = minv[j]; j1 = j; }
            }
            for (int j = 0; j <= n; ++j) { if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta; }
            j0 = j1;
        } while (p[j0] != 0);
        do { int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
    }
    std::vector<int> ans(n, 0); for (int j = 1; j <= n; ++j) ans[p[j] - 1] = j - 1;
    return ans;
}

int hungarian_pass(State& st, int mode, int n_slices, uint64_t seed, int nq = 1) {
    int M = st.M, N = st.N;
    std::vector<double> rm(st.K); for (int b = 0; b < st.K; ++b) rm[b] = 0.5 * (st.R[b] + st.R[b + 1]);
    std::mt19937_64 rng(seed); int moved = 0, ns = (mode == 0) ? N : n_slices;
    if (mode >= 3 && mode <= 6) ns = (mode == 3) ? N : (mode == 4 ? std::max(1, N - 1) : (mode == 5 ? std::max(1, N - 4) : std::max(1, N - 11)));
    std::vector<int> ord;
    if (mode >= 3 && mode <= 6) {
        ord.resize((size_t)M * N);
        for (int k = 0; k < M; ++k) {
            for (int i = 0; i < N; ++i) ord[k*N+i] = i;
            std::sort(&ord[k*N], &ord[k*N+N], [&](int a, int b) { return st.bins[k*N+a] < st.bins[k*N+b]; });
        }
    }
    for (int sl = 0; sl < ns; ++sl) {
        std::vector<int> slot(M);
        if (mode == 0) std::fill(slot.begin(), slot.end(), sl);
        else if (mode == 3) { for (int k = 0; k < M; ++k) slot[k] = ord[k*N + sl]; }
        else if (mode == 4) { for (int k = 0; k < M; ++k) slot[k] = ord[k*N + sl + (int)(rng() & 1)]; }
        else if (mode == 5) { int w = std::min(5, N - sl); for (int k = 0; k < M; ++k) slot[k] = ord[k*N + sl + (int)(rng() % w)]; }
        else if (mode == 6) { int w = std::min(12, N - sl); for (int k = 0; k < M; ++k) slot[k] = ord[k*N + sl + (int)(rng() % w)]; }
        else { int base = sl % N; for (int k = 0; k < M; ++k) slot[k] = ((sl/N)%2==0) ? (int)(rng()%N) : ((base+(int)(rng()%2))%N); }
        std::vector<int> pbin(M); std::vector<int8_t> psgn(M);
        for (int k = 0; k < M; ++k) { pbin[k] = st.bins[k*N+slot[k]]; psgn[k] = st.sgn[k*N+slot[k]]; }
        std::vector<double> C((size_t)M * M);
        if (nq == 1) {
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < M; ++k) {
                int s = slot[k]; Vec3 ei = st.dirs[k*N+s];
                Vec3 xo[64]; double r2o[64], doto[64]; int cnt = 0;
                for (int p = 0; p < N; ++p) if (p != s) {
                    Vec3 x = st.dirs[k*N+p] * rm[st.bins[k*N+p]];
                    xo[cnt] = x; r2o[cnt] = x.norm2(); doto[cnt] = ei.dot(x); cnt++;
                }
                double* row = &C[(size_t)k * M];
                for (int j = 0; j < M; ++j) {
                    double rj = rm[pbin[j]], rj2 = rj*rj, sum = 0.0;
                    for (int p = 0; p < cnt; ++p) sum += 1.0 / std::sqrt(std::max(rj2 - 2.0*rj*doto[p] + r2o[p], 1e-24));
                    row[j] = sum;
                }
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < M; ++k) {
                int s = slot[k]; Vec3 ei = st.dirs[k*N+s];
                double r0[64], r1[64]; piece_radii(st, k, r0, r1);
                double r2q[4][64], dotq[4][64]; int cnt = 0;
                for (int p = 0; p < N; ++p) if (p != s) {
                    double dp = ei.dot(st.dirs[k*N+p]);
                    for (int q = 0; q < 4; ++q) {
                        double rp = r0[p] + (r1[p] - r0[p]) * GL4_X[q];
                        r2q[q][cnt] = rp * rp;
                        dotq[q][cnt] = rp * dp;
                    }
                    cnt++;
                }
                double* row = &C[(size_t)k * M];
                for (int j = 0; j < M; ++j) {
                    int b = pbin[j]; double ra = st.R[b], rb = st.R[b + 1];
                    if (psgn[j] < 0) std::swap(ra, rb);
                    double sum = 0.0;
                    for (int q = 0; q < 4; ++q) {
                        double rq = ra + (rb - ra) * GL4_X[q], rq2 = rq * rq, qs = 0.0;
                        for (int p = 0; p < cnt; ++p) qs += 1.0 / std::sqrt(std::max(rq2 - 2.0*rq*dotq[q][p] + r2q[q][p], 1e-24));
                        sum += GL4_W[q] * qs;
                    }
                    row[j] = sum;
                }
            }
        }
        auto asn = hungarian(M, C);
        for (int k = 0; k < M; ++k) {
            int j = asn[k]; if (pbin[j] != st.bins[k*N+slot[k]]) moved++;
            st.bins[k*N+slot[k]] = pbin[j]; st.sgn[k*N+slot[k]] = psgn[j];
        }
    }
    return moved;
}

double eval_obj_grad_R(State& st, const std::vector<double>& z, int nq,
                       std::vector<double>& gz, double& D, double& E, double& I) {
    int K = st.K, M = st.M, N = st.N;
    double zmax = *std::max_element(z.begin(), z.end());
    std::vector<double> p(K); double S = 0.0;
    for (int k = 0; k < K; ++k) { p[k] = std::exp(z[k] - zmax); S += p[k]; }
    double invS = 1.0 / S, acc = 0.0; st.R[0] = 0.0;
    for (int k = 0; k < K; ++k) { p[k] *= invS; acc += p[k]; st.R[k+1] = acc; }
    st.R[K] = 1.0;
    std::vector<double> gD, gI; eval_DI(st, D, I, &gD, &gI);
    int nth = omp_get_max_threads();
    std::vector<std::vector<double>> gEl(nth, std::vector<double>(K + 1, 0.0));
    double Es = 0.0;
    #pragma omp parallel reduction(+:Es)
    {
        int tid = omp_get_thread_num(); auto& gl = gEl[tid];
        double r0[64], r1[64], r[64], gr[64]; Vec3 X[64];
        #pragma omp for schedule(static)
        for (int k = 0; k < M; ++k) {
            const Vec3* e = &st.dirs[k*N]; piece_radii(st, k, r0, r1);
            double gr0[64] = {0}, gr1[64] = {0};
            for (int q = 0; q < nq; ++q) {
                double s = (nq == 1) ? 0.5 : GL4_X[q], w = (nq == 1) ? 1.0 : GL4_W[q];
                for (int i = 0; i < N; ++i) { r[i] = r0[i]+(r1[i]-r0[i])*s; X[i] = e[i]*r[i]; gr[i] = 0.0; }
                for (int i = 0; i < N; ++i) for (int j = i+1; j < N; ++j) {
                    Vec3 d = X[i] - X[j]; double d2 = d.norm2();
                    double inv = 1.0/std::sqrt(d2), inv3 = w*inv/d2; Es += w*inv;
                    Vec3 f = d*inv3; gr[i] -= f.dot(e[i]); gr[j] += f.dot(e[j]);
                }
                for (int i = 0; i < N; ++i) { gr0[i] += (1.0-s)*gr[i]; gr1[i] += s*gr[i]; }
            }
            for (int i = 0; i < N; ++i) {
                int b = st.bins[k*N+i];
                double ga = (st.sgn[k*N+i] > 0 ? gr0[i] : gr1[i]) / M;
                double gb = (st.sgn[k*N+i] > 0 ? gr1[i] : gr0[i]) / M;
                gl[b] += ga; gl[b+1] += gb;
            }
        }
    }
    E = Es / M; double lam = (D - E) / I;
    std::vector<double> gR(K+1, 0.0);
    for (int k = 0; k <= K; ++k) {
        double gEk = 0.0; for (int t = 0; t < nth; ++t) gEk += gEl[t][k];
        gR[k] = ((gD[k] - gEk) - lam * gI[k]) / I;
    }
    std::vector<double> gp(K, 0.0); double rs = 0.0;
    for (int j = K-1; j >= 0; --j) { rs += gR[j+1]; gp[j] = rs; }
    double dot = 0.0; for (int j = 0; j < K; ++j) dot += p[j]*gp[j];
    gz.resize(K); for (int j = 0; j < K; ++j) gz[j] = -1e4 * p[j] * (gp[j] - dot);
    return -1e4 * lam;
}

double optimize_R(State& st, int max_iter, int nq, int m_hist = 60) {
    int K = st.K; std::vector<double> z(K), g(K), zn(K), gn(K); double zm = 0.0;
    for (int k = 0; k < K; ++k) { z[k] = std::log(std::max(st.R[k+1]-st.R[k], 1e-14)); zm += z[k]; }
    zm /= K; for (int k = 0; k < K; ++k) z[k] -= zm;
    double D, E, I; double f = eval_obj_grad_R(st, z, nq, g, D, E, I);
    std::vector<std::vector<double>> Sh, Yh; std::vector<double> rhoh;
    for (int it = 0; it < max_iter; ++it) {
        double g2 = 0.0; for (int k = 0; k < K; ++k) g2 += g[k]*g[k];
        if (std::sqrt(g2) < 1e-10) break;
        std::vector<double> q = g; int hm = (int)Sh.size(); std::vector<double> al(hm);
        for (int j = hm-1; j >= 0; --j) { double dp=0; for (int k=0;k<K;++k) dp+=Sh[j][k]*q[k]; al[j]=rhoh[j]*dp; for (int k=0;k<K;++k) q[k]-=al[j]*Yh[j][k]; }
        double gam = (it==0) ? (0.1/std::max(std::sqrt(g2),1e-6)) : 1.0;
        if (hm > 0) { double sy=0,yy=0; for (int k=0;k<K;++k){sy+=Sh.back()[k]*Yh.back()[k]; yy+=Yh.back()[k]*Yh.back()[k];} if(yy>1e-24&&sy>1e-24) gam=sy/yy; }
        std::vector<double> d(K); for (int k=0;k<K;++k) d[k]=gam*q[k];
        for (int j=0;j<hm;++j){double dp=0; for(int k=0;k<K;++k) dp+=Yh[j][k]*d[k]; double bt=rhoh[j]*dp; for(int k=0;k<K;++k) d[k]+=Sh[j][k]*(al[j]-bt);}
        double dg=0,dm=0; for(int k=0;k<K;++k){d[k]=-d[k]; dg+=d[k]*g[k]; dm=std::max(dm,std::abs(d[k]));}
        if (dg >= 0) { Sh.clear(); Yh.clear(); rhoh.clear(); for(int k=0;k<K;++k) d[k]=-g[k]; dg=-g2; }
        double step = (dm > 2.0) ? (2.0/dm) : 1.0; bool ok = false; double fn = f;
        for (int ls=0;ls<18;++ls){ for(int k=0;k<K;++k) zn[k]=z[k]+step*d[k]; fn=eval_obj_grad_R(st,zn,nq,gn,D,E,I); if(std::isfinite(fn)&&fn<=f+1e-4*step*dg){ok=true;break;} step*=0.4; }
        if (!ok) break;
        std::vector<double> sk(K), yk(K); double sy=0; for(int k=0;k<K;++k){sk[k]=zn[k]-z[k]; yk[k]=gn[k]-g[k]; sy+=sk[k]*yk[k];}
        if (sy > 1e-22) { if((int)Sh.size()==m_hist){Sh.erase(Sh.begin()); Yh.erase(Yh.begin()); rhoh.erase(rhoh.begin());} Sh.push_back(std::move(sk)); Yh.push_back(std::move(yk)); rhoh.push_back(1.0/sy); }
        z.swap(zn); g.swap(gn); double df=f-fn; f=fn;
        if (df < 1e-13 && it > 20) break;
    }
    eval_obj_grad_R(st, z, nq, g, D, E, I);
    return -f / 1e4;
}

bool load_lo(State& st, const std::string& path) {
    std::ifstream in(path); if (!in) return false;
    in >> st.N >> st.M >> st.K;
    st.R.resize(st.K + 1); for (int k = 0; k <= st.K; ++k) in >> st.R[k];
    double rm = st.R[st.K]; for (int k = 0; k <= st.K; ++k) st.R[k] /= rm;
    st.bins.resize((size_t)st.M * st.N); st.sgn.resize((size_t)st.M * st.N); st.dirs.resize((size_t)st.M * st.N);
    for (int k = 0; k < st.M; ++k) for (int i = 0; i < st.N; ++i) {
        int sg; in >> st.bins[k*st.N+i] >> sg >> st.dirs[k*st.N+i].x >> st.dirs[k*st.N+i].y >> st.dirs[k*st.N+i].z;
        st.sgn[k*st.N+i] = (int8_t)sg; st.dirs[k*st.N+i].normalize();
    }
    return true;
}

void save_lo(const State& st, const std::string& path) {
    std::ofstream out(path); out << std::setprecision(17);
    out << st.N << " " << st.M << " " << st.K << "\n";
    for (int k = 0; k <= st.K; ++k) out << st.R[k] << (k == st.K ? "\n" : " ");
    for (int k = 0; k < st.M; ++k) for (int i = 0; i < st.N; ++i)
        out << st.bins[k*st.N+i] << " " << (int)st.sgn[k*st.N+i] << " "
            << st.dirs[k*st.N+i].x << " " << st.dirs[k*st.N+i].y << " " << st.dirs[k*st.N+i].z
            << (i + 1 == st.N ? "\n" : " ");
}

double eval_all(const State& st, int nq, double& D, double& E, double& I) {
    eval_DI(st, D, I);
    double Es = 0.0;
    #pragma omp parallel for reduction(+:Es)
    for (int k = 0; k < st.M; ++k) {
        double r0[64], r1[64]; piece_radii(st, k, r0, r1);
        Es += piece_E_only(st.N, r0, r1, &st.dirs[k*st.N], nq);
    }
    E = Es / st.M; return (D - E) / I;
}

int main(int argc, char** argv) {
    std::string in_path, out_path;
    int outer = 150, cross = 24, r_iters = 200, reaim = 2, local_prob = 10, restarts = 4, kicks = 8, steps = 120;
    int reheats = 2, reseed_every = 14, rand_init = 0, do_flip = 1, chains = 16, block_prob = 12;
    int final_gl4_iters = 5, mid_restarts = 0, mid_kicks = 2, mid_steps = 50, use_band12 = 1, r_every = 1;
    int64_t sa_sweeps = 3500000;
    double T0 = 0.45, T1 = 1e-5, excursion = 5e-3, win_prob = 0.65, wall_min = 0.0, decay = 0.55;
    uint64_t seed = 42;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto nxt = [&]() { return (i+1<argc)?argv[++i]:""; };
        if (a == "--in") in_path = nxt();
        else if (a == "--out") out_path = nxt();
        else if (a == "--outer") outer = std::stoi(nxt());
        else if (a == "--sa_sweeps") sa_sweeps = std::stoll(nxt());
        else if (a == "--chains") chains = std::stoi(nxt());
        else if (a == "--block_prob") block_prob = std::stoi(nxt());
        else if (a == "--win_prob") win_prob = std::stod(nxt());
        else if (a == "--T0") T0 = std::stod(nxt());
        else if (a == "--T1") T1 = std::stod(nxt());
        else if (a == "--decay") decay = std::stod(nxt());
        else if (a == "--reaim") reaim = std::stoi(nxt());
        else if (a == "--local_prob") local_prob = std::stoi(nxt());
        else if (a == "--cross") cross = std::stoi(nxt());
        else if (a == "--r_iters") r_iters = std::stoi(nxt());
        else if (a == "--restarts") restarts = std::stoi(nxt());
        else if (a == "--kicks") kicks = std::stoi(nxt());
        else if (a == "--steps") steps = std::stoi(nxt());
        else if (a == "--reheats") reheats = std::stoi(nxt());
        else if (a == "--excursion") excursion = std::stod(nxt());
        else if (a == "--reseed_every") reseed_every = std::stoi(nxt());
        else if (a == "--rand_init") rand_init = std::stoi(nxt());
        else if (a == "--flip_sgn") do_flip = std::stoi(nxt());
        else if (a == "--final_gl4_iters") final_gl4_iters = std::stoi(nxt());
        else if (a == "--mid_restarts") mid_restarts = std::stoi(nxt());
        else if (a == "--mid_kicks") mid_kicks = std::stoi(nxt());
        else if (a == "--mid_steps") mid_steps = std::stoi(nxt());
        else if (a == "--band12") use_band12 = std::stoi(nxt());
        else if (a == "--r_every") r_every = std::stoi(nxt());
        else if (a == "--wall_min") wall_min = std::stod(nxt());
        else if (a == "--seed") seed = std::stoull(nxt());
    }
    State st;
    if (!load_lo(st, in_path)) { std::cerr << "Failed to load " << in_path << "\n"; return 1; }
    if (rand_init) {
        std::mt19937_64 rng(seed ^ 0xabcdef12345ULL);
        std::shuffle(st.bins.begin(), st.bins.end(), rng);
        for (size_t j = 0; j < st.sgn.size(); ++j) st.sgn[j] = (rng() & 1) ? 1 : -1;
        optimize_angles(st, restarts, kicks, steps, 1, seed + 77);
    }
    for (int k = 0; k < st.M; ++k) {
        std::vector<int> p(st.N); std::iota(p.begin(), p.end(), 0);
        std::sort(p.begin(), p.end(), [&](int a, int b) { return st.bins[k*st.N+a] < st.bins[k*st.N+b]; });
        std::vector<int> nb(st.N); std::vector<int8_t> ns(st.N); std::vector<Vec3> nd(st.N);
        for (int i = 0; i < st.N; ++i) { nb[i]=st.bins[k*st.N+p[i]]; ns[i]=st.sgn[k*st.N+p[i]]; nd[i]=st.dirs[k*st.N+p[i]]; }
        for (int i = 0; i < st.N; ++i) { st.bins[k*st.N+i]=nb[i]; st.sgn[k*st.N+i]=ns[i]; st.dirs[k*st.N+i]=nd[i]; }
    }
    double t0 = omp_get_wtime(), D, E, I;
    double lam = eval_all(st, 1, D, E, I), best_lam = lam;
    State best_st = st;
    int n_cyc = std::max(1, reheats + 1), cyc_len = std::max(1, outer / n_cyc);
    std::cout << std::fixed << std::setprecision(12)
              << "[init-v6-turbo-band12] N=" << st.N << " M=" << st.M << " K=" << st.K
              << " chains=" << chains << " sw=" << sa_sweeps << " blk=" << block_prob
              << " winp=" << std::setprecision(2) << win_prob
              << " reheats=" << reheats << " T0=" << std::scientific << std::setprecision(1) << T0
              << std::fixed << std::setprecision(12) << " lam=" << lam
              << " (D/I=" << D/I << " E/I=" << E/I << ") threads=" << omp_get_max_threads() << "\n" << std::flush;
    int last_imp = 0;
    for (int it = 0; it < outer; ++it) {
        if (wall_min > 0.0 && (omp_get_wtime() - t0) > wall_min * 60.0) {
            std::cout << "[wall_min reached at it " << it << ", proceeding to final GL4 polish]\n" << std::flush;
            break;
        }
        int cyc = std::min(n_cyc - 1, it / cyc_len);
        int cit = (cyc == n_cyc - 1) ? (it - cyc * cyc_len) : (it % cyc_len);
        int clen = (cyc == n_cyc - 1) ? (outer - cyc * cyc_len) : cyc_len;
        double cT0 = T0 * std::pow(decay, cyc);
        double cf = (double)cit / std::max(1, clen - 1);
        double tc0 = cT0 * std::pow(T1 / cT0, std::max(0.0, cf - 0.12));
        double tc1 = cT0 * std::pow(T1 / cT0, std::min(1.0, cf + 0.08));
        if (cit >= clen - 5) { tc0 = T1; tc1 = 0.0; }
        if (cyc > 0 && cit == 0) st = best_st;

        int acc = turbo_sa_parallel(st, chains, sa_sweeps, tc0, tc1, reaim, local_prob,
                                    block_prob, win_prob, seed + 10007ULL*it + 1);
        optimize_angles(st, mid_restarts, mid_kicks, mid_steps, 1, seed + 10007ULL*it + 2);
        int mv3 = hungarian_pass(st, 3, st.N, seed + 10007ULL*it + 13, 1);
        int mv4 = (st.N >= 2) ? hungarian_pass(st, 4, st.N - 1, seed + 10007ULL*it + 14, 1) : 0;
        int mv5 = (st.N >= 6) ? hungarian_pass(st, 5, st.N - 4, seed + 10007ULL*it + 15, 1) : 0;
        int mv6 = (use_band12 && st.N >= 14 && (it % 2 == 0)) ? hungarian_pass(st, 6, st.N - 11, seed + 10007ULL*it + 16, 1) : 0;
        int mv0 = mv3 + mv4 + mv5 + mv6;
        int mv1 = (cross > 0) ? hungarian_pass(st, 1, cross, seed + 10007ULL*it + 4, 1) : 0;
        if (r_iters > 0 && (it % r_every == 0)) {
            optimize_angles(st, mid_restarts, mid_kicks, mid_steps, 1, seed + 10007ULL*it + 5);
            optimize_R(st, r_iters, 1);
        }
        optimize_angles(st, mid_restarts, mid_kicks, mid_steps, 1, seed + 10007ULL*it + 6);
        lam = eval_all(st, 1, D, E, I);
        bool imp = (lam > best_lam);
        if (imp) {
            best_lam = lam; best_st = st; last_imp = it;
            if (!out_path.empty()) save_lo(best_st, out_path);
        } else if (reseed_every > 0 && (it - last_imp) >= reseed_every && lam < best_lam - excursion && cit < clen - 6) {
            st = best_st; last_imp = it;
        }
        std::cout << std::fixed << std::setprecision(12)
                  << "[it " << std::setw(3) << it << " c" << cyc << "] lam=" << lam << (imp ? "*" : " ")
                  << " best=" << best_lam << " T=" << std::scientific << std::setprecision(1) << tc0
                  << " acc=" << acc << " mv=(" << mv0 << "," << mv1 << ")"
                  << " D/I=" << std::fixed << std::setprecision(5) << D/I
                  << " t=" << std::setprecision(1) << (omp_get_wtime()-t0) << "s\n" << std::flush;
    }
    st = best_st;
    int tot_fl = 0;
    double best_gl4 = -1.0; State best_gl4_st = st;
    for (int g = 0; g < std::max(1, final_gl4_iters); ++g) {
        optimize_angles(st, restarts, kicks, steps + 80, 4, seed + 999999 + 31*g);
        int mv0 = (g > 0) ? hungarian_pass(st, 3, st.N, seed + 777777 + 31*g, 4) : 0;
        int mv1 = (g > 0 && st.N >= 2) ? hungarian_pass(st, 4, st.N - 1, seed + 888888 + 31*g, 4) : 0;
        if (g > 0 && st.N >= 6 && g <= 3) mv1 += hungarian_pass(st, 5, std::min(st.N - 4, 24), seed + 666666 + 31*g, 4);
        if (use_band12 && g > 0 && st.N >= 14 && (g % 3 == 1)) mv1 += hungarian_pass(st, 6, std::min(st.N - 11, 20), seed + 444444 + 31*g, 4);
        if (mv0 || mv1) optimize_angles(st, std::max(1, restarts/2), kicks, steps + 40, 4, seed + 555555 + 31*g);
        int fl = do_flip ? flip_sgn_sweep(st, 4, 10, 8, true) : 0;
        tot_fl += fl;
        if (r_iters > 0) optimize_R(st, r_iters * 2, 4);
        optimize_angles(st, restarts, kicks, steps + 80, 4, seed + 1999999 + 31*g);
        double lg = eval_all(st, 4, D, E, I);
        std::cout << std::fixed << std::setprecision(12)
                  << "  [GL4-" << g << "] lam=" << lg << " mv=(" << mv0 << "," << mv1 << ") fl=" << fl
                  << " (D/I=" << D/I << " E/I=" << E/I << ") t=" << std::setprecision(1) << (omp_get_wtime()-t0) << "s\n" << std::flush;
        if (lg > best_gl4) { best_gl4 = lg; best_gl4_st = st; if (!out_path.empty()) save_lo(best_gl4_st, out_path); }
        if (g >= 1 && mv0 == 0 && mv1 == 0 && fl < 10) break;
    }
    st = best_gl4_st;
    lam = eval_all(st, 4, D, E, I);
    std::cout << std::fixed << std::setprecision(12)
              << "[final GL4] lam=" << lam << " fl=" << tot_fl
              << " (D=" << D << " E=" << E << " I=" << I
              << " D/I=" << D/I << " E/I=" << E/I << ") t=" << std::setprecision(1) << (omp_get_wtime()-t0) << "s\n" << std::flush;
    if (!out_path.empty()) { save_lo(st, out_path); std::cout << "Saved " << out_path << "\n"; }
    return 0;
}
