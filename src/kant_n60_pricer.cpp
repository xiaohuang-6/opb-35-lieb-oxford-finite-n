// Fast C++/OpenMP Kantorovich LP column pricer for OPB P35 N=60 (or any N<=64).
// Given a radial midpoint table rm[0..B-1], dual potential phi[0..B-1], and seed
// active basis configurations, finds distinct-bin N-electron configurations minimizing
// reduced cost rc = V_ee(b, e) - sum_i phi[b_i] via O(N) coordinate descent + tangent
// re-aiming + full BB angular relaxation!
//
// Build: g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 src/kant_n60_pricer.cpp -o src/libkant60.so

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <random>
#include <vector>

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

static inline double piece_eg(int N, const double* r, const Vec3* e, Vec3* g) {
    for (int i = 0; i < N; ++i) g[i] = {0, 0, 0};
    double E = 0.0; Vec3 X[64];
    for (int i = 0; i < N; ++i) X[i] = e[i] * r[i];
    for (int i = 0; i < N; ++i) for (int j = i + 1; j < N; ++j) {
        Vec3 d = X[i] - X[j]; double d2 = d.norm2(); if (d2 < 1e-26) return 1e18;
        double inv = 1.0 / std::sqrt(d2), inv3 = inv / d2; E += inv;
        Vec3 f = d * inv3; g[i] -= f * r[i]; g[j] += f * r[j];
    }
    for (int i = 0; i < N; ++i) g[i] -= e[i] * g[i].dot(e[i]);
    return E;
}

static double relax_ang(int N, const double* r, Vec3* e, int steps) {
    Vec3 g[64], gn[64], pe[64], pg[64], en[64];
    double E = piece_eg(N, r, e, g); if (E >= 1e17) return E;
    double step = 0.25; bool hp = false;
    for (int it = 0; it < steps; ++it) {
        double g2 = 0.0, gm = 0.0;
        for (int i = 0; i < N; ++i) { double ni = g[i].norm2(); g2 += ni; if (ni > gm) gm = ni; }
        if (std::sqrt(g2) < 1e-10) break;
        if (hp) {
            double sy = 0, ss = 0;
            for (int i = 0; i < N; ++i) { Vec3 s = e[i]-pe[i], y = g[i]-pg[i]; sy += s.dot(y); ss += s.norm2(); }
            if (sy > 1e-22 && ss > 1e-26) step = std::clamp(ss/sy, 1e-6, 15.0);
        }
        double a = std::min(step, 0.45 / std::max(std::sqrt(gm), 1e-12));
        bool ok = false; double En = E;
        for (int bt = 0; bt < 12; ++bt) {
            for (int i = 0; i < N; ++i) { en[i] = e[i] - g[i]*a; en[i].normalize(); }
            En = piece_eg(N, r, en, gn);
            if (En < E) { ok = true; break; }
            a *= 0.35;
        }
        if (!ok) break;
        for (int i = 0; i < N; ++i) { pe[i]=e[i]; pg[i]=g[i]; e[i]=en[i]; g[i]=gn[i]; }
        E = En; hp = true;
    }
    return E;
}

static inline double single_E(int N, const Vec3* X, int skip, const Vec3& x) {
    double s = 0.0;
    for (int p = 0; p < N; ++p) {
        if (p == skip) continue;
        double dx = x.x - X[p].x, dy = x.y - X[p].y, dz = x.z - X[p].z;
        double d2 = dx*dx + dy*dy + dz*dz;
        if (d2 < 1e-26) return 1e18;
        s += 1.0 / std::sqrt(d2);
    }
    return s;
}

static inline double reaim_one(int N, const Vec3* X, int skip, double r, Vec3& e, int nsteps = 4) {
    double E = 0.0;
    for (int it = 0; it < nsteps; ++it) {
        double rx = e.x*r, ry = e.y*r, rz = e.z*r;
        double gx = 0, gy = 0, gz = 0; E = 0.0;
        for (int p = 0; p < N; ++p) {
            if (p == skip) continue;
            double dx = rx - X[p].x, dy = ry - X[p].y, dz = rz - X[p].z;
            double d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < 1e-26) return 1e18;
            double inv = 1.0 / std::sqrt(d2), inv3 = inv / d2;
            E += inv; gx -= dx * inv3 * r; gy -= dy * inv3 * r; gz -= dz * inv3 * r;
        }
        double dp = gx*e.x + gy*e.y + gz*e.z;
        gx -= e.x*dp; gy -= e.y*dp; gz -= e.z*dp;
        double gn = std::sqrt(gx*gx + gy*gy + gz*gz);
        if (gn < 1e-10) break;
        double stp = std::min(it == 0 ? 0.25 : 0.15, (it == 0 ? 0.35 : 0.25) / gn);
        Vec3 en(e.x - gx*stp, e.y - gy*stp, e.z - gz*stp); en.normalize();
        double En = single_E(N, X, skip, en * r);
        if (En < E) { e = en; E = En; } else break;
    }
    return E;
}

extern "C" {
// Returns number of trials computed into out_bins (n_trials*N), out_dirs (n_trials*N*3), out_E (n_trials), out_rc (n_trials)
int price_columns(int N, int B, const double* rm, const double* phi,
                  int n_seeds, const int* seed_bins, const double* seed_dirs,
                  int n_trials, int cd_passes, int ang_steps, uint64_t seed,
                  int* out_bins, double* out_dirs, double* out_E, double* out_rc) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int t = 0; t < n_trials; ++t) {
        std::mt19937_64 rng(seed ^ (0x9e3779b97f4a7c15ULL * (t + 1)));
        std::normal_distribution<double> nd(0.0, 1.0);
        int b[64]; double r[64]; Vec3 e[64], X[64];
        std::vector<uint8_t> used(B, 0);
        if (n_seeds > 0 && t % 5 != 4) {
            int s = (int)(rng() % n_seeds);
            for (int i = 0; i < N; ++i) {
                int bi = std::clamp(seed_bins[s*N + i], 0, B - 1);
                while (used[bi]) bi = (bi + 1) % B;
                b[i] = bi; used[bi] = 1;
                e[i] = {seed_dirs[(s*N+i)*3], seed_dirs[(s*N+i)*3+1], seed_dirs[(s*N+i)*3+2]};
                e[i].normalize();
            }
            // Perturb 1..8 electrons to explore away from seed basis
            int np = (t % 5 == 0) ? 0 : (1 + (int)(rng() % std::min(10, N)));
            for (int p = 0; p < np; ++p) {
                int i = (int)(rng() % N);
                int old = b[i]; used[old] = 0;
                int span = (t % 5 == 1) ? std::max(4, B / 60) : std::max(8, B / 10);
                int nb = std::clamp(old + (int)(rng() % (2*span + 1)) - span, 0, B - 1);
                while (used[nb]) nb = (nb + 1) % B;
                b[i] = nb; used[nb] = 1;
            }
        } else {
            // Stratified random initialization
            for (int i = 0; i < N; ++i) {
                int lo = (i * B) / N, hi = std::max(lo + 1, ((i + 1) * B) / N);
                int bi = lo + (int)(rng() % (hi - lo));
                while (used[bi]) bi = (bi + 1) % B;
                b[i] = bi; used[bi] = 1;
                e[i] = {nd(rng), nd(rng), nd(rng)}; e[i].normalize();
            }
        }
        for (int i = 0; i < N; ++i) { r[i] = rm[b[i]]; X[i] = e[i] * r[i]; }
        relax_ang(N, r, e, 25);
        for (int i = 0; i < N; ++i) X[i] = e[i] * r[i];

        // Coordinate descent minimizing V_ee(b, e) - sum_i phi[b_i]
        for (int pass = 0; pass < cd_passes; ++pass) {
            bool moved = false;
            int offset = (int)(rng() % N);
            for (int ii = 0; ii < N; ++ii) {
                int i = (ii + offset) % N;
                int cur_b = b[i];
                double best_val = single_E(N, X, i, X[i]) - phi[cur_b];
                int best_b = cur_b; Vec3 best_e = e[i];
                // Scan 24 local +/- bins + 20 random global bins!
                int loc_span = std::max(6, B / 80);
                for (int c = 0; c < 44; ++c) {
                    int nb;
                    if (c < 24) nb = std::clamp(cur_b + (int)(rng() % (2*loc_span + 1)) - loc_span, 0, B - 1);
                    else nb = (int)(rng() % B);
                    if (used[nb]) continue;
                    double rn = rm[nb];
                    Vec3 en = e[i];
                    double val = single_E(N, X, i, en * rn) - phi[nb];
                    if (val < best_val + 0.08) {
                        val = reaim_one(N, X, i, rn, en, 3) - phi[nb];
                    }
                    if (val < best_val - 1e-10) {
                        best_val = val; best_b = nb; best_e = en;
                    }
                }
                if (best_b != cur_b) {
                    used[cur_b] = 0; used[best_b] = 1;
                    b[i] = best_b; r[i] = rm[best_b]; e[i] = best_e; X[i] = e[i] * r[i];
                    moved = true;
                }
            }
            if (!moved) break;
            if (pass % 2 == 1) {
                relax_ang(N, r, e, 25);
                for (int i = 0; i < N; ++i) X[i] = e[i] * r[i];
            }
        }
        double E = relax_ang(N, r, e, ang_steps);
        double psum = 0.0; for (int i = 0; i < N; ++i) psum += phi[b[i]];
        // Sort by bin for canonical deduplication
        int ord[64]; for (int i = 0; i < N; ++i) ord[i] = i;
        std::sort(ord, ord + N, [&](int a, int c) { return b[a] < b[c]; });
        for (int i = 0; i < N; ++i) {
            out_bins[t*N + i] = b[ord[i]];
            out_dirs[(t*N+i)*3+0] = e[ord[i]].x;
            out_dirs[(t*N+i)*3+1] = e[ord[i]].y;
            out_dirs[(t*N+i)*3+2] = e[ord[i]].z;
        }
        out_E[t] = E;
        out_rc[t] = E - psum;
    }
    return n_trials;
}

// Fast exact marginal-preserving 2x split: each column c -> (ca=2c+s, cb=2c+1-s)
// optimizing s_i in {0,1} to minimize V_ee(ca, d) + V_ee(cb, d)!
int refine_2x_flip(int N, int M, const double* rm2, const int* in_bins,
                   const double* in_dirs, int* out_a, int* out_b, int max_passes) {
    int tot = 0;
    #pragma omp parallel for reduction(+:tot) schedule(dynamic, 8)
    for (int k = 0; k < M; ++k) {
        int ba[64], bb[64];
        Vec3 e[64], Xa[64], Xb[64];
        for (int i = 0; i < N; ++i) {
            int bi = in_bins[(size_t)k * N + i];
            int s = i & 1;
            ba[i] = 2 * bi + s;
            bb[i] = 2 * bi + (1 - s);
            e[i] = {in_dirs[((size_t)k*N+i)*3], in_dirs[((size_t)k*N+i)*3+1], in_dirs[((size_t)k*N+i)*3+2]};
            e[i].normalize();
            Xa[i] = e[i] * rm2[ba[i]];
            Xb[i] = e[i] * rm2[bb[i]];
        }
        int fl = 0;
        for (int p = 0; p < max_passes; ++p) {
            int pf = 0;
            for (int i = 0; i < N; ++i) {
                double cur = single_E(N, Xa, i, Xa[i]) + single_E(N, Xb, i, Xb[i]);
                Vec3 nXa = e[i] * rm2[bb[i]];
                Vec3 nXb = e[i] * rm2[ba[i]];
                double alt = single_E(N, Xa, i, nXa) + single_E(N, Xb, i, nXb);
                if (alt < cur - 1e-12) {
                    std::swap(ba[i], bb[i]);
                    Xa[i] = nXa;
                    Xb[i] = nXb;
                    pf++;
                }
            }
            fl += pf;
            if (pf == 0) break;
        }
        // Sort each child canonically by bin
        for (int i = 0; i < N; ++i) { out_a[(size_t)k*N+i] = ba[i]; out_b[(size_t)k*N+i] = bb[i]; }
        tot += fl;
    }
    return tot;
}
}

static constexpr double GL4_X[4] = {0.06943184420297371, 0.33000947820757187,
                                    0.66999052179242813, 0.93056815579702629};
static constexpr double GL4_W[4] = {0.17392742256872693, 0.32607257743127307,
                                    0.32607257743127307, 0.17392742256872693};

static double piece_gl4_E(int N, const double* r0, const double* r1, const Vec3* e) {
    double E = 0.0, r[64]; Vec3 X[64];
    for (int q = 0; q < 4; ++q) {
        double s = GL4_X[q], w = GL4_W[q];
        for (int i = 0; i < N; ++i) { r[i] = r0[i] + (r1[i] - r0[i]) * s; X[i] = e[i] * r[i]; }
        for (int i = 0; i < N; ++i) for (int j = i + 1; j < N; ++j) {
            double d2 = (X[i] - X[j]).norm2();
            if (d2 < 1e-28) return 1e18;
            E += w / std::sqrt(d2);
        }
    }
    return E;
}

extern "C" int flip_signs_gl4(int N, int M, double* r0_all, double* r1_all,
                              const double* dirs_all, const int* can_flip,
                              int* out_flips, int max_passes) {
    int tot = 0;
    for (int p = 0; p < max_passes; ++p) {
        int fl = 0;
        #pragma omp parallel for reduction(+:fl) schedule(dynamic, 8)
        for (int k = 0; k < M; ++k) {
            double* r0 = &r0_all[(size_t)k * N];
            double* r1 = &r1_all[(size_t)k * N];
            Vec3 e[64];
            for (int i = 0; i < N; ++i)
                e[i] = {dirs_all[((size_t)k*N+i)*3], dirs_all[((size_t)k*N+i)*3+1], dirs_all[((size_t)k*N+i)*3+2]};
            double cur = piece_gl4_E(N, r0, r1, e);
            for (int i = 0; i < N; ++i) {
                if (!can_flip[(size_t)k * N + i]) continue;
                std::swap(r0[i], r1[i]);
                double et = piece_gl4_E(N, r0, r1, e);
                if (et < cur - 1e-12) {
                    cur = et;
                    out_flips[(size_t)k * N + i] ^= 1;
                    fl++;
                } else {
                    std::swap(r0[i], r1[i]);
                }
            }
        }
        tot += fl;
        if (fl < 5) break;
    }
    return tot;
}
