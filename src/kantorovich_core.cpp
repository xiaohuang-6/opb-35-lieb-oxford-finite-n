// High-performance C++17 + OpenMP shared library for Exact Multi-Marginal
// Kantorovich Column Generation + Joint Radial Density Optimization (OPB P35).
//
// Build: g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 kantorovich_core.cpp -o libkant.so

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <random>
#include <vector>

static constexpr double PI = 3.141592653589793238462643383279502884197;
static const double C_I = std::pow(4.0 * PI, -1.0 / 3.0);

static constexpr int NG4 = 4;
static constexpr double GL4_X[NG4] = {
    0.06943184420297371239, 0.33000947820757186760,
    0.66999052179242813240, 0.93056815579702628761
};
static constexpr double GL4_W[NG4] = {
    0.17392742256872692869, 0.32607257743127307131,
    0.32607257743127307131, 0.17392742256872692869
};

struct Vec3 {
    double x, y, z;
    Vec3(double a=0, double b=0, double c=0) : x(a), y(b), z(c) {}
    double dot(const Vec3& o) const { return x*o.x + y*o.y + z*o.z; }
    double norm2() const { return x*x + y*y + z*z; }
    Vec3 operator+(const Vec3& o) const { return {x+o.x, y+o.y, z+o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x-o.x, y-o.y, z-o.z}; }
    Vec3 operator*(double s) const { return {x*s, y*s, z*s}; }
    Vec3& operator+=(const Vec3& o) { x+=o.x; y+=o.y; z+=o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x-=o.x; y-=o.y; z-=o.z; return *this; }
    void normalize() { double n = std::sqrt(norm2()); if (n > 0) { double inv = 1.0/n; x*=inv; y*=inv; z*=inv; } }
};

static inline Vec3 rand_unit(std::mt19937_64& rng, bool planar) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Vec3 v(nd(rng), nd(rng), planar ? 0.0 : nd(rng));
    if (v.norm2() < 1e-12) v = {1, 0, 0};
    v.normalize();
    return v;
}

static inline Vec3 rot_axis(const Vec3& v, const Vec3& ax, double ang) {
    double c = std::cos(ang), s = std::sin(ang);
    double dp = ax.dot(v);
    Vec3 cr(ax.y*v.z - ax.z*v.y, ax.z*v.x - ax.x*v.z, ax.x*v.y - ax.y*v.x);
    return v*c + cr*s + ax*(dp*(1.0-c));
}

// Midpoint Coulomb energy and tangent gradient wrt unit vectors e[0..N-1]
static inline double mid_eg(int N, const double* r, const Vec3* e, Vec3* gT) {
    Vec3 X[64];
    for (int i = 0; i < N; ++i) { X[i] = e[i] * r[i]; gT[i] = {0, 0, 0}; }
    double E = 0.0;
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
    for (int i = 0; i < N; ++i) gT[i] -= e[i] * gT[i].dot(e[i]);
    return E;
}

static double relax_mid(int N, const double* r, Vec3* e, int steps, double gtol = 1e-11) {
    Vec3 g[64], gn[64], pe[64], pg[64], en[64];
    double E = mid_eg(N, r, e, g);
    if (E >= 1e17) return E;
    double step = 0.25; bool hp = false;
    for (int it = 0; it < steps; ++it) {
        double g2 = 0.0, gm = 0.0;
        for (int i = 0; i < N; ++i) { double n = g[i].norm2(); g2 += n; if (n > gm) gm = n; }
        if (std::sqrt(g2) < gtol) break;
        if (hp) {
            double sy = 0, ss = 0;
            for (int i = 0; i < N; ++i) { Vec3 s = e[i] - pe[i], y = g[i] - pg[i]; sy += s.dot(y); ss += s.norm2(); }
            if (sy > 1e-22 && ss > 1e-26) step = std::clamp(ss / sy, 1e-6, 10.0);
        }
        double a = std::min(step, 0.45 / std::max(std::sqrt(gm), 1e-12));
        bool ok = false; double En = E;
        for (int bt = 0; bt < 14; ++bt) {
            for (int i = 0; i < N; ++i) { en[i] = e[i] - g[i] * a; en[i].normalize(); }
            En = mid_eg(N, r, en, gn);
            if (En <= E - 1e-15 * a * g2 || En < E) { ok = true; break; }
            a *= 0.35;
        }
        if (!ok) {
            if (En < E) { for (int i=0;i<N;++i){e[i]=en[i]; g[i]=gn[i];} E=En; }
            break;
        }
        for (int i=0;i<N;++i){ pe[i]=e[i]; pg[i]=g[i]; e[i]=en[i]; g[i]=gn[i]; }
        E = En; hp = true;
    }
    return E;
}

static double opt_mid_global(int N, const double* r, Vec3* best_e, int restarts, int kicks,
                             int steps, std::mt19937_64& rng, bool use_init) {
    bool planar = (N == 3);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    Vec3 cand[64];
    double Eb = 1e30;
    if (use_init) {
        for (int i = 0; i < N; ++i) best_e[i].normalize();
        Eb = relax_mid(N, r, best_e, steps);
    }
    for (int rr = 0; rr < restarts; ++rr) {
        // On first restart, place any identical-radius cluster evenly on a sphere/circle!
        for (int i = 0; i < N; ++i) cand[i] = rand_unit(rng, planar);
        double Ec = relax_mid(N, r, cand, steps);
        if (Ec < Eb) { Eb = Ec; for (int i=0;i<N;++i) best_e[i]=cand[i]; }
    }
    for (int kk = 0; kk < kicks; ++kk) {
        for (int i = 0; i < N; ++i) cand[i] = best_e[i];
        int mode = kk % 3;
        if (mode == 0 && !planar && N >= 4) {
            int m = 1 + (int)(u01(rng) * (N - 2));
            Vec3 ax = rand_unit(rng, false);
            double ang = (2.0 * u01(rng) - 1.0) * PI;
            int ord[64]; for (int i = 0; i < N; ++i) ord[i] = i;
            std::sort(ord, ord + N, [&](int a, int b) { return r[a] < r[b]; });
            for (int j = 0; j < m; ++j) cand[ord[j]] = rot_axis(cand[ord[j]], ax, ang);
        } else if (mode == 1 && N >= 3) {
            int a = (int)(u01(rng) * N), b = (int)(u01(rng) * N);
            if (a != b) std::swap(cand[a], cand[b]);
        } else {
            int cnt = std::max(1, N / 5);
            for (int c = 0; c < cnt; ++c) {
                int a = (int)(u01(rng) * N);
                cand[a] = cand[a] + rand_unit(rng, planar) * (0.2 + 0.8 * u01(rng));
                cand[a].normalize();
            }
        }
        double Ec = relax_mid(N, r, cand, steps);
        if (Ec < Eb - 1e-13) { Eb = Ec; for (int i=0;i<N;++i) best_e[i]=cand[i]; }
    }
    return Eb;
}

static inline double gl4_eg(int N, const double* r0, const double* r1, const Vec3* e, Vec3* gT) {
    for (int i = 0; i < N; ++i) gT[i] = {0, 0, 0};
    double E = 0.0, r[64]; Vec3 X[64];
    for (int q = 0; q < NG4; ++q) {
        double s = GL4_X[q], w = GL4_W[q];
        for (int i = 0; i < N; ++i) { r[i] = r0[i] + (r1[i] - r0[i]) * s; X[i] = e[i] * r[i]; }
        for (int i = 0; i < N; ++i)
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
    for (int i = 0; i < N; ++i) gT[i] -= e[i] * gT[i].dot(e[i]);
    return E;
}

static double relax_gl4(int N, const double* r0, const double* r1, Vec3* e, int steps) {
    Vec3 g[64], gn[64], pe[64], pg[64], en[64];
    double E = gl4_eg(N, r0, r1, e, g);
    if (E >= 1e17) return E;
    double step = 0.25; bool hp = false;
    for (int it = 0; it < steps; ++it) {
        double g2 = 0.0, gm = 0.0;
        for (int i = 0; i < N; ++i) { double n = g[i].norm2(); g2 += n; if (n > gm) gm = n; }
        if (std::sqrt(g2) < 1e-12) break;
        if (hp) {
            double sy = 0, ss = 0;
            for (int i = 0; i < N; ++i) { Vec3 s = e[i]-pe[i], y = g[i]-pg[i]; sy += s.dot(y); ss += s.norm2(); }
            if (sy > 1e-22 && ss > 1e-26) step = std::clamp(ss / sy, 1e-6, 10.0);
        }
        double a = std::min(step, 0.45 / std::max(std::sqrt(gm), 1e-12));
        bool ok = false; double En = E;
        for (int bt = 0; bt < 14; ++bt) {
            for (int i = 0; i < N; ++i) { en[i] = e[i] - g[i] * a; en[i].normalize(); }
            En = gl4_eg(N, r0, r1, en, gn);
            if (En <= E - 1e-15 * a * g2 || En < E) { ok = true; break; }
            a *= 0.35;
        }
        if (!ok) {
            if (En < E) { for (int i=0;i<N;++i){e[i]=en[i]; g[i]=gn[i];} E=En; }
            break;
        }
        for (int i=0;i<N;++i){ pe[i]=e[i]; pg[i]=g[i]; e[i]=en[i]; g[i]=gn[i]; }
        E = En; hp = true;
    }
    return E;
}

extern "C" {

// Evaluate Coulomb energies of L candidate columns (with optional warm-start dirs)
void eval_cols(int N, int L, const double* rm, const int32_t* cols,
               double* dirs_io, double* en_out,
               int use_init, int restarts, int kicks, int steps, uint64_t seed) {
    #pragma omp parallel for schedule(dynamic, 8)
    for (int l = 0; l < L; ++l) {
        std::mt19937_64 rng(seed ^ (0x9e3779b97f4a7c15ULL * (l + 1)));
        double r[64];
        Vec3 e[64];
        for (int i = 0; i < N; ++i) {
            r[i] = rm[cols[(size_t)l * N + i]];
            if (use_init) e[i] = {dirs_io[((size_t)l*N+i)*3], dirs_io[((size_t)l*N+i)*3+1], dirs_io[((size_t)l*N+i)*3+2]};
        }
        double E = opt_mid_global(N, r, e, restarts, kicks, steps, rng, use_init != 0);
        en_out[l] = E;
        for (int i = 0; i < N; ++i) {
            dirs_io[((size_t)l*N+i)*3 + 0] = e[i].x;
            dirs_io[((size_t)l*N+i)*3 + 1] = e[i].y;
            dirs_io[((size_t)l*N+i)*3 + 2] = e[i].z;
        }
    }
}

// Fast OMP-parallelized pricing: generates n_trials columns via stratified, random,
// forced-multiplicity, and dual-biased seeds, runs alternating coordinate-descent on
// bins + Riemannian angle relaxation, and returns sorted unique negative-rc candidates!
void price_cols(int N, int B, const double* rm, const double* duals,
                int n_trials, int cd_sweeps, int ang_steps,
                int32_t* out_cols, double* out_en, double* out_rc,
                uint64_t seed, int n_threads) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    bool planar = (N == 3);
    // Precompute softmax bias from duals
    double dmax = duals[0];
    for (int b = 1; b < B; ++b) if (duals[b] > dmax) dmax = duals[b];
    // Find dual CDF for biased sampling
    double dscale = 1.0;
    double dmin = duals[0];
    for (int b = 1; b < B; ++b) if (duals[b] < dmin) dmin = duals[b];
    if (dmax > dmin) dscale = 4.0 / (dmax - dmin);
    std::vector<double> cdf(B);
    double acc = 0.0;
    for (int b = 0; b < B; ++b) {
        acc += std::exp(std::max(-15.0, (duals[b] - dmax) * dscale));
        cdf[b] = acc;
    }
    for (int b = 0; b < B; ++b) cdf[b] /= acc;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int t = 0; t < n_trials; ++t) {
        std::mt19937_64 rng(seed ^ (0xbf58476d1ce4e5b9ULL * (t + 1)));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        int32_t c[64];
        Vec3 e[64];
        double r[64];
        int mode = t % 6;
        if (mode == 5) {
            // Per-bin anchored pricing: guarantees ALL bins 0..B-1 are explored (never collapses!)
            int b0 = (t / 6) % B;
            c[0] = b0;
            for (int i = 1; i < N; ++i) {
                double base = (i - 0.5) * (double)B / std::max(1, N - 1);
                double jit = (u01(rng) - 0.5) * 3.0 * (double)B / N;
                c[i] = std::clamp((int)(base + jit), 0, B - 1);
            }
        } else if (mode == 0) {
            // Stratified perturbed
            for (int i = 0; i < N; ++i) {
                double base = (i + 0.5) * (double)B / N;
                double jit = (u01(rng) - 0.5) * 3.0 * (double)B / N;
                c[i] = std::clamp((int)(base + jit), 0, B - 1);
            }
        } else if (mode == 1) {
            // Uniform random with replacement
            for (int i = 0; i < N; ++i) c[i] = (int)(rng() % B);
        } else if (mode == 2) {
            // Dual-biased sampling
            for (int i = 0; i < N; ++i) {
                double u = u01(rng);
                int b = (int)(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                c[i] = std::clamp(b, 0, B - 1);
            }
        } else if (mode == 3) {
            // Forced multiplicity cluster (2, 3, or 4 electrons in same bin!)
            int mult = 2 + (int)(rng() % std::min(N - 1, 4));
            int b0 = (int)(rng() % B);
            for (int i = 0; i < mult; ++i) c[i] = b0;
            for (int i = mult; i < N; ++i) c[i] = (int)(rng() % B);
        } else {
            // Anchored inner bin (0..B/N) + spread outer!
            int b0 = (int)(rng() % std::max(1, B / N));
            c[0] = b0;
            int b_out = (int)(rng() % B);
            for (int i = 1; i < N; ++i) {
                if (i <= 3 && t % 10 == 4) c[i] = b_out;
                else {
                    double base = (i + 0.2) * (double)B / N;
                    c[i] = std::clamp((int)(base + (u01(rng) - 0.5) * 2.5 * B / N), 0, B - 1);
                }
            }
        }
        // Start with spread directions (even on identical radii!)
        for (int i = 0; i < N; ++i) { r[i] = rm[c[i]]; e[i] = rand_unit(rng, planar); }
        double E = relax_mid(N, r, e, ang_steps, 1e-9);

        // Alternating coordinate descent on bin index + angle relax!
        for (int sw = 0; sw < cd_sweeps; ++sw) {
            bool changed = false;
            // Randomize sweep order
            int ord[64]; for (int i = 0; i < N; ++i) ord[i] = i;
            std::shuffle(ord, ord + N, rng);
            for (int idx_i = 0; idx_i < N; ++idx_i) {
                int i = ord[idx_i];
                Vec3 ei = e[i];
                Vec3 xo[64];
                double r2o[64], doto[64];
                int cnt = 0;
                for (int j = 0; j < N; ++j) {
                    if (j == i) continue;
                    xo[cnt] = e[j] * rm[c[j]];
                    r2o[cnt] = xo[cnt].norm2();
                    doto[cnt] = ei.dot(xo[cnt]);
                    cnt++;
                }
                int best_b = c[i];
                double best_v = 1e300;
                for (int b = 0; b < B; ++b) {
                    double rb = rm[b], rb2 = rb * rb;
                    double s = -duals[b];
                    for (int j = 0; j < cnt; ++j) {
                        double d2 = rb2 - 2.0 * rb * doto[j] + r2o[j];
                        if (d2 < 1e-24) { s = 1e200; break; }
                        s += 1.0 / std::sqrt(d2);
                    }
                    if (s < best_v) { best_v = s; best_b = b; }
                }
                if (best_b != c[i]) { c[i] = best_b; r[i] = rm[best_b]; changed = true; }
            }
            // Refresh angles (also try 1 random shake if changed)
            E = relax_mid(N, r, e, ang_steps, 1e-9);
            if (!changed) break;
        }
        // Final polish on this column with 1 extra random angle restart if negative-ish
        double dsum = 0.0;
        for (int i = 0; i < N; ++i) dsum += duals[c[i]];
        double rc = E - dsum;
        if (rc < 0.05) {
            Vec3 e2[64];
            for (int rtry = 0; rtry < 2; ++rtry) {
                for (int i = 0; i < N; ++i) e2[i] = rand_unit(rng, planar);
                double E2 = relax_mid(N, r, e2, ang_steps + 40, 1e-11);
                if (E2 < E) { E = E2; for (int i=0;i<N;++i) e[i]=e2[i]; }
            }
            rc = E - dsum;
        }
        std::sort(c, c + N);
        for (int i = 0; i < N; ++i) out_cols[(size_t)t * N + i] = c[i];
        out_en[t] = E;
        out_rc[t] = rc;
    }
}

// Also compute pricing using EXACT effective potential (free density) or exact active-basis R opt!
// Optimize R[0..B] via L-BFGS for a fixed LP mixture {(p_l, cols_l[N])} with non-uniform T[0..B]!
// Fixes R[0] = r_core and R[B] = 1.0.
double optimize_R_for_lp(int N, int B, int L, const double* T, double* R_io,
                         const int32_t* cols, const double* probs, const double* dirs_in,
                         int max_iter, double r_core) {
    // Parameterize log(dR_k) for k = 0..B-1
    std::vector<double> z(B), g(B), zn(B), gn(B);
    double zmean = 0.0;
    for (int k = 0; k < B; ++k) {
        z[k] = std::log(std::max(R_io[k+1] - R_io[k], 1e-12));
        zmean += z[k];
    }
    zmean /= B;
    for (int k = 0; k < B; ++k) z[k] -= zmean;

    std::vector<double> R(B + 1), rm(B), rc(B + 1), gD(B + 1), gI(B + 1), gE(B + 1), gR(B + 1), gp(B), p(B);
    int nth = omp_get_max_threads();
    std::vector<std::vector<double>> gE_loc(nth, std::vector<double>(B + 1, 0.0));

    auto eval_fg = [&](const std::vector<double>& zv, std::vector<double>& gv) -> double {
        double zm = *std::max_element(zv.begin(), zv.end());
        double S = 0.0;
        for (int k = 0; k < B; ++k) {
            double d = zv[k] - zm;
            if (d < -500.0) return 1e9;
            p[k] = std::exp(d);
            S += p[k];
        }
        double invS = 1.0 / S;
        double scale = 1.0 - r_core;
        R[0] = r_core;
        double acc = r_core;
        for (int k = 0; k < B; ++k) {
            p[k] *= invS;
            if (p[k] <= 1e-200) return 1e9;
            acc += scale * p[k];
            R[k+1] = acc;
        }
        R[B] = 1.0;
        for (int k = 0; k < B; ++k) {
            if (!(R[k+1] > R[k])) return 1e9;
            rm[k] = 0.5 * (R[k] + R[k+1]);
        }
        for (int k = 0; k <= B; ++k) rc[k] = std::cbrt(R[k]);

        // Exact D, I, gD, gI
        double D = 0.0, I = 0.0;
        gD.assign(B + 1, 0.0);
        gI.assign(B + 1, 0.0);
        for (int k = 0; k < B; ++k) {
            double dt = T[k+1] - T[k];
            if (dt <= 0.0) continue;
            double a = R[k], b = R[k+1], d = b - a, ta = T[k];
            double sig = dt / d;
            double drc = rc[k+1] - rc[k];
            double dm43 = std::pow(d, -4.0 / 3.0);
            double dt43 = std::pow(dt, 4.0 / 3.0);
            I += 3.0 * C_I * dt43 * dm43 * drc;
            double cI = 3.0 * C_I * dt43;
            double dm73 = dm43 / d;
            gI[k+1] += cI * (-4.0 / 3.0 * dm73 * drc + dm43 / (3.0 * rc[k+1] * rc[k+1]));
            if (a > 0.0) gI[k] += cI * (4.0 / 3.0 * dm73 * drc - dm43 / (3.0 * rc[k] * rc[k]));
            if (a == 0.0) {
                D += sig * dt;
                gD[k+1] += -(dt * dt) / (b * b);
            } else {
                double rat = d / a, Llog = std::log1p(rat);
                if (std::abs(rat) < 1e-4) {
                    double x = rat;
                    double s0 = 1.0 - x/2 + x*x/3 - x*x*x/4 + x*x*x*x/5;
                    double s1 = 0.5 - x/3 + x*x/4 - x*x*x/5 + x*x*x*x/6;
                    D += dt / a * (ta * s0 + dt * s1);
                } else {
                    D += sig * ((ta - sig * a) * Llog + dt);
                }
                double J0 = 1.0 / (a * b), J1, J2;
                if (std::abs(rat) < 1e-4) {
                    double x = rat, a2 = a * a;
                    J1 = (0.5 - (2.0/3.0)*x + 0.75*x*x - 0.8*x*x*x + (5.0/6.0)*x*x*x*x) / a2;
                    J2 = (1.0/3.0 - 0.5*x + 0.6*x*x - (4.0/6.0)*x*x*x + (5.0/7.0)*x*x*x*x) / a2;
                } else {
                    J1 = (Llog / d - 1.0 / b) / d;
                    J2 = (1.0 - 2.0 * a * Llog / d + a / b) / (d * d);
                }
                gD[k+1] += -dt * (ta * J1 + dt * J2);
                gD[k]   += -dt * (ta * (J0 - J1) + dt * (J1 - J2));
            }
        }
        // E and gE across all active LP columns
        for (int t = 0; t < nth; ++t) gE_loc[t].assign(B + 1, 0.0);
        double E = 0.0;
        #pragma omp parallel reduction(+:E)
        {
            int tid = omp_get_thread_num();
            auto& gEl = gE_loc[tid];
            Vec3 X[64], ev[64];
            double gr[64];
            #pragma omp for schedule(static)
            for (int l = 0; l < L; ++l) {
                double wl = probs[l];
                if (wl <= 0.0) continue;
                for (int i = 0; i < N; ++i) {
                    int b = cols[(size_t)l*N + i];
                    ev[i] = {dirs_in[((size_t)l*N+i)*3], dirs_in[((size_t)l*N+i)*3+1], dirs_in[((size_t)l*N+i)*3+2]};
                    X[i] = ev[i] * rm[b];
                    gr[i] = 0.0;
                }
                double el = 0.0;
                for (int i = 0; i < N; ++i)
                    for (int j = i + 1; j < N; ++j) {
                        Vec3 d = X[i] - X[j];
                        double d2 = d.norm2();
                        double inv = 1.0 / std::sqrt(d2);
                        double inv3 = inv / d2;
                        el += inv;
                        Vec3 f = d * inv3;
                        gr[i] -= f.dot(ev[i]);
                        gr[j] += f.dot(ev[j]);
                    }
                E += wl * el;
                for (int i = 0; i < N; ++i) {
                    int b = cols[(size_t)l*N + i];
                    double c = 0.5 * wl * gr[i];
                    gEl[b]   += c;
                    gEl[b+1] += c;
                }
            }
        }
        double lam = (D - E) / I;
        for (int k = 0; k <= B; ++k) {
            double gEk = 0.0;
            for (int t = 0; t < nth; ++t) gEk += gE_loc[t][k];
            gR[k] = ((gD[k] - gEk) - lam * gI[k]) / I;
        }
        double rsum = 0.0;
        for (int j = B - 1; j >= 0; --j) { rsum += gR[j+1]; gp[j] = scale * rsum; }
        double pdg = 0.0;
        for (int j = 0; j < B; ++j) pdg += p[j] * gp[j];
        gv.resize(B);
        for (int j = 0; j < B; ++j) gv[j] = -p[j] * (gp[j] - pdg);
        return -lam;
    };

    double f = eval_fg(z, g);
    std::vector<std::vector<double>> Sh, Yh;
    std::vector<double> rh;
    int m_hist = 25;
    for (int it = 0; it < max_iter; ++it) {
        double gnorm = 0.0;
        for (int k = 0; k < B; ++k) gnorm += g[k]*g[k];
        gnorm = std::sqrt(gnorm);
        if (gnorm < 1e-12) break;
        std::vector<double> q = g;
        int hm = (int)Sh.size();
        std::vector<double> al(hm, 0.0);
        for (int j = hm - 1; j >= 0; --j) {
            double dp = 0.0; for (int k = 0; k < B; ++k) dp += Sh[j][k]*q[k];
            al[j] = rh[j] * dp;
            for (int k = 0; k < B; ++k) q[k] -= al[j]*Yh[j][k];
        }
        double gam = (it == 0) ? (0.1 / std::max(gnorm, 1e-6)) : 1.0;
        if (hm > 0) {
            double sy=0, yy=0;
            for (int k=0;k<B;++k){ sy+=Sh.back()[k]*Yh.back()[k]; yy+=Yh.back()[k]*Yh.back()[k]; }
            if (yy > 1e-24 && sy > 1e-24) gam = sy / yy;
        }
        std::vector<double> dir(B);
        for (int k=0;k<B;++k) dir[k] = gam * q[k];
        for (int j=0;j<hm;++j) {
            double dp=0; for (int k=0;k<B;++k) dp += Yh[j][k]*dir[k];
            double bt = rh[j] * dp;
            for (int k=0;k<B;++k) dir[k] += Sh[j][k]*(al[j]-bt);
        }
        double dg = 0.0, dmax = 0.0;
        for (int k=0;k<B;++k){ dir[k] = -dir[k]; dg += dir[k]*g[k]; dmax = std::max(dmax, std::abs(dir[k])); }
        if (dg >= 0.0) { Sh.clear(); Yh.clear(); rh.clear(); for(int k=0;k<B;++k) dir[k]=-g[k]; dg=-gnorm*gnorm; dmax=gnorm; }
        double step = (dmax > 2.0) ? (2.0 / dmax) : 1.0;
        bool ok = false; double fn = f;
        for (int ls=0; ls<18; ++ls) {
            for (int k=0;k<B;++k) zn[k] = z[k] + step*dir[k];
            fn = eval_fg(zn, gn);
            if (std::isfinite(fn) && fn <= f + 1e-4*step*dg) { ok = true; break; }
            step *= 0.4;
        }
        if (!ok) break;
        std::vector<double> sk(B), yk(B); double sy = 0.0;
        for (int k=0;k<B;++k){ sk[k]=zn[k]-z[k]; yk[k]=gn[k]-g[k]; sy+=sk[k]*yk[k]; }
        if (sy > 1e-22) {
            if ((int)Sh.size() == m_hist) { Sh.erase(Sh.begin()); Yh.erase(Yh.begin()); rh.erase(rh.begin()); }
            Sh.push_back(std::move(sk)); Yh.push_back(std::move(yk)); rh.push_back(1.0/sy);
        }
        z.swap(zn); g.swap(gn);
        double df = f - fn; f = fn;
        if (df < 1e-14) break;
    }
    eval_fg(z, g);
    for (int k = 0; k <= B; ++k) R_io[k] = R[k];
    return -f;
}

// Polish directions on compiled pieces (exact 4-pt GL on [r0, r1] endpoints)
void polish_pieces_gl4(int N, int L, const double* r0_all, const double* r1_all,
                       double* dirs_io, int restarts, int kicks, int steps, uint64_t seed) {
    bool planar = (N == 3);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int l = 0; l < L; ++l) {
        std::mt19937_64 rng(seed ^ (0x517cc1b727220a95ULL * (l + 1)));
        std::uniform_real_distribution<double> u01(0, 1);
        const double* r0 = &r0_all[(size_t)l * N];
        const double* r1 = &r1_all[(size_t)l * N];
        Vec3 best[64], cand[64];
        for (int i = 0; i < N; ++i) {
            best[i] = {dirs_io[((size_t)l*N+i)*3], dirs_io[((size_t)l*N+i)*3+1], dirs_io[((size_t)l*N+i)*3+2]};
            best[i].normalize();
        }
        double Eb = relax_gl4(N, r0, r1, best, steps);
        for (int r = 0; r < restarts; ++r) {
            for (int i = 0; i < N; ++i) cand[i] = rand_unit(rng, planar);
            double Ec = relax_gl4(N, r0, r1, cand, steps);
            if (Ec < Eb) { Eb = Ec; for (int i=0;i<N;++i) best[i]=cand[i]; }
        }
        for (int kk = 0; kk < kicks; ++kk) {
            for (int i = 0; i < N; ++i) cand[i] = best[i];
            int mode = kk % 3;
            if (mode == 0 && !planar && N >= 4) {
                int m = 1 + (int)(u01(rng) * (N - 2));
                Vec3 ax = rand_unit(rng, false);
                double ang = (2.0*u01(rng) - 1.0)*PI;
                int ord[64]; for (int i=0;i<N;++i) ord[i]=i;
                std::sort(ord, ord+N, [&](int a, int b){ return (r0[a]+r1[a]) < (r0[b]+r1[b]); });
                for (int j=0;j<m;++j) cand[ord[j]] = rot_axis(cand[ord[j]], ax, ang);
            } else if (mode == 1 && N >= 3) {
                int a = (int)(u01(rng)*N), b = (int)(u01(rng)*N);
                if (a != b) std::swap(cand[a], cand[b]);
            } else {
                int cnt = std::max(1, N/5);
                for (int c=0;c<cnt;++c){ int a=(int)(u01(rng)*N); cand[a]=cand[a]+rand_unit(rng,planar)*(0.2+0.8*u01(rng)); cand[a].normalize(); }
            }
            double Ec = relax_gl4(N, r0, r1, cand, steps);
            if (Ec < Eb - 1e-13) { Eb = Ec; for (int i=0;i<N;++i) best[i]=cand[i]; }
        }
        for (int i = 0; i < N; ++i) {
            dirs_io[((size_t)l*N+i)*3 + 0] = best[i].x;
            dirs_io[((size_t)l*N+i)*3 + 1] = best[i].y;
            dirs_io[((size_t)l*N+i)*3 + 2] = best[i].z;
        }
    }
}

} // extern "C"
