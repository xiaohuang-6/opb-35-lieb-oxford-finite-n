// Fast C++/OpenMP Kantorovich LP column pricer v4 for OPB P35!
// BIG UPGRADE over v1..v3:
//   - Allows same-shell multi-electron Thomson clusters (1 <= mult <= max_mult <= 64,
//     e.g. m=2 antipodal pairs, m=3 triangles, m=4 tetrahedra, m=6 octahedra, m=12
//     icosahedra — all 100% legal in check.py via counter-moving speed=+/-m!).
//   - When probing an occupied bin nb (used[nb] >= 1), proposes antipodal /
//     orthogonal candidate unit directions instead of colliding with occupant!
//   - Includes shell-cluster random initializations alongside seed-perturbed and
//     stratified random starts!
// Build: g++ -O3 -march=native -fopenmp -shared -fPIC -Wall -Wextra -std=c++17 src/kant_n60_pricer_v4.cpp -o src/libkant60_v4.so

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

static inline Vec3 antipodal_or_ortho(int N, const int* b, const Vec3* e, int skip, int nb, std::mt19937_64& rng, std::normal_distribution<double>& nd) {
    Vec3 sum(0, 0, 0);
    int cnt = 0;
    for (int p = 0; p < N; ++p) {
        if (p == skip || b[p] != nb) continue;
        sum += e[p]; cnt++;
    }
    if (cnt > 0 && sum.norm2() > 1e-6) {
        Vec3 opp = sum * (-1.0); opp.normalize();
        opp += Vec3(nd(rng)*0.08, nd(rng)*0.08, nd(rng)*0.08); opp.normalize();
        return opp;
    }
    Vec3 v(nd(rng), nd(rng), nd(rng)); v.normalize();
    return v;
}

extern "C" {
int price_columns_mm(int N, int B, const double* rm, const double* phi,
                     int n_seeds, const int* seed_bins, const double* seed_dirs,
                     int n_trials, int cd_passes, int ang_steps, int max_mult, uint64_t seed,
                     int* out_bins, double* out_dirs, double* out_E, double* out_rc) {
    if (max_mult < 1) max_mult = 1;
    if (max_mult > N) max_mult = N;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int t = 0; t < n_trials; ++t) {
        std::mt19937_64 rng(seed ^ (0x9e3779b97f4a7c15ULL * (t + 1)));
        std::normal_distribution<double> nd(0.0, 1.0);
        int b[64]; double r[64]; Vec3 e[64], X[64];
        std::vector<uint8_t> used(B, 0);
        int mode = t % 6;
        if (n_seeds > 0 && mode <= 3) {
            int s = (int)(rng() % n_seeds);
            for (int i = 0; i < N; ++i) {
                int bi = std::clamp(seed_bins[s*N + i], 0, B - 1);
                while (used[bi] >= max_mult) bi = (bi + 1) % B;
                b[i] = bi; used[bi]++;
                e[i] = {seed_dirs[(s*N+i)*3], seed_dirs[(s*N+i)*3+1], seed_dirs[(s*N+i)*3+2]};
                e[i].normalize();
            }
            // Perturb electrons: mode 0=0..2 local, mode 1=local shell moves, mode 2=global, mode 3=merge into neighbor shell!
            int np = (mode == 0) ? 0 : (1 + (int)(rng() % std::min(12, N)));
            if (mode == 3 && max_mult >= 2) {
                // Coalesce pairs/clusters into the same radial shell!
                int nc = 1 + (int)(rng() % 8);
                for (int c = 0; c < nc; ++c) {
                    int i = (int)(rng() % N), j = (int)(rng() % N);
                    if (i == j || used[b[j]] >= max_mult) continue;
                    used[b[i]]--; b[i] = b[j]; used[b[i]]++;
                    e[i] = antipodal_or_ortho(N, b, e, i, b[i], rng, nd);
                }
            } else {
                for (int p = 0; p < np; ++p) {
                    int i = (int)(rng() % N);
                    int old = b[i]; used[old]--;
                    int span = (mode == 1) ? std::max(4, B / 60) : std::max(8, B / 8);
                    int nb = std::clamp(old + (int)(rng() % (2*span + 1)) - span, 0, B - 1);
                    while (used[nb] >= max_mult) nb = (nb + 1) % B;
                    b[i] = nb; used[nb]++;
                    if (used[nb] > 1) e[i] = antipodal_or_ortho(N, b, e, i, nb, rng, nd);
                }
            }
        } else if (mode == 4) {
            // Stratified shell-cluster random init (favors m=1..min(max_mult,6) Thomson shells!)
            int i = 0;
            while (i < N) {
                int lo = (i * B) / N, hi = std::max(lo + 1, ((i + 1) * B) / N);
                int bi = lo + (int)(rng() % (hi - lo));
                static const int sh_opts[6] = {1, 2, 2, 3, 4, 6};
                int sh = std::min({sh_opts[rng() % 6], N - i, max_mult - (int)used[bi]});
                if (sh <= 0) { bi = (bi + 1) % B; continue; }
                for (int q = 0; q < sh; ++q) {
                    b[i] = bi; used[bi]++;
                    e[i] = {nd(rng), nd(rng), nd(rng)}; e[i].normalize();
                    i++;
                }
            }
        } else {
            // Stratified random distinct/near-distinct init
            for (int i = 0; i < N; ++i) {
                int lo = (i * B) / N, hi = std::max(lo + 1, ((i + 1) * B) / N);
                int bi = lo + (int)(rng() % (hi - lo));
                while (used[bi] >= max_mult) bi = (bi + 1) % B;
                b[i] = bi; used[bi]++;
                e[i] = {nd(rng), nd(rng), nd(rng)}; e[i].normalize();
            }
        }
        for (int i = 0; i < N; ++i) { r[i] = rm[b[i]]; X[i] = e[i] * r[i]; }
        relax_ang(N, r, e, 30);
        for (int i = 0; i < N; ++i) X[i] = e[i] * r[i];

        // Coordinate descent minimizing V_ee(b, e) - sum_i phi[b_i], ALLOWING same-shell m <= max_mult!
        for (int pass = 0; pass < cd_passes; ++pass) {
            bool moved = false;
            int offset = (int)(rng() % N);
            for (int ii = 0; ii < N; ++ii) {
                int i = (ii + offset) % N;
                int cur_b = b[i];
                double best_val = single_E(N, X, i, X[i]) - phi[cur_b];
                int best_b = cur_b; Vec3 best_e = e[i];
                int loc_span = std::max(6, B / 80);
                // 28 local +/- bins (including occupied neighbors!) + 20 random global + 8 other electrons' bins!
                for (int c = 0; c < 56; ++c) {
                    int nb;
                    if (c < 28) nb = std::clamp(cur_b + (int)(rng() % (2*loc_span + 1)) - loc_span, 0, B - 1);
                    else if (c < 48) nb = (int)(rng() % B);
                    else nb = b[(int)(rng() % N)]; // explicitly test coalescing into an occupied shell!
                    if (nb == cur_b || used[nb] >= max_mult) continue;
                    double rn = rm[nb];
                    Vec3 en = (used[nb] > 0) ? antipodal_or_ortho(N, b, e, i, nb, rng, nd) : e[i];
                    double val = single_E(N, X, i, en * rn) - phi[nb];
                    if (val < best_val + ((used[nb] > 0) ? 0.5 : 0.10)) {
                        val = reaim_one(N, X, i, rn, en, 4) - phi[nb];
                    }
                    if (val < best_val - 1e-10) {
                        best_val = val; best_b = nb; best_e = en;
                    }
                }
                if (best_b != cur_b) {
                    used[cur_b]--; used[best_b]++;
                    b[i] = best_b; r[i] = rm[best_b]; e[i] = best_e; X[i] = e[i] * r[i];
                    moved = true;
                }
            }
            if (!moved) break;
            if (pass % 2 == 1) {
                relax_ang(N, r, e, 30);
                for (int i = 0; i < N; ++i) X[i] = e[i] * r[i];
            }
        }
        double E = relax_ang(N, r, e, ang_steps);
        double psum = 0.0; for (int i = 0; i < N; ++i) psum += phi[b[i]];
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
}
