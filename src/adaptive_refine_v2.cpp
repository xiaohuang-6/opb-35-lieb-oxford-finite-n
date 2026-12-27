// Multi-cycle joint (R, dirs) optimizer for arbitrary non-uniform T[0..K]
// and arbitrary valid piece couplings (U, start, speed, dirs) including |v| > 1!
// Upgrades over adaptive_refine.cpp:
//   - --cycles C (default 3): alternates full L-BFGS on R[1..K-1] <-> GL4/GL6
//     angle polish (previous version did NOT re-optimize R after polishing dirs!)
//   - Higher precision L-BFGS stopping (gnorm < 1e-8, df < 1e-14, default m_hist=80)
//   - Prints D/I and E/I directly for basin diagnostics!
//
// Build: g++ -O3 -march=native -fopenmp -std=c++17 src/adaptive_refine_v2.cpp -o src/adaptive_refine_v2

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
        if (n > 0) { double inv = 1.0 / n; x *= inv; y *= inv; z *= inv; }
    }
};

static const double GL4_X[4] = {0.06943184420297371, 0.33000947820757187,
                                0.66999052179242813, 0.93056815579702629};
static const double GL4_W[4] = {0.17392742256872693, 0.32607257743127307,
                                0.32607257743127307, 0.17392742256872693};

struct Model {
    int N = 0, K = 0, M = 0;
    double Q = 1.0;
    std::vector<double> T;
    std::vector<int64_t> Tint;
    std::vector<double> R;
    std::vector<int64_t> U;
    std::vector<int64_t> S;
    std::vector<int> V;
    std::vector<Vec3> dirs;

    std::vector<int> p_qoff;
    std::vector<double> q_w;
    std::vector<int> q_seg;
    std::vector<double> q_fr;
};

void build_quadrature(Model& m) {
    int N = m.N, K = m.K, M = m.M;
    m.p_qoff.assign(M + 1, 0);
    std::vector<std::vector<double>> pw(M);
    std::vector<std::vector<int>> ps(M);
    std::vector<std::vector<double>> pf(M);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int k = 0; k < M; ++k) {
        int64_t dU = m.U[k + 1] - m.U[k];
        std::vector<double> bps;
        bps.reserve(32);
        bps.push_back(0.0); bps.push_back(1.0);
        for (int i = 0; i < N; ++i) {
            int64_t a = m.S[k*N + i], v = m.V[k*N + i], e = a + v * dU;
            int64_t lo = std::min(a, e), hi = std::max(a, e);
            auto it0 = std::upper_bound(m.Tint.begin(), m.Tint.end(), lo);
            auto it1 = std::lower_bound(m.Tint.begin(), m.Tint.end(), hi);
            for (auto it = it0; it < it1; ++it) {
                double s = (double)(*it - a) / ((double)v * (double)dU);
                if (s > 0.0 && s < 1.0) bps.push_back(s);
            }
        }
        std::sort(bps.begin(), bps.end());
        std::vector<double> ubps; ubps.reserve(bps.size());
        for (double s : bps) if (ubps.empty() || s - ubps.back() > 1e-14) ubps.push_back(s);
        if (ubps.back() < 1.0) ubps.push_back(1.0);
        int nsub = (int)ubps.size() - 1;
        pw[k].reserve(nsub * 4);
        ps[k].reserve((size_t)nsub * 4 * N);
        pf[k].reserve((size_t)nsub * 4 * N);
        double du_piece = (double)dU / m.Q;
        for (int sb = 0; sb < nsub; ++sb) {
            double b0 = ubps[sb], b1 = ubps[sb + 1], dh = b1 - b0;
            if (dh <= 0.0) continue;
            for (int q = 0; q < 4; ++q) {
                double s = b0 + dh * GL4_X[q];
                pw[k].push_back(du_piece * dh * GL4_W[q]);
                for (int i = 0; i < N; ++i) {
                    double tv = (double)m.S[k*N + i] + (double)m.V[k*N + i] * (double)dU * s;
                    int seg = (int)(std::upper_bound(m.Tint.begin(), m.Tint.end(), tv) - m.Tint.begin()) - 1;
                    if (seg < 0) seg = 0;
                    if (seg > K - 1) seg = K - 1;
                    double t0 = (double)m.Tint[seg];
                    double dt = (double)(m.Tint[seg + 1] - m.Tint[seg]);
                    ps[k].push_back(seg);
                    pf[k].push_back((dt > 0.0) ? (tv - t0) / dt : 0.0);
                }
            }
        }
    }
    size_t tot = 0;
    for (int k = 0; k < M; ++k) { m.p_qoff[k] = (int)tot; tot += pw[k].size(); }
    m.p_qoff[M] = (int)tot;
    m.q_w.resize(tot); m.q_seg.resize(tot * N); m.q_fr.resize(tot * N);
    for (int k = 0; k < M; ++k) {
        int off = m.p_qoff[k]; size_t cnt = pw[k].size();
        for (size_t q = 0; q < cnt; ++q) m.q_w[off + q] = pw[k][q];
        for (size_t j = 0; j < cnt * N; ++j) {
            m.q_seg[(size_t)off * N + j] = ps[k][j];
            m.q_fr[(size_t)off * N + j] = pf[k][j];
        }
    }
    std::cout << "Built GL4 quadrature: " << M << " pieces, " << tot << " total samples (avg "
              << std::fixed << std::setprecision(1) << (double)tot / M << "/piece)\n" << std::flush;
}

void eval_DI(const Model& m, const std::vector<double>& R, double& D, double& I,
             std::vector<double>& gD, std::vector<double>& gI) {
    int K = m.K;
    D = 0.0; I = 0.0;
    gD.assign(K + 1, 0.0); gI.assign(K + 1, 0.0);
    std::vector<double> rc(K + 1);
    for (int k = 0; k <= K; ++k) rc[k] = std::cbrt(R[k]);

    for (int k = 0; k < K; ++k) {
        double dt = m.T[k + 1] - m.T[k];
        if (dt <= 0.0) continue;
        double a = R[k], b = R[k + 1], d = b - a, sig = dt / d, ta = m.T[k];
        double drc = rc[k + 1] - rc[k];
        double dm43 = std::pow(d, -4.0 / 3.0), dt43 = std::pow(dt, 4.0 / 3.0);
        I += 3.0 * C_I * dt43 * dm43 * drc;
        double cI = 3.0 * C_I * dt43, dm73 = dm43 / d;
        gI[k + 1] += cI * (-4.0/3.0 * dm73 * drc + dm43 / (3.0 * rc[k+1] * rc[k+1]));
        if (a > 0.0) gI[k] += cI * (4.0/3.0 * dm73 * drc - dm43 / (3.0 * rc[k] * rc[k]));
        if (a == 0.0) {
            D += sig * dt;
            gD[k + 1] += -(dt * dt) / (b * b);
        } else {
            double rat = d / a;
            if (std::abs(rat) < 1e-3) {
                double x = rat, x2 = x*x, x3 = x2*x, x4 = x3*x, x5 = x4*x, x6 = x5*x, x7 = x6*x;
                double s0 = 1.0 - x/2 + x2/3 - x3/4 + x4/5 - x5/6 + x6/7 - x7/8;
                double s1 = 0.5 - x/3 + x2/4 - x3/5 + x4/6 - x5/7 + x6/8 - x7/9;
                D += (dt / a) * (ta * s0 + dt * s1);
                double a2 = a*a, J0 = 1.0 / (a * b);
                double J1 = (0.5 - (2.0/3)*x + (3.0/4)*x2 - (4.0/5)*x3 + (5.0/6)*x4 - (6.0/7)*x5 + (7.0/8)*x6) / a2;
                double J2 = (1.0/3 - (2.0/4)*x + (3.0/5)*x2 - (4.0/6)*x3 + (5.0/7)*x4 - (6.0/8)*x5 + (7.0/9)*x6) / a2;
                gD[k + 1] += -dt * (ta * J1 + dt * J2);
                gD[k]     += -dt * (ta * (J0 - J1) + dt * (J1 - J2));
            } else {
                double L = std::log1p(rat);
                D += sig * ((ta - sig * a) * L + dt);
                double J0 = 1.0 / (a * b), J1 = (L/d - 1.0/b) / d, J2 = (1.0 - 2.0*a*L/d + a/b) / (d*d);
                gD[k + 1] += -dt * (ta * J1 + dt * J2);
                gD[k]     += -dt * (ta * (J0 - J1) + dt * (J1 - J2));
            }
        }
    }
}

double eval_obj_grad(const Model& m, const std::vector<double>& z, double r_core,
                     std::vector<double>& gz_out, std::vector<double>& R_out,
                     double& D, double& E, double& I) {
    int K = m.K, M = m.M, N = m.N;
    double zmax = *std::max_element(z.begin(), z.end());
    std::vector<double> p(K); double S = 0.0;
    for (int k = 0; k < K; ++k) {
        double v = z[k] - zmax;
        p[k] = (v < -650.0) ? 0.0 : std::exp(v);
        S += p[k];
    }
    double invS = 1.0 / S, scale = 1.0 - r_core;
    R_out.resize(K + 1); R_out[0] = r_core; double acc = r_core;
    for (int k = 0; k < K; ++k) {
        p[k] *= invS;
        if (p[k] <= 1e-200) return 1e9;
        acc += scale * p[k];
        R_out[k + 1] = acc;
        if (R_out[k + 1] <= R_out[k]) return 1e9;
    }
    R_out[K] = 1.0;

    std::vector<double> gD, gI;
    eval_DI(m, R_out, D, I, gD, gI);

    int nth = omp_get_max_threads();
    std::vector<std::vector<double>> gE_loc(nth, std::vector<double>(K + 1, 0.0));
    double Es = 0.0;
    #pragma omp parallel reduction(+:Es)
    {
        int tid = omp_get_thread_num(); auto& gEl = gE_loc[tid];
        double r[64], gr[64]; Vec3 X[64];
        #pragma omp for schedule(dynamic, 16)
        for (int k = 0; k < M; ++k) {
            const Vec3* e = &m.dirs[k * N];
            int q0 = m.p_qoff[k], q1 = m.p_qoff[k + 1];
            for (int q = q0; q < q1; ++q) {
                double w = m.q_w[q];
                const int* segs = &m.q_seg[(size_t)q * N];
                const double* frs = &m.q_fr[(size_t)q * N];
                for (int i = 0; i < N; ++i) {
                    int sg = segs[i];
                    r[i] = R_out[sg] + frs[i] * (R_out[sg + 1] - R_out[sg]);
                    X[i] = e[i] * r[i]; gr[i] = 0.0;
                }
                double eq = 0.0;
                for (int i = 0; i < N; ++i) for (int j = i + 1; j < N; ++j) {
                    Vec3 d = X[i] - X[j]; double d2 = d.norm2();
                    double inv = 1.0 / std::sqrt(d2), inv3 = inv / d2;
                    eq += inv; Vec3 f = d * inv3;
                    gr[i] -= f.dot(e[i]); gr[j] += f.dot(e[j]);
                }
                Es += w * eq;
                for (int i = 0; i < N; ++i) {
                    int sg = segs[i]; double fr = frs[i], gw = w * gr[i];
                    gEl[sg] += (1.0 - fr) * gw; gEl[sg + 1] += fr * gw;
                }
            }
        }
    }
    E = Es; double lam = (D - E) / I;
    std::vector<double> gR(K + 1, 0.0);
    for (int k = 0; k <= K; ++k) {
        double gEk = 0.0; for (int t = 0; t < nth; ++t) gEk += gE_loc[t][k];
        gR[k] = ((gD[k] - gEk) - lam * gI[k]) / I;
    }
    std::vector<double> gp(K, 0.0); double rsum = 0.0;
    for (int j = K - 1; j >= 0; --j) { rsum += gR[j + 1]; gp[j] = scale * rsum; }
    double p_dot_gp = 0.0; for (int j = 0; j < K; ++j) p_dot_gp += p[j] * gp[j];
    gz_out.resize(K);
    for (int j = 0; j < K; ++j) gz_out[j] = -1e4 * p[j] * (gp[j] - p_dot_gp);
    return -1e4 * lam;
}

double piece_E_grad_dir(const Model& m, int k, const Vec3* e, Vec3* g) {
    int N = m.N;
    for (int i = 0; i < N; ++i) g[i] = {0, 0, 0};
    double E = 0.0, r[64]; Vec3 X[64];
    int q0 = m.p_qoff[k], q1 = m.p_qoff[k + 1];
    for (int q = q0; q < q1; ++q) {
        double w = m.q_w[q];
        const int* segs = &m.q_seg[(size_t)q * N];
        const double* frs = &m.q_fr[(size_t)q * N];
        for (int i = 0; i < N; ++i) {
            int sg = segs[i];
            r[i] = m.R[sg] + frs[i] * (m.R[sg + 1] - m.R[sg]);
            X[i] = e[i] * r[i];
        }
        for (int i = 0; i < N; ++i) for (int j = i + 1; j < N; ++j) {
            Vec3 d = X[i] - X[j]; double d2 = d.norm2();
            if (d2 < 1e-28) return 1e18;
            double inv = 1.0 / std::sqrt(d2), inv3 = w * inv / d2;
            E += w * inv; Vec3 f = d * inv3;
            g[i] -= f * r[i]; g[j] += f * r[j];
        }
    }
    for (int i = 0; i < N; ++i) g[i] -= e[i] * g[i].dot(e[i]);
    return E;
}

void polish_all_dirs(Model& m, int steps, int restarts, uint64_t seed) {
    int M = m.M, N = m.N; bool planar = (N == 3);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int k = 0; k < M; ++k) {
        std::mt19937_64 rng(seed ^ (0x9e3779b97f4a7c15ULL * (k + 1)));
        std::normal_distribution<double> nd(0.0, 1.0);
        Vec3 best_e[64], e[64], pe[64], g[64], pg[64], en[64], gn[64];
        for (int i = 0; i < N; ++i) best_e[i] = m.dirs[k*N + i];
        auto relax = [&](Vec3* cur) -> double {
            double E = piece_E_grad_dir(m, k, cur, g);
            if (E >= 1e17) return E;
            double step = 0.25; bool has_p = false;
            for (int it = 0; it < steps; ++it) {
                double g2 = 0.0, gm = 0.0;
                for (int i = 0; i < N; ++i) { double ni = g[i].norm2(); g2 += ni; if (ni > gm) gm = ni; }
                if (std::sqrt(g2) < 1e-12) break;
                if (has_p) {
                    double sy = 0.0, ss = 0.0;
                    for (int i = 0; i < N; ++i) { Vec3 s = cur[i]-pe[i], y = g[i]-pg[i]; sy += s.dot(y); ss += s.norm2(); }
                    if (sy > 1e-22 && ss > 1e-26) step = std::clamp(ss / sy, 1e-6, 10.0);
                }
                double alpha = std::min(step, 0.45 / std::max(std::sqrt(gm), 1e-12));
                bool ok = false; double En = E;
                for (int bt = 0; bt < 14; ++bt) {
                    for (int i = 0; i < N; ++i) { en[i] = cur[i] - g[i]*alpha; en[i].normalize(); }
                    En = piece_E_grad_dir(m, k, en, gn);
                    if (En < E) { ok = true; break; }
                    alpha *= 0.35;
                }
                if (!ok) break;
                for (int i = 0; i < N; ++i) { pe[i]=cur[i]; pg[i]=g[i]; cur[i]=en[i]; g[i]=gn[i]; }
                E = En; has_p = true;
            }
            return E;
        };
        double best_E = relax(best_e);
        for (int r = 0; r < restarts; ++r) {
            for (int i = 0; i < N; ++i) { e[i] = {nd(rng), nd(rng), planar ? 0.0 : nd(rng)}; e[i].normalize(); }
            double Ec = relax(e);
            if (Ec < best_E) { best_E = Ec; for (int i = 0; i < N; ++i) best_e[i] = e[i]; }
        }
        for (int i = 0; i < N; ++i) m.dirs[k*N + i] = best_e[i];
    }
}

void run_lbfgs(const Model& m, std::vector<double>& z, double r_core, int max_iter, int m_hist,
               std::vector<double>& R_cur, double& f, double& D, double& E, double& I, int cyc) {
    int K = m.K;
    std::vector<double> g(K), z_new(K), g_new(K), R_new;
    f = eval_obj_grad(m, z, r_core, g, R_cur, D, E, I);
    std::vector<std::vector<double>> Sh, Yh; std::vector<double> rhoh;
    int it = 0;
    for (; it < max_iter; ++it) {
        double gnorm = 0.0; for (int k = 0; k < K; ++k) gnorm += g[k]*g[k];
        gnorm = std::sqrt(gnorm); if (gnorm < 1e-10) break;
        std::vector<double> q = g; int hm = (int)Sh.size(); std::vector<double> alpha(hm, 0.0);
        for (int j = hm - 1; j >= 0; --j) {
            double dp = 0.0; for (int k = 0; k < K; ++k) dp += Sh[j][k] * q[k];
            alpha[j] = rhoh[j] * dp; for (int k = 0; k < K; ++k) q[k] -= alpha[j] * Yh[j][k];
        }
        double gamma = (it == 0) ? (0.1 / std::max(gnorm, 1e-6)) : 1.0;
        if (hm > 0) {
            double sy = 0.0, yy = 0.0;
            for (int k = 0; k < K; ++k) { sy += Sh.back()[k]*Yh.back()[k]; yy += Yh.back()[k]*Yh.back()[k]; }
            if (yy > 1e-24 && sy > 1e-24) gamma = sy / yy;
        }
        std::vector<double> dir(K); for (int k = 0; k < K; ++k) dir[k] = gamma * q[k];
        for (int j = 0; j < hm; ++j) {
            double dp = 0.0; for (int k = 0; k < K; ++k) dp += Yh[j][k] * dir[k];
            double beta = rhoh[j] * dp; for (int k = 0; k < K; ++k) dir[k] += Sh[j][k] * (alpha[j] - beta);
        }
        double dg = 0.0, dmax = 0.0;
        for (int k = 0; k < K; ++k) { dir[k] = -dir[k]; dg += dir[k] * g[k]; dmax = std::max(dmax, std::abs(dir[k])); }
        if (dg >= 0.0) { Sh.clear(); Yh.clear(); rhoh.clear(); for (int k = 0; k < K; ++k) dir[k] = -g[k]; dg = -gnorm*gnorm; }
        double step = (dmax > 2.5) ? (2.5 / dmax) : 1.0; bool ok = false; double fn = f;
        for (int ls = 0; ls < 18; ++ls) {
            for (int k = 0; k < K; ++k) z_new[k] = z[k] + step * dir[k];
            fn = eval_obj_grad(m, z_new, r_core, g_new, R_new, D, E, I);
            if (std::isfinite(fn) && fn <= f + 1e-4 * step * dg) { ok = true; break; }
            step *= 0.4;
        }
        if (!ok) break;
        std::vector<double> sk(K), yk(K); double sy = 0.0;
        for (int k = 0; k < K; ++k) { sk[k] = z_new[k] - z[k]; yk[k] = g_new[k] - g[k]; sy += sk[k]*yk[k]; }
        if (sy > 1e-22) {
            if ((int)Sh.size() == m_hist) { Sh.erase(Sh.begin()); Yh.erase(Yh.begin()); rhoh.erase(rhoh.begin()); }
            Sh.push_back(std::move(sk)); Yh.push_back(std::move(yk)); rhoh.push_back(1.0 / sy);
        }
        z.swap(z_new); g.swap(g_new); R_cur.swap(R_new);
        double df = f - fn; f = fn;
        if ((it + 1) % 200 == 0) {
            std::cout << std::fixed << std::setprecision(12)
                      << "  [c" << cyc << " it " << std::setw(4) << (it + 1) << "] lam=" << -f / 1e4
                      << " gnorm=" << std::scientific << std::setprecision(2) << gnorm
                      << " R1=" << R_cur[1] << " 1-R[-2]=" << 1.0 - R_cur[K-1] << "\n" << std::flush;
        }
        if (df < 1e-14 && it > 40) break;
    }
    f = eval_obj_grad(m, z, r_core, g, R_cur, D, E, I);
}

int main(int argc, char** argv) {
    std::string in_path, out_path;
    int max_iter = 1800, m_hist = 80, polish_steps = 80, polish_restarts = 2, cycles = 3;
    double r_core_override = -1.0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto nxt = [&]() { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--in") in_path = nxt();
        else if (a == "--out") out_path = nxt();
        else if (a == "--max_iter") max_iter = std::stoi(nxt());
        else if (a == "--m_hist") m_hist = std::stoi(nxt());
        else if (a == "--polish_steps") polish_steps = std::stoi(nxt());
        else if (a == "--polish_restarts") polish_restarts = std::stoi(nxt());
        else if (a == "--cycles") cycles = std::stoi(nxt());
        else if (a == "--r_core") r_core_override = std::stod(nxt());
    }
    std::ifstream in(in_path);
    if (!in) { std::cerr << "Cannot open " << in_path << "\n"; return 1; }
    Model m; int64_t Qint;
    in >> m.N >> m.K >> m.M >> Qint; m.Q = (double)Qint;
    m.Tint.resize(m.K + 1); m.T.resize(m.K + 1);
    for (int k = 0; k <= m.K; ++k) { in >> m.Tint[k]; m.T[k] = (double)m.Tint[k] / m.Q; }
    m.R.resize(m.K + 1); for (int k = 0; k <= m.K; ++k) in >> m.R[k];
    double rmax = m.R[m.K]; for (int k = 0; k <= m.K; ++k) m.R[k] /= rmax;
    double r_core = (r_core_override >= 0.0) ? r_core_override : m.R[0];
    if (r_core_override >= 0.0 && r_core_override != m.R[0]) {
        double old_span = 1.0 - m.R[0], r0_old = m.R[0];
        for (int k = 0; k <= m.K; ++k) m.R[k] = r_core + (1.0 - r_core) * (m.R[k] - r0_old) / old_span;
    }
    m.U.resize(m.M + 1); for (int k = 0; k <= m.M; ++k) in >> m.U[k];
    m.S.resize((size_t)m.M * m.N); m.V.resize((size_t)m.M * m.N); m.dirs.resize((size_t)m.M * m.N);
    for (int k = 0; k < m.M; ++k) {
        for (int i = 0; i < m.N; ++i) in >> m.S[k*m.N + i];
        for (int i = 0; i < m.N; ++i) in >> m.V[k*m.N + i];
        for (int i = 0; i < m.N; ++i) { in >> m.dirs[k*m.N + i].x >> m.dirs[k*m.N + i].y >> m.dirs[k*m.N + i].z; m.dirs[k*m.N + i].normalize(); }
    }
    build_quadrature(m);

    int K = m.K; std::vector<double> z(K), g0, R_cur; double zm = 0.0;
    for (int k = 0; k < K; ++k) { z[k] = std::log(std::max(m.R[k+1] - m.R[k], 1e-18)); zm += z[k]; }
    zm /= K; for (int k = 0; k < K; ++k) z[k] -= zm;
    double D, E, I; double f0 = eval_obj_grad(m, z, r_core, g0, R_cur, D, E, I), f = f0;
    std::cout << std::fixed << std::setprecision(12)
              << "[init] N=" << m.N << " K=" << K << " M=" << m.M << " cycles=" << cycles
              << " lam=" << -f0 / 1e4 << " R1=" << std::scientific << std::setprecision(2) << R_cur[1]
              << " 1-R[-2]=" << 1.0 - R_cur[K-1] << "\n" << std::flush;

    for (int c = 0; c < cycles; ++c) {
        int mi = (c == 0) ? max_iter : std::max(300, max_iter / 2);
        run_lbfgs(m, z, r_core, mi, m_hist, R_cur, f, D, E, I, c);
        m.R = R_cur;
        std::cout << std::fixed << std::setprecision(12)
                  << "  [c" << c << " after R] lam=" << -f / 1e4
                  << " D/I=" << D/I << " E/I=" << E/I << "\n" << std::flush;
        if (polish_steps > 0) {
            polish_all_dirs(m, polish_steps, (c == 0) ? polish_restarts : std::max(1, polish_restarts / 2), 1234567ULL + 99991ULL * c);
            f = eval_obj_grad(m, z, r_core, g0, R_cur, D, E, I);
            m.R = R_cur;
            std::cout << std::fixed << std::setprecision(12)
                      << "  [c" << c << " after dirs] lam=" << -f / 1e4 << "\n" << std::flush;
        }
    }
    std::cout << std::fixed << std::setprecision(12)
              << "[done] lam=" << -f / 1e4 << " (gain=" << std::scientific << std::setprecision(3) << (f0 - f) / 1e4 << ")"
              << std::fixed << std::setprecision(12) << " D=" << D << " E=" << E << " I=" << I
              << " D/I=" << D/I << " E/I=" << E/I
              << " R1=" << std::scientific << std::setprecision(2) << m.R[1]
              << " 1-R[-2]=" << 1.0 - m.R[K-1] << "\n" << std::flush;

    std::ofstream out(out_path);
    out << std::setprecision(16);
    for (int k = 0; k <= K; ++k) out << m.R[k] << (k == K ? "\n" : " ");
    for (int k = 0; k < m.M; ++k) {
        for (int i = 0; i < m.N; ++i)
            out << m.dirs[k*m.N + i].x << " " << m.dirs[k*m.N + i].y << " " << m.dirs[k*m.N + i].z
                << (i + 1 == m.N ? "\n" : " ");
    }
    return 0;
}
