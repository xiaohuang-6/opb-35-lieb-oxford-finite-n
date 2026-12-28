// Clean from-scratch N=2 K=20,000 solver: starts from a uniform mesh T_k = 2k/K
// and linear quantile profile R_k = k/K (zero external mesh estimates, zero prior-issue
// target shifts). Alternates double L-BFGS on R(T) with damped De Boor |e_k|^{1/3}
// knot equidistribution, then finishes with 34-digit __float128 L-BFGS.
// Build: g++ -O3 -fopenmp -std=c++17 n2_clean_q128.cpp -lquadmath -lm -o n2_clean_q128

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <quadmath.h>
#include <string>
#include <vector>

using f128 = __float128;
static const f128 PI_Q = strtoflt128("3.141592653589793238462643383279502884197169", nullptr);
static const f128 C_I_Q = powq(f128(4) * PI_Q, f128(-1) / f128(3));
static const double PI_D = 3.1415926535897932384626433832795;
static const double C_I_D = std::pow(4.0 * PI_D, -1.0 / 3.0);

inline std::string fmtq(f128 x, int prec = 18) {
    char buf[128];
    quadmath_snprintf(buf, sizeof(buf), "%.*Qg", prec, x);
    return std::string(buf);
}

inline void seg_DI_d(double ta, double dt, double a, double b, double& D, double& I) {
    double d = b - a;
    I = 3.0 * C_I_D * std::pow(dt / d, 4.0 / 3.0) * (std::cbrt(b) - std::cbrt(a));
    if (a == 0.0) D = dt * dt / b;
    else {
        double rat = d / a;
        if (std::abs(rat) < 1e-4) {
            double x = rat, x2 = x * x, x3 = x2 * x, x4 = x3 * x;
            D = (dt / a) * (ta * (1 - x / 2 + x2 / 3 - x3 / 4 + x4 / 5)
                            + dt * (0.5 - x / 3 + x2 / 4 - x3 / 5 + x4 / 6));
        } else {
            double sig = dt / d;
            D = sig * ((ta - sig * a) * std::log1p(rat) + dt);
        }
    }
}

double eval_asym_d(const std::vector<double>& z, const std::vector<double>& T,
                   double lam_shift, std::vector<double>& R, std::vector<double>& gz,
                   double& lam_out) {
    int K = (int)T.size() - 1;
    double zmax = *std::max_element(z.begin(), z.end());
    std::vector<double> p(K);
    double S = 0.0;
    for (int k = 0; k < K; ++k) {
        double v = z[k] - zmax;
        p[k] = (v < -650.0) ? 0.0 : std::exp(v);
        S += p[k];
    }
    R.resize(K + 1);
    R[0] = 0.0;
    double acc = 0.0, invS = 1.0 / S;
    for (int k = 0; k < K; ++k) {
        p[k] *= invS;
        acc += p[k];
        R[k + 1] = acc;
        if (R[k + 1] <= R[k]) return 1e9;
    }
    R[K] = 1.0;
    std::vector<double> rc(K + 1);
    for (int k = 0; k <= K; ++k) rc[k] = std::cbrt(R[k]);
    double D = 0.0, I = 0.0, E = 0.0;
    std::vector<double> gR(K + 1, 0.0);
    for (int k = 0; k < K; ++k) {
        double dk, ik;
        seg_DI_d(T[k], T[k + 1] - T[k], R[k], R[k + 1], dk, ik);
        D += dk;
        I += ik;
    }
    struct Seg { int k0, k1; double f0a, f0b, f1a, f1b, u0, u1, du; };
    std::vector<Seg> segs;
    segs.reserve(K + 4);
    int i0 = 0, i1 = K - 1;
    double u = 0.0;
    while (u < 1.0 - 1e-15 && i0 < K && i1 >= 0) {
        while (i0 < K && T[i0 + 1] <= u + 1e-15) i0++;
        while (i1 >= 0 && 2.0 - T[i1] <= u + 1e-15) i1--;
        if (i0 >= K || i1 < 0) break;
        double un = std::min({1.0, T[i0 + 1], 2.0 - T[i1]}), du = un - u;
        if (du > 0.0) {
            double dt0 = T[i0 + 1] - T[i0], dt1 = T[i1 + 1] - T[i1];
            double f0a = (u - T[i0]) / dt0, f0b = (un - T[i0]) / dt0;
            double f1a = (2.0 - u - T[i1]) / dt1, f1b = (2.0 - un - T[i1]) / dt1;
            double w0 = (R[i0] + f0a * (R[i0 + 1] - R[i0])) + (R[i1] + f1a * (R[i1 + 1] - R[i1]));
            double w1 = (R[i0] + f0b * (R[i0 + 1] - R[i0])) + (R[i1] + f1b * (R[i1 + 1] - R[i1]));
            double ds = w1 - w0, rat = ds / w0;
            if (std::abs(rat) < 1e-4) {
                double x = rat, x2 = x * x, x3 = x2 * x, x4 = x3 * x;
                E += du * (1 - x / 2 + x2 / 3 - x3 / 4 + x4 / 5) / w0;
            } else {
                E += du * std::log1p(rat) / ds;
            }
            segs.push_back({i0, i1, f0a, f0b, f1a, f1b, w0, w1, du});
        }
        u = un;
    }
    double lam = (D - E) / I;
    lam_out = lam;
    for (int k = 0; k < K; ++k) {
        double dt = T[k + 1] - T[k], a = R[k], b = R[k + 1], d = b - a, ta = T[k], drc = rc[k + 1] - rc[k];
        double dm43 = std::pow(d, -4.0 / 3.0), dt43 = std::pow(dt, 4.0 / 3.0), cI = 3.0 * C_I_D * dt43, dm73 = dm43 / d;
        double gI1 = cI * (-4.0 / 3.0 * dm73 * drc + dm43 / (3.0 * rc[k + 1] * rc[k + 1]));
        double gI0 = (k == 0) ? 0.0 : cI * (4.0 / 3.0 * dm73 * drc - dm43 / (3.0 * rc[k] * rc[k]));
        double gD1, gD0;
        if (k == 0) {
            gD1 = -(dt * dt) / (b * b);
            gD0 = 0.0;
        } else {
            double rat = d / a, J0 = 1.0 / (a * b), J1, J2;
            if (rat < 1e-4) {
                double x = rat, x2 = x * x, x3 = x2 * x, a2 = a * a;
                J1 = (0.5 - 2.0 / 3 * x + 0.75 * x2 - 0.8 * x3) / a2;
                J2 = (1.0 / 3 - 0.5 * x + 0.6 * x2 - 2.0 / 3 * x3) / a2;
            } else {
                double L = std::log1p(rat);
                J1 = (L / d - 1.0 / b) / d;
                J2 = (1.0 - 2.0 * a * L / d + a / b) / (d * d);
            }
            gD1 = -dt * (ta * J1 + dt * J2);
            gD0 = -dt * (ta * (J0 - J1) + dt * (J1 - J2));
        }
        gR[k] += (gD0 - lam * gI0) / I;
        gR[k + 1] += (gD1 - lam * gI1) / I;
    }
    for (auto& sg : segs) {
        double ds = sg.u1 - sg.u0, rat = ds / sg.u0, K0 = 1.0 / (sg.u0 * sg.u1), K1;
        if (std::abs(rat) < 1e-4) {
            double x = rat, x2 = x * x, x3 = x2 * x;
            K1 = (0.5 - 2.0 / 3 * x + 0.75 * x2 - 0.8 * x3) / (sg.u0 * sg.u0);
        } else {
            K1 = (std::log1p(rat) / ds - 1.0 / sg.u1) / ds;
        }
        double gEa = -sg.du * (K0 - K1) / I, gEb = -sg.du * K1 / I;
        gR[sg.k0] -= gEa * (1 - sg.f0a) + gEb * (1 - sg.f0b);
        gR[sg.k0 + 1] -= gEa * sg.f0a + gEb * sg.f0b;
        gR[sg.k1] -= gEa * (1 - sg.f1a) + gEb * (1 - sg.f1b);
        gR[sg.k1 + 1] -= gEa * sg.f1a + gEb * sg.f1b;
    }
    std::vector<double> gp(K);
    double rs = 0.0;
    for (int j = K - 1; j >= 0; --j) { rs += gR[j + 1]; gp[j] = rs; }
    double dot = 0.0;
    for (int j = 0; j < K; ++j) dot += p[j] * gp[j];
    gz.resize(K);
    for (int j = 0; j < K; ++j) gz[j] = -1e6 * p[j] * (gp[j] - dot);
    return -1e6 * (lam - lam_shift);
}

double lbfgs_d(const std::vector<double>& T, std::vector<double>& R, int max_iter, int m_hist) {
    int K = (int)T.size() - 1;
    std::vector<double> z(K), g(K), zn(K), gn(K), Rn;
    double zm = 0.0, lam = 0.0;
    for (int k = 0; k < K; ++k) {
        z[k] = std::log(std::max(R[k + 1] - R[k], 1e-20));
        zm += z[k];
    }
    zm /= K;
    for (int k = 0; k < K; ++k) z[k] -= zm;
    // Dynamic self-shift using current iterate (zero hardcoded targets)
    eval_asym_d(z, T, 0.0, R, g, lam);
    double lam_shift = lam;
    double f = eval_asym_d(z, T, lam_shift, R, g, lam);
    std::vector<std::vector<double>> Sh, Yh;
    std::vector<double> rhoh;
    for (int it = 0; it < max_iter; ++it) {
        double g2 = 0.0;
        for (int k = 0; k < K; ++k) g2 += g[k] * g[k];
        double gnrm = std::sqrt(g2);
        if (gnrm < 1e-11) break;
        std::vector<double> q = g;
        int hm = (int)Sh.size();
        std::vector<double> al(hm);
        for (int j = hm - 1; j >= 0; --j) {
            double dp = 0.0;
            for (int k = 0; k < K; ++k) dp += Sh[j][k] * q[k];
            al[j] = rhoh[j] * dp;
            for (int k = 0; k < K; ++k) q[k] -= al[j] * Yh[j][k];
        }
        double gam = (it == 0) ? (0.1 / std::max(gnrm, 1e-6)) : 1.0;
        if (hm > 0) {
            double sy = 0.0, yy = 0.0;
            for (int k = 0; k < K; ++k) {
                sy += Sh.back()[k] * Yh.back()[k];
                yy += Yh.back()[k] * Yh.back()[k];
            }
            if (yy > 1e-24 && sy > 1e-24) gam = sy / yy;
        }
        std::vector<double> d(K);
        for (int k = 0; k < K; ++k) d[k] = gam * q[k];
        for (int j = 0; j < hm; ++j) {
            double dp = 0.0;
            for (int k = 0; k < K; ++k) dp += Yh[j][k] * d[k];
            double bt = rhoh[j] * dp;
            for (int k = 0; k < K; ++k) d[k] += Sh[j][k] * (al[j] - bt);
        }
        double dg = 0.0, dm = 0.0;
        for (int k = 0; k < K; ++k) { d[k] = -d[k]; dg += d[k] * g[k]; dm = std::max(dm, std::abs(d[k])); }
        if (dg >= 0.0) { Sh.clear(); Yh.clear(); rhoh.clear(); for (int k = 0; k < K; ++k) d[k] = -g[k]; dg = -g2; }
        double st = (dm > 2.5) ? (2.5 / dm) : 1.0;
        bool ok = false;
        double fn = f, ln = lam;
        for (int ls = 0; ls < 16; ++ls) {
            for (int k = 0; k < K; ++k) zn[k] = z[k] + st * d[k];
            fn = eval_asym_d(zn, T, lam_shift, Rn, gn, ln);
            if (std::isfinite(fn) && fn <= f + 1e-4 * st * dg) { ok = true; break; }
            st *= 0.4;
        }
        if (!ok) break;
        std::vector<double> sk(K), yk(K);
        double sy = 0.0;
        for (int k = 0; k < K; ++k) { sk[k] = zn[k] - z[k]; yk[k] = gn[k] - g[k]; sy += sk[k] * yk[k]; }
        if (sy > 1e-22) {
            if ((int)Sh.size() == m_hist) { Sh.erase(Sh.begin()); Yh.erase(Yh.begin()); rhoh.erase(rhoh.begin()); }
            Sh.push_back(std::move(sk)); Yh.push_back(std::move(yk)); rhoh.push_back(1.0 / sy);
        }
        z.swap(zn); g.swap(gn); R.swap(Rn); lam = ln;
        if (f - fn < 1e-13 && it > 30) break;
        f = fn;
    }
    return lam;
}

f128 eval_asym_z_q(const std::vector<f128>& z, const std::vector<int64_t>& Tint, int64_t Q,
                   f128 lam_shift, std::vector<f128>& R, std::vector<f128>& gz, f128& lam_out) {
    int K = (int)Tint.size() - 1;
    f128 zmax = z[0];
    for (int k = 1; k < K; ++k) if (z[k] > zmax) zmax = z[k];
    std::vector<f128> p(K);
    f128 S = 0;
    for (int k = 0; k < K; ++k) {
        f128 v = z[k] - zmax;
        p[k] = (v < f128(-1000)) ? f128(0) : expq(v);
        S += p[k];
    }
    R.resize(K + 1);
    R[0] = 0;
    f128 acc = 0, invS = f128(1) / S;
    for (int k = 0; k < K; ++k) { p[k] *= invS; acc += p[k]; R[k + 1] = acc; }
    R[K] = 1;
    std::vector<f128> T(K + 1), rc(K + 1);
    for (int k = 0; k <= K; ++k) { T[k] = (f128)Tint[k] / (f128)Q; rc[k] = cbrtq(R[k]); }
    f128 D = 0, I = 0, E = 0;
    for (int k = 0; k < K; ++k) {
        f128 dt = T[k + 1] - T[k], a = R[k], b = R[k + 1], d = b - a, ta = T[k], drc = rc[k + 1] - rc[k];
        I += f128(3) * C_I_Q * powq(dt, f128(4) / 3) * powq(d, f128(-4) / 3) * drc;
        if (k == 0) D += (dt / d) * dt;
        else { f128 rat = d / a, L = log1pq(rat), sig = dt / d; D += sig * ((ta - sig * a) * L + dt); }
    }
    struct Seg { int k0, k1; f128 f0a, f0b, f1a, f1b, u0, u1, du; };
    std::vector<Seg> segs;
    segs.reserve(K + 4);
    int i0 = 0, i1 = K - 1;
    int64_t u = 0;
    while (u < Q && i0 < K && i1 >= 0) {
        while (i0 < K && Tint[i0 + 1] <= u) i0++;
        while (i1 >= 0 && 2 * Q - Tint[i1] <= u) i1--;
        if (i0 >= K || i1 < 0) break;
        int64_t un = std::min({Q, Tint[i0 + 1], 2 * Q - Tint[i1]}), dui = un - u;
        if (dui > 0) {
            f128 du = (f128)dui / (f128)Q;
            f128 dt0 = (f128)(Tint[i0 + 1] - Tint[i0]), dt1 = (f128)(Tint[i1 + 1] - Tint[i1]);
            f128 f0a = (f128)(u - Tint[i0]) / dt0, f0b = (f128)(un - Tint[i0]) / dt0;
            f128 f1a = (f128)(2 * Q - u - Tint[i1]) / dt1, f1b = (f128)(2 * Q - un - Tint[i1]) / dt1;
            f128 w0 = (R[i0] + f0a * (R[i0 + 1] - R[i0])) + (R[i1] + f1a * (R[i1 + 1] - R[i1]));
            f128 w1 = (R[i0] + f0b * (R[i0 + 1] - R[i0])) + (R[i1] + f1b * (R[i1 + 1] - R[i1]));
            f128 ds = w1 - w0, rat = ds / w0;
            if (fabsq(rat) < f128(1e-8)) {
                f128 x = rat;
                E += du * (1 - x / 2 + x * x / 3 - x * x * x / 4 + x * x * x * x / 5) / w0;
            } else {
                E += du * log1pq(rat) / ds;
            }
            segs.push_back({i0, i1, f0a, f0b, f1a, f1b, w0, w1, du});
        }
        u = un;
    }
    f128 lam = (D - E) / I;
    lam_out = lam;
    std::vector<f128> gR(K + 1, 0);
    for (int k = 0; k < K; ++k) {
        f128 dt = T[k + 1] - T[k], a = R[k], b = R[k + 1], d = b - a, ta = T[k], drc = rc[k + 1] - rc[k];
        f128 dm43 = powq(d, f128(-4) / 3), dt43 = powq(dt, f128(4) / 3), cI = f128(3) * C_I_Q * dt43, dm73 = dm43 / d;
        f128 gI1 = cI * (f128(-4) / 3 * dm73 * drc + dm43 / (3 * rc[k + 1] * rc[k + 1]));
        f128 gI0 = (k == 0) ? f128(0) : cI * (f128(4) / 3 * dm73 * drc - dm43 / (3 * rc[k] * rc[k]));
        f128 gD1, gD0;
        if (k == 0) { gD1 = -(dt * dt) / (b * b); gD0 = 0; }
        else {
            f128 rat = d / a, J0 = 1 / (a * b), J1, J2;
            if (fabsq(rat) < f128(1e-7)) {
                f128 x = rat, x2 = x * x, x3 = x2 * x, a2 = a * a;
                J1 = (f128(1) / 2 - f128(2) / 3 * x + f128(3) / 4 * x2 - f128(4) / 5 * x3) / a2;
                J2 = (f128(1) / 3 - f128(2) / 4 * x + f128(3) / 5 * x2 - f128(4) / 6 * x3) / a2;
            } else {
                f128 L = log1pq(rat);
                J1 = (L / d - 1 / b) / d;
                J2 = (1 - 2 * a * L / d + a / b) / (d * d);
            }
            gD1 = -dt * (ta * J1 + dt * J2);
            gD0 = -dt * (ta * (J0 - J1) + dt * (J1 - J2));
        }
        gR[k] += (gD0 - lam * gI0) / I;
        gR[k + 1] += (gD1 - lam * gI1) / I;
    }
    for (auto& sg : segs) {
        f128 ds = sg.u1 - sg.u0, rat = ds / sg.u0, K0 = 1 / (sg.u0 * sg.u1), K1;
        if (fabsq(rat) < f128(1e-7)) {
            f128 x = rat, x2 = x * x, x3 = x2 * x;
            K1 = (f128(1) / 2 - f128(2) / 3 * x + f128(3) / 4 * x2 - f128(4) / 5 * x3) / (sg.u0 * sg.u0);
        } else {
            K1 = (log1pq(rat) / ds - 1 / sg.u1) / ds;
        }
        f128 gEa = -sg.du * (K0 - K1) / I, gEb = -sg.du * K1 / I;
        gR[sg.k0] -= gEa * (1 - sg.f0a) + gEb * (1 - sg.f0b);
        gR[sg.k0 + 1] -= gEa * sg.f0a + gEb * sg.f0b;
        gR[sg.k1] -= gEa * (1 - sg.f1a) + gEb * (1 - sg.f1b);
        gR[sg.k1 + 1] -= gEa * sg.f1a + gEb * sg.f1b;
    }
    std::vector<f128> gp(K);
    f128 rs = 0;
    for (int j = K - 1; j >= 0; --j) { rs += gR[j + 1]; gp[j] = rs; }
    f128 dot = 0;
    for (int j = 0; j < K; ++j) dot += p[j] * gp[j];
    gz.resize(K);
    for (int j = 0; j < K; ++j) gz[j] = -f128(1e6) * p[j] * (gp[j] - dot);
    return -f128(1e6) * (lam - lam_shift);
}

f128 lbfgs_q(const std::vector<int64_t>& Tint, int64_t Q, std::vector<f128>& R, int max_iter, int m_hist) {
    int K = (int)Tint.size() - 1;
    std::vector<f128> z(K), g(K), zn(K), gn(K), Rn;
    f128 zm = 0, lam = 0;
    for (int k = 0; k < K; ++k) { z[k] = logq(fmaxq(R[k + 1] - R[k], f128(1e-30))); zm += z[k]; }
    zm /= K;
    for (int k = 0; k < K; ++k) z[k] -= zm;
    // Dynamic self-shift using current iterate (zero hardcoded targets)
    eval_asym_z_q(z, Tint, Q, f128(0), R, g, lam);
    f128 lam_shift = lam;
    f128 f = eval_asym_z_q(z, Tint, Q, lam_shift, R, g, lam);
    std::vector<std::vector<f128>> Sh, Yh;
    std::vector<f128> rhoh;
    for (int it = 0; it < max_iter; ++it) {
        f128 g2 = 0;
        for (int k = 0; k < K; ++k) g2 += g[k] * g[k];
        f128 gnrm = sqrtq(g2);
        if (gnrm < f128(1e-18)) break;
        std::vector<f128> q = g;
        int hm = (int)Sh.size();
        std::vector<f128> al(hm);
        for (int j = hm - 1; j >= 0; --j) {
            f128 dp = 0;
            for (int k = 0; k < K; ++k) dp += Sh[j][k] * q[k];
            al[j] = rhoh[j] * dp;
            for (int k = 0; k < K; ++k) q[k] -= al[j] * Yh[j][k];
        }
        f128 gam = (it == 0) ? (f128(0.1) / fmaxq(gnrm, f128(1e-10))) : f128(1);
        if (hm > 0) {
            f128 sy = 0, yy = 0;
            for (int k = 0; k < K; ++k) { sy += Sh.back()[k] * Yh.back()[k]; yy += Yh.back()[k] * Yh.back()[k]; }
            if (yy > f128(1e-50) && sy > f128(1e-50)) gam = sy / yy;
        }
        std::vector<f128> d(K);
        for (int k = 0; k < K; ++k) d[k] = gam * q[k];
        for (int j = 0; j < hm; ++j) {
            f128 dp = 0;
            for (int k = 0; k < K; ++k) dp += Yh[j][k] * d[k];
            f128 bt = rhoh[j] * dp;
            for (int k = 0; k < K; ++k) d[k] += Sh[j][k] * (al[j] - bt);
        }
        f128 dg = 0, dm = 0;
        for (int k = 0; k < K; ++k) { d[k] = -d[k]; dg += d[k] * g[k]; dm = fmaxq(dm, fabsq(d[k])); }
        if (dg >= 0) { Sh.clear(); Yh.clear(); rhoh.clear(); for (int k = 0; k < K; ++k) d[k] = -g[k]; dg = -g2; }
        f128 st = (dm > f128(2.5)) ? (f128(2.5) / dm) : f128(1);
        bool ok = false;
        f128 fn = f, ln = lam;
        for (int ls = 0; ls < 22; ++ls) {
            for (int k = 0; k < K; ++k) zn[k] = z[k] + st * d[k];
            fn = eval_asym_z_q(zn, Tint, Q, lam_shift, Rn, gn, ln);
            if (fn <= f + f128(1e-4) * st * dg) { ok = true; break; }
            st *= f128(0.4);
        }
        if (!ok) break;
        std::vector<f128> sk(K), yk(K);
        f128 sy = 0;
        for (int k = 0; k < K; ++k) { sk[k] = zn[k] - z[k]; yk[k] = gn[k] - g[k]; sy += sk[k] * yk[k]; }
        if (sy > f128(1e-50)) {
            if ((int)Sh.size() == m_hist) { Sh.erase(Sh.begin()); Yh.erase(Yh.begin()); rhoh.erase(rhoh.begin()); }
            Sh.push_back(std::move(sk)); Yh.push_back(std::move(yk)); rhoh.push_back(f128(1) / sy);
        }
        z.swap(zn); g.swap(gn); R.swap(Rn); lam = ln;
        if (f - fn < f128(1e-22) && it > 25) break;
        f = fn;
    }
    eval_asym_z_q(z, Tint, Q, lam_shift, R, g, lam);
    return lam;
}

std::vector<int64_t> deboor_remesh(const std::vector<double>& T, const std::vector<double>& R,
                                   double lam, int64_t Q, int K_out, double damp = 0.5) {
    int K = (int)T.size() - 1;
    std::vector<double> w(K, 0.0);
    auto r_at = [&](double t) -> double {
        auto it = std::upper_bound(T.begin(), T.end(), t);
        int k = std::clamp((int)(it - T.begin()) - 1, 0, K - 1);
        double dt = T[k + 1] - T[k];
        return R[k] + (dt > 0 ? (t - T[k]) / dt : 0.0) * (R[k + 1] - R[k]);
    };
    for (int k = 0; k < K; ++k) {
        double d1, i1, d2, i2, dm, im;
        double err_di = 0.0;
        if (k + 1 < K) {
            seg_DI_d(T[k], T[k + 1] - T[k], R[k], R[k + 1], d1, i1);
            seg_DI_d(T[k + 1], T[k + 2] - T[k + 1], R[k + 1], R[k + 2], d2, i2);
            seg_DI_d(T[k], T[k + 2] - T[k], R[k], R[k + 2], dm, im);
            err_di += std::abs((d1 + d2 - lam * (i1 + i2)) - (dm - lam * im));
        }
        if (k > 0) {
            seg_DI_d(T[k - 1], T[k] - T[k - 1], R[k - 1], R[k], d1, i1);
            seg_DI_d(T[k], T[k + 1] - T[k], R[k], R[k + 1], d2, i2);
            seg_DI_d(T[k - 1], T[k + 1] - T[k - 1], R[k - 1], R[k + 1], dm, im);
            err_di += std::abs((d1 + d2 - lam * (i1 + i2)) - (dm - lam * im));
        }
        err_di *= 0.5;
        double err_e = 0.0;
        if (k > 0 && k < K - 1) {
            double t0 = T[k - 1], t1 = T[k], t2 = T[k + 1];
            double u0 = r_at(t0) + r_at(2.0 - t0), u1 = r_at(t1) + r_at(2.0 - t1), u2 = r_at(t2) + r_at(2.0 - t2);
            double e12 = 0.5 * (t1 - t0) * (1 / u0 + 1 / u1) + 0.5 * (t2 - t1) * (1 / u1 + 1 / u2);
            double em = 0.5 * (t2 - t0) * (1 / u0 + 1 / u2);
            err_e = std::abs(e12 - em);
        }
        double e_tot = std::max(err_di + 0.5 * err_e, 1e-22);
        w[k] = std::cbrt(e_tot);
    }
    std::vector<double> ws(K);
    for (int k = 0; k < K; ++k) {
        double s = 0.0;
        int c = 0;
        for (int j = std::max(0, k - 2); j <= std::min(K - 1, k + 2); ++j) { s += std::log(w[j]); c++; }
        ws[k] = std::exp(s / c);
    }
    double sum_w = 0.0;
    for (int k = 0; k < K; ++k) sum_w += ws[k];
    std::vector<double> cdf(K + 1, 0.0);
    for (int k = 0; k < K; ++k) cdf[k + 1] = cdf[k] + (damp * ws[k] / sum_w + (1.0 - damp) / K);
    cdf[K] = 1.0;
    std::vector<int64_t> Tn(K_out + 1);
    Tn[0] = 0;
    Tn[K_out] = 2 * Q;
    int j = 0;
    for (int k = 1; k < K_out; ++k) {
        double target = (double)k / K_out;
        while (j + 1 < K && cdf[j + 1] < target) j++;
        double fr = (target - cdf[j]) / std::max(cdf[j + 1] - cdf[j], 1e-30);
        double t = T[j] + fr * (T[j + 1] - T[j]);
        Tn[k] = (int64_t)std::llround(t * (double)Q);
    }
    for (int k = 1; k < K_out; ++k) if (Tn[k] <= Tn[k - 1]) Tn[k] = Tn[k - 1] + 1;
    for (int k = K_out - 1; k >= 1; --k) if (Tn[k] >= Tn[k + 1]) Tn[k] = Tn[k + 1] - 1;
    return Tn;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " --uniform out_state.txt [K=20000] [rounds=18] [Q=549755813888]\n";
        return 1;
    }
    std::string mode = argv[1];
    std::string out_state = argv[2];
    int K = (argc > 3) ? std::stoi(argv[3]) : 20000;
    int n_rounds = (argc > 4) ? std::stoi(argv[4]) : 18;
    int64_t Q = (argc > 5) ? std::stoll(argv[5]) : (1LL << 39);
    if (mode != "--uniform") {
        std::cerr << "Only --uniform clean-start mode is supported.\n";
        return 1;
    }
    std::vector<int64_t> Tint(K + 1);
    std::vector<double> T(K + 1), R(K + 1);
    for (int k = 0; k <= K; ++k) {
        Tint[k] = (int64_t)(((__int128)2 * Q * k + K / 2) / K);
        T[k] = (double)Tint[k] / (double)Q;
        R[k] = (double)k / (double)K;
    }
    Tint[0] = 0; Tint[K] = 2 * Q;
    R[0] = 0.0; R[K] = 1.0;

    double lam = lbfgs_d(T, R, 2000, 80);
    std::cout << "[init uniform] K=" << K << " Q=" << (long long)Q << " lam_d=" << fmtq((f128)lam, 18) << "\n" << std::flush;
    std::vector<int64_t> best_T = Tint;
    std::vector<double> best_R = R;
    double best_lam = lam;
    for (int rd = 0; rd < n_rounds; ++rd) {
        double damp = (rd < 6) ? 0.75 : ((rd < 12) ? 0.55 : 0.35);
        auto Tn = deboor_remesh(T, R, lam, Q, K, damp);
        std::vector<double> Td(K + 1), Rd(K + 1);
        for (int k = 0; k <= K; ++k) Td[k] = (double)Tn[k] / (double)Q;
        int j = 0;
        for (int k = 0; k <= K; ++k) {
            double t = Td[k];
            while (j + 1 < K && T[j + 1] < t) j++;
            double dt = T[j + 1] - T[j], fr = (dt > 0) ? (t - T[j]) / dt : 0.0;
            Rd[k] = R[j] + fr * (R[j + 1] - R[j]);
        }
        Rd[0] = 0.0; Rd[K] = 1.0;
        for (int k = 0; k < K; ++k) if (Rd[k + 1] <= Rd[k]) Rd[k + 1] = std::nextafter(Rd[k], INFINITY);
        double ln = lbfgs_d(Td, Rd, 2500, 80);
        std::cout << "[rd " << rd << "] lam_d=" << fmtq((f128)ln, 18)
                  << " T1=" << (long long)Tn[1] << " 2-T[-2]=" << (long long)(2 * Q - Tn[K - 1])
                  << " R1=" << Rd[1] << " 1-R[-2]=" << 1.0 - Rd[K - 1] << "\n" << std::flush;
        T.swap(Td); R.swap(Rd); Tint.swap(Tn); lam = ln;
        if (ln > best_lam) { best_lam = ln; best_T = Tint; best_R = R; }
    }
    std::vector<f128> Rq(K + 1);
    for (int k = 0; k <= K; ++k) Rq[k] = (f128)best_R[k];
    Rq[0] = 0; Rq[K] = 1;
    f128 lam_q = lbfgs_q(best_T, Q, Rq, 800, 50);
    std::cout << "[FINAL Q128] lam=" << fmtq(lam_q, 18) << "\n" << std::flush;
    std::ofstream out(out_state);
    out << "deboor_clean_q128 " << Q << " " << K << "\n";
    for (int k = 0; k <= K; ++k) out << best_T[k] << (k == K ? "\n" : " ");
    for (int k = 0; k <= K; ++k) out << fmtq(Rq[k], 17) << (k == K ? "\n" : " ");
    return 0;
}
