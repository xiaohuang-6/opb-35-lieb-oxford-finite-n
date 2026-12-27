#include <cstdint>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

// Builds symmetric dense normal matrix H = A * diag(d) * A^T (B x B),
// where column j has N bin entries cols_b[j*N .. j*N+N-1] (multiplicities allowed).
// Exact CSR-transpose parallel loop: zero atomics, zero races.
void build_adat_rowpar(
    int B, int N, int nc,
    const int32_t* cols_b,
    const double* d,
    double reg,
    double* H
) {
    // Build row -> list of (col, mult)
    std::vector<int32_t> row_cnt(B, 0);
    for (int j = 0; j < nc; ++j) {
        if (d[j] <= 0.0) continue;
        const int32_t* c = cols_b + (int64_t)j * N;
        for (int p = 0; p < N; ++p) row_cnt[c[p]]++;
    }
    std::vector<int64_t> row_off(B + 1, 0);
    for (int r = 0; r < B; ++r) row_off[r + 1] = row_off[r] + row_cnt[r];
    std::vector<int32_t> row_col(row_off[B]);
    std::vector<int64_t> cur = row_off;
    for (int j = 0; j < nc; ++j) {
        if (d[j] <= 0.0) continue;
        const int32_t* c = cols_b + (int64_t)j * N;
        for (int p = 0; p < N; ++p) {
            int r = c[p];
            row_col[cur[r]++] = j;
        }
    }
    #pragma omp parallel for schedule(dynamic, 16)
    for (int r = 0; r < B; ++r) {
        double* Hr = H + (int64_t)r * B;
        std::fill(Hr, Hr + B, 0.0);
        int64_t s0 = row_off[r], s1 = row_off[r + 1];
        for (int64_t k = s0; k < s1; ++k) {
            int j = row_col[k];
            double dj = d[j];
            const int32_t* c = cols_b + (int64_t)j * N;
            for (int p = 0; p < N; ++p) Hr[c[p]] += dj;
        }
        Hr[r] += reg;
    }
}

// Compute y = A * x (length B)
void apply_A(int B, int N, int nc, const int32_t* cols_b, const double* x, double* y) {
    std::fill(y, y + B, 0.0);
    for (int j = 0; j < nc; ++j) {
        double xj = x[j];
        const int32_t* c = cols_b + (int64_t)j * N;
        for (int p = 0; p < N; ++p) y[c[p]] += xj;
    }
}

// Compute z = A^T * y (length nc)
void apply_AT(int B, int N, int nc, const int32_t* cols_b, const double* y, double* z) {
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < nc; ++j) {
        const int32_t* c = cols_b + (int64_t)j * N;
        double s = 0.0;
        for (int p = 0; p < N; ++p) s += y[c[p]];
        z[j] = s;
    }
}

}
