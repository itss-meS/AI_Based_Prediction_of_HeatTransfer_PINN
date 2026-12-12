// 2D heat-conduction reference solver with OpenMP.
// Same explicit finite-difference scheme as thermopinn/reference.py, so the two can be compared.
//
// Build:  g++ -O2 -fopenmp -o fd_solver fd_solver.cpp   (without -fopenmp it still builds, on one thread)
// Run:    OMP_NUM_THREADS=4 ./fd_solver n tau_end n_out ic cx cy sigma amp bcL bcR bcB bcT vL vR vB vT Bi out.bin
//   ic  : 0 = sine, 1 = gaussian, 2 = zero
//   bc* : 0 = fixed value (v*), 1 = insulated, 2 = convective
// Output: float32 file, n_out frames of n x n values (row = y index, column = x index).
// Prints:  time_s=<solver seconds> steps=<number of steps> threads=<threads used>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#else  // compiler without OpenMP: the same program runs on one thread
#include <chrono>
static double omp_get_wtime() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}
static int omp_get_max_threads() { return 1; }
#endif

static const double kPi = 3.14159265358979323846;  // M_PI is not defined by every Windows compiler

int main(int argc, char** argv) {
    if (argc != 19) {
        std::fprintf(stderr, "usage: fd_solver n tau_end n_out ic cx cy sigma amp bcL bcR bcB bcT vL vR vB vT Bi out.bin\n");
        return 1;
    }
    int a = 1;
    const int n = std::atoi(argv[a++]);
    const double tau_end = std::atof(argv[a++]);
    const int n_out = std::atoi(argv[a++]);
    const int ic = std::atoi(argv[a++]);
    const double cx = std::atof(argv[a++]), cy = std::atof(argv[a++]);
    const double sigma = std::atof(argv[a++]), amp = std::atof(argv[a++]);
    int bc[4];
    double bv[4];
    for (int k = 0; k < 4; k++) bc[k] = std::atoi(argv[a++]);  // L R B T
    for (int k = 0; k < 4; k++) bv[k] = std::atof(argv[a++]);
    const double Bi = std::atof(argv[a++]);
    const char* outpath = argv[a++];

    const double dx = 1.0 / (n - 1);
    const int steps = (int)std::ceil(tau_end / (0.2 * dx * dx));
    const double lam = (tau_end / steps) / (dx * dx);

    std::vector<double> U((size_t)n * n), V((size_t)n * n);
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            double x = i * dx, y = j * dx, v = 0.0;
            if (ic == 0) v = std::sin(kPi * x) * std::sin(kPi * y);
            if (ic == 1) {
                double r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
                v = amp * std::exp(-r2 / (2.0 * sigma * sigma));
            }
            U[(size_t)j * n + i] = v;
        }

    auto fix = [&](std::vector<double>& A) {
        for (int k = 0; k < n; k++) {
            if (bc[0] == 0) A[(size_t)k * n] = bv[0];               // left   (x = 0)
            if (bc[1] == 0) A[(size_t)k * n + n - 1] = bv[1];       // right  (x = 1)
            if (bc[2] == 0) A[k] = bv[2];                           // bottom (y = 0)
            if (bc[3] == 0) A[(size_t)(n - 1) * n + k] = bv[3];     // top    (y = 1)
        }
    };
    // value of the point outside the plate: insulated copies the inner neighbour, convective adds the slope
    auto ghost = [&](int code, double inner, double edge) {
        return code == 2 ? inner - 2.0 * dx * Bi * edge : inner;
    };

    fix(U);
    std::vector<float> out((size_t)n_out * n * n);
    auto save = [&](int f) {
        for (size_t q = 0; q < (size_t)n * n; q++) out[(size_t)f * n * n + q] = (float)U[q];
    };
    save(0);
    int next = 1;
    int target = (int)std::floor(next * (double)steps / (n_out - 1) + 0.5);

    const double t0 = omp_get_wtime();
    for (int s = 1; s <= steps; s++) {
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                const size_t id = (size_t)j * n + i;
                const double c = U[id];
                const double l = i > 0 ? U[id - 1] : ghost(bc[0], U[id + 1], c);
                const double r = i < n - 1 ? U[id + 1] : ghost(bc[1], U[id - 1], c);
                const double b = j > 0 ? U[id - n] : ghost(bc[2], U[id + n], c);
                const double t = j < n - 1 ? U[id + n] : ghost(bc[3], U[id - n], c);
                V[id] = c + lam * (l + r + b + t - 4.0 * c);
            }
        }
        fix(V);
        U.swap(V);
        while (next < n_out && s == target) {
            save(next);
            next++;
            if (next < n_out) target = (int)std::floor(next * (double)steps / (n_out - 1) + 0.5);
        }
    }
    const double t1 = omp_get_wtime();
    while (next < n_out) save(next++);

    FILE* f = std::fopen(outpath, "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", outpath); return 2; }
    std::fwrite(out.data(), sizeof(float), out.size(), f);
    std::fclose(f);
    std::printf("time_s=%.6f steps=%d threads=%d\n", t1 - t0, steps, omp_get_max_threads());
    return 0;
}
