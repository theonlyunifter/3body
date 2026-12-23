// Headless checks for the Yoshida 4th-order symplectic integrator.
// Build (from the project root):
//   g++ -std=c++14 -O2 -Iinclude tests/test_symplectic.cpp -o tests/test_symplectic.exe
// Run:
//   tests/test_symplectic.exe

#include "univ/symplectic.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {

int g_failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        ++g_failures;
        std::cout << "  [FAIL] " << what << '\n';
    } else {
        std::cout << "  [ ok ] " << what << '\n';
    }
}

const Vec3 R0(0.80, 0.50, 0.30);   // AU, a generic point (no zero component)
const Vec3 V0(-2.60, 5.30, -1.90); // AU/yr, tangent to the orbit
const double MU = G;               // central mass = 1 solar mass

double relative_energy_error(const OrbitState& s, double e0) {
    return (specific_energy(s.r, s.v, MU) - e0) / e0;
}

// Largest |dE/E0| seen during a run of `steps` steps.
double max_energy_error(double dt, long long steps) {
    OrbitState s(R0, V0);
    const double e0 = specific_energy(s.r, s.v, MU);
    double worst = 0.0;
    for (long long i = 0; i < steps; ++i) {
        symplectic::yoshida4_step(s, dt, MU);
        const double error = std::fabs(relative_energy_error(s, e0));
        if (!(error <= worst)) worst = error; // also propagates NaN
    }
    return worst;
}

} // namespace

int main() {
    std::cout << std::setprecision(12);
    std::cout << "mu = " << MU << " AU^3/yr^2\n";

    const OrbitState initial(R0, V0);
    const double e0 = specific_energy(initial.r, initial.v, MU);
    const double h0 = initial.r.cross(initial.v).length();
    const double a = -MU / (2.0 * e0);
    const double period = 2.0 * symplectic::PI * std::sqrt(a * a * a / MU);
    const double eccentricity = std::sqrt(std::max(0.0, 1.0 + 2.0 * e0 * h0 * h0 / (MU * MU)));
    std::cout << "initial orbit: a = " << a << " AU, e = " << eccentricity
              << ", period = " << period << " yr\n";
    check(e0 < 0.0 && eccentricity > 0.0 && eccentricity < 1.0,
          "initial condition is a bound, non-circular 3-D Kepler orbit");
    check(std::fabs(R0.dot(V0)) < 1e-12, "initial velocity is perpendicular to r (peri/apoapsis start)");

    // ------------------------------------------------------------------
    // 0. The repaired gravity helper must be inverse-square (the old code
    //    divided by |r| instead of |r|^3).
    // ------------------------------------------------------------------
    std::cout << "\n[0] inverse-square central gravity\n";
    {
        const Vec3 a1 = central_gravity(MU, Vec3(1.0, 0.0, 0.0));
        const Vec3 a2 = central_gravity(MU, Vec3(2.0, 0.0, 0.0));
        const Vec3 viaOldName = gravitation_a(1.0, Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0));
        const double ratio = a1.length() / a2.length();
        std::cout << "  |a(1 AU)| / |a(2 AU)| = " << ratio << ", a(1 AU) = " << a1 << '\n';
        check((a1 - Vec3(-MU, 0.0, 0.0)).length() < 1e-12 * MU,
              "acceleration at (1,0,0) points to the origin with magnitude mu / r^2");
        check(std::fabs(ratio - 4.0) < 1e-12, "acceleration falls as 1/r^2 (1/r^3 force denominator)");
        check((viaOldName - a1).length() < 1e-12 * MU,
              "gravitation_a() and central_gravity() agree for a central body at the origin");
    }

    // ------------------------------------------------------------------
    // 1. Convergence: the energy error of an order-p method scales as dt^p.
    // ------------------------------------------------------------------
    std::cout << "\n[1] order of the energy error (expected slope 4)\n";
    const double dts[] = {0.04, 0.02, 0.01, 0.005};
    double previous = 0.0;
    double last_slope = 0.0;
    for (double dt : dts) {
        const long long n = static_cast<long long>(std::ceil(period / dt)) + 4;
        const double err = max_energy_error(dt, n);
        std::cout << "  dt = " << std::setw(6) << std::setprecision(4) << dt
                  << " yr, steps = " << std::setw(6) << n
                  << ", max|dE/E0| = " << std::scientific << err << std::fixed << '\n';
        if (previous > 0.0) {
            const double slope = std::log2(previous / err);
            last_slope = slope;
            std::cout << "       ratio to previous = " << std::setprecision(3) << previous / err
                      << ", empirical order = " << slope << std::setprecision(12) << '\n';
        }
        previous = err;
    }
    check(last_slope > 3.5 && last_slope < 4.5, "energy error converges at 4th order");

    // ------------------------------------------------------------------
    // 2. Symplectic behaviour: no secular growth of the energy error.
    // ------------------------------------------------------------------
    std::cout << "\n[2] long-time energy behaviour (dt = 0.01 yr)\n";
    {
        const double dt = 0.01;
        OrbitState s(R0, V0);
        const long long total = 60000; // about 640 orbits
        const long long window = 8000;
        double first_window = 0.0, last_window = 0.0, overall = 0.0, final_error = 0.0;
        for (long long i = 1; i <= total; ++i) {
            symplectic::yoshida4_step(s, dt, MU);
            const double err = std::fabs(relative_energy_error(s, e0));
            overall = std::max(overall, err);
            if (i <= window) first_window = std::max(first_window, err);
            if (i > total - window) last_window = std::max(last_window, err);
            final_error = err;
        }
        std::cout << "  orbits simulated : " << total * dt / period << '\n'
                  << "  max error first window : " << std::scientific << first_window << '\n'
                  << "  max error last  window : " << last_window << '\n'
                  << "  final |dE/E0|          : " << final_error << '\n'
                  << "  overall max            : " << overall << std::fixed << '\n';
        check(overall < 1e-5, "energy error stays small for hundreds of orbits");
        check(last_window < first_window * 4.0 + 1e-12,
              "energy error does not grow secularly (symplectic behaviour)");
        check(final_error < 1e-5, "final energy error remains bounded");
    }

    // ------------------------------------------------------------------
    // 3. Angular momentum is conserved (the force is central in 3-D).
    // ------------------------------------------------------------------
    std::cout << "\n[3] 3-D angular momentum conservation\n";
    {
        OrbitState s(R0, V0);
        const Vec3 h_start = s.r.cross(s.v);
        const double dt = 0.005;
        double worst = 0.0;
        for (int i = 0; i < 4000; ++i) {
            symplectic::yoshida4_step(s, dt, MU);
            const double rel = (s.r.cross(s.v) - h_start).length() / h_start.length();
            worst = std::max(worst, rel);
        }
        std::cout << "  max relative |L - L0| / |L0| = " << std::scientific << worst << std::fixed << '\n';
        check(worst < 1e-11, "angular momentum vector is conserved to round-off level");
        check(std::fabs(h_start.x) > 0.1 && std::fabs(h_start.y) > 0.1 && std::fabs(h_start.z) > 0.1,
              "orbit is genuinely three-dimensional (L has all three components)");
    }

    // ------------------------------------------------------------------
    // 4. Time reversibility of the symmetric step.
    // ------------------------------------------------------------------
    std::cout << "\n[4] time reversibility\n";
    {
        OrbitState s(R0, V0);
        const double dt = 0.005;
        for (int i = 0; i < 2000; ++i) symplectic::yoshida4_step(s, dt, MU);
        for (int i = 0; i < 2000; ++i) symplectic::yoshida4_step(s, -dt, MU);
        const double dr = (s.r - R0).length();
        const double dv = (s.v - V0).length();
        std::cout << "  |r(back) - r0| = " << std::scientific << dr
                  << ", |v(back) - v0| = " << dv << std::fixed << '\n';
        check(dr < 1e-10 && dv < 1e-10, "forward + backward integration returns to the initial state");
    }

    // ------------------------------------------------------------------
    // 5. The orbit really moves in z and spans all three projections.
    // ------------------------------------------------------------------
    std::cout << "\n[5] three-dimensional coverage\n";
    {
        OrbitState s(R0, V0);
        Vec3 lo = s.r, hi = s.r;
        const double dt = 0.005;
        const long long n = static_cast<long long>(std::ceil(period / dt)) + 2;
        for (long long i = 0; i < n; ++i) {
            symplectic::yoshida4_step(s, dt, MU);
            lo = lo.min(s.r);
            hi = hi.max(s.r);
        }
        std::cout << "  x range: [" << lo.x << ", " << hi.x << "]\n"
                  << "  y range: [" << lo.y << ", " << hi.y << "]\n"
                  << "  z range: [" << lo.z << ", " << hi.z << "]\n";
        check(hi.x - lo.x > 0.3 && hi.y - lo.y > 0.3 && hi.z - lo.z > 0.3,
              "orbit has a non-degenerate extent in x, y and z (all three views are open ellipses)");
    }

    if (g_failures == 0) {
        std::cout << "\nALL SYMPLECTIC TESTS PASSED\n";
        return 0;
    }
    std::cout << "\n" << g_failures << " TEST(S) FAILED\n";
    return 1;
}
