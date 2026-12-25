// Headless checks for three mutually gravitating stars + a massless Planet.
// Build (from the project root):
//   g++ -std=c++14 -O2 -Iinclude tests/test_threebody.cpp -o tests/test_threebody.exe
// Run:
//   tests/test_threebody.exe

#include "univ/threebody.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>

using namespace threebody;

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

double max_energy_error(const DefaultSystem& sys, double dt, long long steps) {
    ThreeBodyState s = sys.state;
    const double epsilon = softening_length(dt, sys.masses);
    const double e0 = energy_com(s, sys.masses, epsilon);
    double worst = 0.0;
    for (long long i = 0; i < steps; ++i) {
        yoshida4_step(s, dt, sys.masses);
        const double err = std::fabs(energy_com(s, sys.masses, epsilon) - e0) / std::fabs(e0);
        if (!(err <= worst)) worst = err;
    }
    return worst;
}

} // namespace

int main() {
    std::cout << std::setprecision(12);
    const DefaultSystem sys = make_default_system();
    const ThreeMasses m = sys.masses;
    const ThreeBodyState initial = sys.state;
    const double defaultDt = 1e-7;
    const double epsDefault = softening_length(defaultDt, m);

    std::cout << "\n[0] three massive stars + massless Planet: initial configuration and energy\n";
    const double e0 = energy_com(initial, m, epsDefault);
    const Vec3 p0 = total_momentum(initial, m);
    const Vec3 rcm0 = center_of_mass_position(initial, m);
    const double t0 = kinetic_energy_com(initial, m);
    const double u0 = potential_energy(initial, m, epsDefault);
    std::cout << "  masses = (" << m[0] << ", " << m[1] << ", " << m[2] << ") M_sun\n"
              << "  |P| = " << p0.length() << ", |R_cm| = " << rcm0.length() << ", |V_cm| = " << center_of_mass_velocity(initial, m).length() << "\n"
              << "  E0 = " << e0 << " = T_cm " << t0 << " + softened U " << u0 << "\n"
              << "  softening at default dt = " << epsDefault << " AU\n";
    check(masses_valid(m), "three positive finite stellar masses are accepted; Planet has no mass entry");
    check(p0.length() < 1e-14 && rcm0.length() < 1e-14, "default stellar system has zero momentum and COM at the origin");
    check(center_of_mass_velocity(initial, m).length() < 1e-14 && has_zero_com_velocity(initial, m),
          "default three-star state passes the zero-momentum gate");
    check(std::isfinite(e0) && std::fabs(e0 - (t0 + u0)) < 1e-14 * std::fabs(e0),
          "energy is total COM-frame kinetic energy of all three stars plus all three mutual potentials");
    check(std::fabs(t0) > 1.0 && std::fabs(u0) > 1.0, "both kinetic and potential parts are non-trivial");
    for (int i = 0; i < 3; ++i) {
        check(initial.body[i].v.length() > 0.1, "each star has a non-zero initial velocity");
    }
    check((initial.body[3].r - initial.body[2].r).length() > 0.2 &&
          (initial.body[3].v - initial.body[2].v).length() > 1.0,
          "Planet has its own non-zero position offset and velocity about S3");

    {
        ThreeBodyState moved = initial;
        moved.body[3].r = Vec3(17.0, -9.0, 5.0);
        moved.body[3].v = Vec3(-80.0, 41.0, -23.0);
        check(total_momentum(moved, m) == p0 && center_of_mass_velocity(moved, m) == center_of_mass_velocity(initial, m),
              "Planet does not enter total momentum or the stellar COM velocity");
        check(energy_com(moved, m, epsDefault) == e0 && has_zero_com_velocity(moved, m),
              "Planet enters neither COM-frame energy (no mass) nor the zero-momentum gate");
        const Vec3 ap = planet_acceleration(initial, m, epsDefault);
        Vec3 expected;
        for (int i = 0; i < 3; ++i) {
            const Vec3 d = initial.body[i].r - initial.body[3].r;
            const double softR2 = d.length_squared() + epsDefault * epsDefault;
            expected += d * (G * m[i] / (softR2 * std::sqrt(softR2)));
        }
        std::cout << "  planet acceleration = " << ap << "\n";
        check((ap - expected).length() < 1e-12 * expected.length() && ap.length() > 1.0,
              "Planet acceleration is the softened field sum of all three massive stars");
        ThreeBodyState kickedA = initial, kickedB = initial;
        kickedB.body[3].r = Vec3(15.0, 8.0, -4.0);
        kickedB.body[3].v = Vec3(-70.0, 33.0, 21.0);
        const double kickEpsilon = softening_length(0.001, m);
        kick(kickedA, 0.001, m, kickEpsilon);
        kick(kickedB, 0.001, m, kickEpsilon);
        bool sameStars = true;
        for (int i = 0; i < 3; ++i) {
            sameStars = sameStars && (kickedA.body[i].v == kickedB.body[i].v) &&
                        (kickedA.body[i].v != initial.body[i].v);
        }
        check(sameStars, "a finite kick leaves every star velocity independent of Planet (no back-reaction)");
        check(kickedA.body[3].v != kickedB.body[3].v, "Planet itself is propagated and reacts to the star fields");
    }

    std::cout << "\n[1] fourth-order convergence of three-star COM-frame energy\n";
    const double innerPeriod = 0.508607268843; // same inner orbit as the old binary default
    double previous = 0.0, lastSlope = 0.0;
    const double dts[] = {0.005, 0.0025, 0.00125, 0.000625, 0.0003125, 0.00015625};
    for (double dt : dts) {
        const long long n = static_cast<long long>(std::ceil(innerPeriod / dt)) + 4;
        const double err = max_energy_error(sys, dt, n);
        std::cout << "  dt = " << std::setw(6) << std::setprecision(4) << dt
                  << " yr, steps = " << std::setw(6) << n
                  << ", max|dE/E0| = " << std::scientific << err << std::fixed << '\n';
        if (previous > 0.0) {
            lastSlope = std::log2(previous / err);
            std::cout << "       ratio = " << std::setprecision(3) << previous / err
                      << ", empirical order = " << lastSlope << std::setprecision(12) << '\n';
        }
        previous = err;
    }
    check(lastSlope > 3.5 && lastSlope < 4.5, "three-body energy error converges at fourth order");

    std::cout << "\n[2] long-time energy, star boundedness and test-planet motion (dt = 0.002 yr)\n";
    {
        const double dt = 0.002;
        const long long total = 50000;
        const long long window = 5000;
        const double epsLong = softening_length(dt, m);
        const double eLong0 = energy_com(initial, m, epsLong);
        ThreeBodyState s = initial;
        double firstWindow = 0.0, lastWindow = 0.0, overall = 0.0, finalError = 0.0;
        double minPlanetS3 = 1e100, maxPlanetS3 = 0.0, maxPlanetOrigin = 0.0;
        double maxStarOrigin = 0.0;
        for (long long i = 1; i <= total; ++i) {
            yoshida4_step(s, dt, m);
            const double err = std::fabs(energy_com(s, m, epsLong) - eLong0) / std::fabs(eLong0);
            overall = std::max(overall, err);
            if (i <= window) firstWindow = std::max(firstWindow, err);
            if (i > total - window) lastWindow = std::max(lastWindow, err);
            finalError = err;
            const double ps = (s.body[3].r - s.body[2].r).length();
            minPlanetS3 = std::min(minPlanetS3, ps);
            maxPlanetS3 = std::max(maxPlanetS3, ps);
            maxPlanetOrigin = std::max(maxPlanetOrigin, s.body[3].r.length());
            for (int k = 0; k < 3; ++k) maxStarOrigin = std::max(maxStarOrigin, s.body[k].r.length());
        }
        std::cout << "  softening length at dt = " << epsLong << " AU\n"
                  << "  orbits simulated (inner) : " << total * dt / innerPeriod << '\n'
                  << "  energy max error first window : " << std::scientific << firstWindow << '\n'
                  << "  energy max error last  window : " << lastWindow << '\n'
                  << "  final |dE/E0| : " << finalError << ", overall max : " << overall << std::fixed << '\n'
                  << "  Planet-S3 distance range : [" << minPlanetS3 << ", " << maxPlanetS3 << "] AU\n"
                  << "  max Planet distance from origin : " << maxPlanetOrigin << " AU\n"
                  << "  max star distance from origin : " << maxStarOrigin << " AU\n";
        check(overall < 1e-5, "three-star COM-frame energy error stays small for a long hierarchical run");
        check(lastWindow < firstWindow * 4.0 + 1e-12, "three-star energy error has no secular growth");
        check(finalError < 1e-5, "final three-star energy error stays bounded");
        check(maxStarOrigin < 6.0 && std::isfinite(maxStarOrigin), "all three massive stars remain bounded");
        check(minPlanetS3 > 0.02 && maxPlanetS3 < 1.0 && maxPlanetOrigin < 5.0,
              "massless Planet stays on a bound small orbit around moving S3");
        check((s.body[3].r - initial.body[3].r).length() > 0.05, "Planet has moved substantially over the run");
    }

    std::cout << "\n[3] momentum, COM rest, and reversibility (all four bodies)\n";
    {
        ThreeMasses mGeneral = {{0.63, 1.07, 0.41}};
        ThreeBodyState s = initial;
        shift_velocities_to_zero_com(s, mGeneral);
        const Vec3 pStart = total_momentum(s, mGeneral);
        const Vec3 rcm = center_of_mass_position(s, mGeneral);
        double worstP = 0.0, worstRcm = 0.0;
        for (int i = 0; i < 50000; ++i) {
            yoshida4_step(s, 0.002, mGeneral);
            worstP = std::max(worstP, (total_momentum(s, mGeneral) - pStart).length());
            worstRcm = std::max(worstRcm, (center_of_mass_position(s, mGeneral) - rcm).length());
        }
        std::cout << "  general masses 0.63:1.07:0.41: max |P(t)-P(0)| = " << std::scientific << worstP
                  << ", max |R_cm(t)-R_cm(0)| = " << worstRcm << std::fixed << '\n';
        check(pStart.length() < 1e-14 && has_zero_com_velocity(s, mGeneral), "general three-star COM state is accepted after the run");
        check(worstP < 1e-12, "three-star total momentum is conserved with general unequal masses");
        check(worstRcm < 1e-10, "three-star COM stays at rest to round-off precision for general masses");
    }
    {
        ThreeBodyState s = initial;
        const double dt = 0.002;
        for (int i = 0; i < 2000; ++i) yoshida4_step(s, dt, m);
        for (int i = 0; i < 2000; ++i) yoshida4_step(s, -dt, m);
        double worstR = 0.0, worstV = 0.0;
        for (int b = 0; b < 4; ++b) {
            worstR = std::max(worstR, (s.body[b].r - initial.body[b].r).length());
            worstV = std::max(worstV, (s.body[b].v - initial.body[b].v).length());
        }
        std::cout << "  forward + backward 2000 + 2000 steps: max |dr| = " << std::scientific << worstR
                  << " AU, max |dv| = " << worstV << " AU/yr" << std::fixed << '\n';
        check(worstR < 1e-10 && worstV < 1e-10, "forward and backward integration returns all four bodies to the initial state");
    }

    std::cout << "\n[4] automatic velocity adjustment for each body and common frame shift\n";
    {
        ThreeBodyState s = initial;
        s.body[0].v = Vec3(0.31, -0.47, 0.19);
        s.body[1].v = Vec3(1.83, -0.52, 0.77);
        s.body[2].v = Vec3(-0.64, 0.28, 1.12);
        s.body[3].v = Vec3(5.0, -3.0, 2.0);
        check(!has_zero_com_velocity(s, m), "arbitrary stellar velocities give a non-zero COM velocity");
        for (int i = 0; i < 3; ++i) {
            ThreeBodyState adjusted = s;
            Vec3 expected;
            for (int j = 0; j < 3; ++j) {
                if (j != i) expected += s.body[j].v * m[j];
            }
            expected *= (-1.0 / m[i]);
            adjust_velocity_for_zero_com(adjusted, m, i);
            bool othersUnchanged = true;
            for (int j = 0; j < 3; ++j) {
                if (j != i) othersUnchanged = othersUnchanged && (adjusted.body[j].v == s.body[j].v);
            }
            std::cout << "  star " << (i + 1) << " adjusted v = " << adjusted.body[i].v << "\n";
            check((adjusted.body[i].v - expected).length() < 1e-14 && othersUnchanged,
                  "star auto-adjust uses only the other two stars and leaves them unchanged");
            check(adjusted.body[3].v == s.body[3].v, "star auto-adjust leaves Planet velocity unchanged");
            check(total_momentum(adjusted, m).length() < 1e-13 && has_zero_com_velocity(adjusted, m),
                  "star auto-adjust makes the stellar COM velocity zero");
        }
    }
    {
        ThreeBodyState s = initial;
        s.body[0].v = Vec3(0.31, -0.47, 0.19);
        s.body[1].v = Vec3(1.83, -0.52, 0.77);
        s.body[2].v = Vec3(-0.64, 0.28, 1.12);
        s.body[3].v = Vec3(5.0, -3.0, 2.0);
        const Vec3 vcm = center_of_mass_velocity(s, m);
        const Vec3 pBefore = total_momentum(s, m);
        const double eBefore = energy_com(s, m, epsDefault);
        ThreeBodyState adjusted = s;
        adjust_planet_velocity_to_com_frame(adjusted, m);
        bool starsSame = true;
        for (int i = 0; i < 3; ++i) starsSame = starsSame && (adjusted.body[i].r == s.body[i].r) && (adjusted.body[i].v == s.body[i].v);
        std::cout << "  Planet auto-adjust sets v_P = V_cm(stars) = " << vcm << "\n";
        check((adjusted.body[3].v - vcm).length() < 1e-15 && starsSame,
              "Planet auto-adjust sets only Planet's velocity to the stellar COM velocity");
        check(total_momentum(adjusted, m) == pBefore && energy_com(adjusted, m, epsDefault) == eBefore,
              "Planet adjustment cannot change stellar momentum or three-star energy");
        check(!has_zero_com_velocity(adjusted, m), "Planet adjustment alone cannot repair a non-zero stellar COM drift");
        ThreeBodyState rest = initial;
        rest.body[3].v = Vec3(7.0, -3.0, 11.0);
        adjust_planet_velocity_to_com_frame(rest, m);
        check(rest.body[3].v.length() < 1e-15 && has_zero_com_velocity(rest, m),
              "with stars already in their COM frame, Planet auto-adjust makes v_P zero");
    }
    {
        ThreeBodyState s = initial;
        s.body[0].v = Vec3(0.31, -0.47, 0.19);
        s.body[1].v = Vec3(1.83, -0.52, 0.77);
        s.body[2].v = Vec3(-0.64, 0.28, 1.12);
        s.body[3].v = Vec3(5.0, -3.0, 2.0);
        const Vec3 shift = center_of_mass_velocity(s, m);
        const ThreeBodyState before = s;
        const double eBefore = energy_com(s, m, epsDefault);
        shift_velocities_to_zero_com(s, m);
        bool sameShift = true, sameRelative = true;
        for (int b = 0; b < 4; ++b) {
            sameShift = sameShift && (s.body[b].v - (before.body[b].v - shift)).length() < 1e-15;
            sameRelative = sameRelative && ((s.body[b].v - s.body[0].v) - (before.body[b].v - before.body[0].v)).length() < 1e-15;
        }
        check(sameShift, "reference-frame shift subtracts the same V_cm from all four bodies, including Planet");
        check(sameRelative, "reference-frame shift preserves every body-to-body relative velocity");
        check(has_zero_com_velocity(s, m), "reference-frame shift makes the stellar COM velocity zero");
        check(std::fabs(energy_com(s, m, epsDefault) - eBefore) < 1e-13 * std::fabs(eBefore),
              "reference-frame shift leaves the three-star COM-frame energy unchanged");
        shift_velocities_to_zero_com(s, m);
        check(has_zero_com_velocity(s, m), "shifting an already zero-momentum state is harmless");
    }
    {
        ThreeBodyState tiny = initial;
        for (int i = 0; i < 3; ++i) tiny.body[i].v += Vec3(1e-4, 0.0, 0.0);
        check(!has_zero_com_velocity(tiny, m), "a small non-zero stellar COM velocity is rejected, not rounded to zero");
        ThreeBodyState stopped = initial;
        for (int i = 0; i < 3; ++i) stopped.body[i].v = Vec3(0.0, 0.0, 0.0);
        stopped.body[3].v = Vec3(123.0, -8.0, 6.0);
        check(has_zero_com_velocity(stopped, m), "with all massive stars at rest the gate accepts, regardless of massless Planet velocity");
    }

    std::cout << "\n[5] step-adaptive Plummer softening\n";
    {
        const double eSmall = softening_length(1e-5, m);
        const double eTwice = softening_length(2e-5, m);
        const double eBack = softening_length(-1e-5, m);
        const ThreeMasses heavier = {{2.0, 4.0, 2.0}}; // 4x total mass
        const double eHeavy = softening_length(1e-5, heavier);
        std::cout << "  epsilon(dt=1e-5) = " << eSmall << " AU, epsilon(2dt) = " << eTwice
                  << " AU, ratio = " << eTwice / eSmall << "\n";
        check(eSmall > 0.0 && std::isfinite(eSmall), "softening length is positive and finite for a positive step");
        check(std::fabs(eTwice / eSmall - std::cbrt(4.0)) < 1e-12,
              "softening length scales with dt^(2/3), the free-fall length of the step");
        check(eBack == eSmall, "backward dt uses the same softening length (dt squared)");
        check(std::fabs(eHeavy / eSmall - std::cbrt(4.0)) < 1e-12,
              "softening length also scales with the cube root of total stellar mass");
        check(softening_length(0.0, m) == 0.0, "dt=0 gives the unsoftened limit");
    }
    {
        const double epsilon = softening_length(1e-3, m);
        ThreeBodyState coincident = initial;
        coincident.body[1].r = coincident.body[0].r; // two stars at exactly the same point
        coincident.body[3].r = coincident.body[2].r; // Planet at S3's centre
        const double u = potential_energy(coincident, m, epsilon);
        const Vec3 ap = planet_acceleration(coincident, m, epsilon);
        ThreeBodyState kicked = coincident;
        kick(kicked, 0.001, m, epsilon);
        std::cout << "  coincidence: U = " << u << ", planet acceleration = " << ap << "\n";
        check(std::isfinite(u) && u < 0.0, "softened potential stays finite at zero separation");
        check(std::isfinite(ap.x) && std::isfinite(ap.y) && std::isfinite(ap.z) && ap.length() < 200.0,
              "softened star field stays finite even when Planet sits at a star's centre");
        check(is_finite_state(kicked) && std::isfinite(energy_com(kicked, m, epsilon)),
              "a kick of coincident bodies is finite (no division by zero force)");
        const double regularU = potential_energy(initial, m, epsDefault);
        const double newtonU = potential_energy(initial, m, 0.0);
        check(regularU > newtonU && std::isfinite(newtonU), "softening makes the potential less negative and bounded below");
        check(std::fabs(regularU - newtonU) < 1e-6 * std::fabs(newtonU),
              "for ordinary separations and a small step softening is a tiny correction");
    }
    {
        // Two equal stars head-on from rest inside the softened core, plus a
        // distant third star and a Planet.  Without softening the force would
        // diverge at the crossing; the Plummer core must keep this finite.
        const ThreeMasses mc = {{0.6, 0.6, 0.3}};
        ThreeBodyState s;
        s.body[0] = OrbitState(Vec3(-0.0005, 0.0, 0.0), Vec3(0.0, 0.0, 0.0));
        s.body[1] = OrbitState(Vec3( 0.0005, 0.0, 0.0), Vec3(0.0, 0.0, 0.0));
        s.body[2] = OrbitState(Vec3( 2.0, 0.5, 0.3), Vec3(0.0, 0.0, 0.0));
        s.body[3] = OrbitState(Vec3( 0.2, 0.1, 0.05), Vec3(0.0, 0.0, 0.0));
        const double dt = 0.01;
        const double epsilon = softening_length(dt, mc);
        const double eStart = energy_com(s, mc, epsilon);
        double worst = 0.0, closest = 1e100;
        bool finite = true;
        for (int i = 0; i < 5000; ++i) {
            yoshida4_step(s, dt, mc);
            finite = finite && is_finite_state(s);
            if (!finite) break;
            const double e = energy_com(s, mc, epsilon);
            if (!std::isfinite(e)) { finite = false; break; }
            worst = std::max(worst, std::fabs(e - eStart) / std::fabs(eStart));
            closest = std::min(closest, (s.body[0].r - s.body[1].r).length());
        }
        std::cout << "  head-on core: epsilon = " << epsilon << " AU, closest S1-S2 = " << closest
                  << " AU, max relative softened-energy error = " << std::scientific << worst << std::fixed << "\n";
        check(finite, "head-on core crossing stays finite for 5000 steps (softening prevents force divergence)");
        check(finite && worst < 2e-3, "softened COM-frame energy stays conserved through the close core passage");
        check(finite && (s.body[0].r - initial.body[0].r).length() > 0.01,
              "the close pair actually evolves through the softened core");
    }

    std::cout << "\n[6] planet-only gravitational cage beyond 10 AU\n";
    {
        check(cage_acceleration(Vec3(0.0, 0.0, 0.0)) == Vec3(), "cage is zero at the origin");
        check(cage_acceleration(Vec3(3.0, 4.0, 0.0)) == Vec3(), "cage is zero inside r=10 AU");
        check(cage_acceleration(Vec3(6.0, 8.0, 0.0)) == Vec3(), "cage is exactly zero on the r=10 AU boundary");
        const Vec3 a11 = cage_acceleration(Vec3(0.0, 0.0, 11.0));
        check((a11 - Vec3(0.0, 0.0, -50.0)).length() < 1e-12 &&
              a11.y == 0.0 && a11.x == 0.0,
              "at r=11 the cage points toward origin with magnitude 50*(11-10)^3 = 50 AU/yr^2");
        const Vec3 a12 = cage_acceleration(Vec3(0.0, 12.0, 0.0));
        check((a12 - Vec3(0.0, -400.0, 0.0)).length() < 1e-12,
              "at r=12 on +y the cage is (0,-400,0): inward and cubic in (r-10)");
        const Vec3 a20 = cage_acceleration(Vec3(-20.0, 0.0, 0.0));
        check((a20 - Vec3(50000.0, 0.0, 0.0)).length() < 1e-6,
              "at r=20 on -x the cage is (50000,0,0): opposite the position vector");
        const Vec3 aFar = cage_acceleration(Vec3(0.0, 0.0, -10.001));
        check(aFar.z > 0.0 && std::fabs(aFar.length() - 50.0 * 1e-9) < 1e-12,
              "cage magnitude just outside 10 AU follows 50*(r-10)^3");

        const double epsilon = softening_length(0.002, m);
        ThreeBodyState near = initial, far = initial;
        far.body[3].r = Vec3(20.0, 0.0, 0.0);
        Vec3 starSum;
        for (int i = 0; i < 3; ++i) {
            const Vec3 d = initial.body[i].r - far.body[3].r;
            const double softR2 = d.length_squared() + epsilon * epsilon;
            starSum += d * (G * m[i] / (softR2 * std::sqrt(softR2)));
        }
        const Vec3 totalFar = planet_acceleration(far, m, epsilon);
        check((totalFar - (starSum + Vec3(-50000.0, 0.0, 0.0))).length() < 1e-8,
              "planet_acceleration adds exactly the cage to the three softened star fields");
        check(cage_acceleration(near.body[3].r) == Vec3(), "default Planet well inside 10 AU receives no cage term");
        const Vec3 starBefore = initial.body[0].v;
        ThreeBodyState kickedNear = near, kickedFar = far;
        kick(kickedNear, 0.002, m, epsilon);
        kick(kickedFar, 0.002, m, epsilon);
        bool sameStars = true;
        for (int i = 0; i < 4; ++i) {
            if (i == 3) continue;
            sameStars = sameStars && kickedNear.body[i].v == kickedFar.body[i].v && kickedNear.body[i].v != initial.body[i].v;
        }
        check(sameStars && starBefore == initial.body[0].v, "the cage is Planet-only: star velocities do not depend on Planet's cage");
        check(kickedFar.body[3].v.x < kickedNear.body[3].v.x,
              "the cage gives a far Planet an extra velocity kick toward the origin");

        // A Planet initially outside the cage at rest is pulled back inward.
        ThreeBodyState trapped = initial;
        trapped.body[3].r = Vec3(20.0, 0.0, 0.0);
        trapped.body[3].v = Vec3(0.0, 0.0, 0.0);
        const double cageDt = 1.0e-5;
        double maxRadius = trapped.body[3].r.length();
        bool finite = true;
        for (int i = 0; i < 200 && finite; ++i) {
            yoshida4_step(trapped, cageDt, m);
            finite = is_finite_state(trapped);
            maxRadius = std::max(maxRadius, trapped.body[3].r.length());
        }
        std::cout << "  trapped Planet r0=20 AU after 200 steps: r=" << trapped.body[3].r.length()
                  << " AU, max radius=" << maxRadius << " AU\n";
        check(finite && trapped.body[3].r.length() < 20.0 && trapped.body[3].r.length() > 10.0,
              "a Planet released at r=20 AU is pulled inward by the cage, while remaining finite");
        check(maxRadius <= 20.0 + 1e-12, "the cage never pushes a Planet outward");
    }

    if (g_failures == 0) {
        std::cout << "\nALL THREE-BODY TESTS PASSED\n";
        return 0;
    }
    std::cout << "\n" << g_failures << " TEST(S) FAILED\n";
    return 1;
}
