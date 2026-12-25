// Headless checks for stellar luminosities -> Planet equilibrium temperature.
// Build (from the project root):
//   g++ -std=c++14 -O2 -Iinclude tests/test_thermal.cpp -o tests/test_thermal.exe

#include "univ/thermal.h"

#include <cmath>
#include <iomanip>
#include <iostream>

using namespace threebody;
using namespace thermal;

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

} // namespace

int main() {
    std::cout << std::setprecision(12);
    const double pi = symplectic::PI;
    const double earthT = std::pow(SOLAR_LUMINOSITY_SI /
                                   (16.0 * pi * STEFAN_BOLTZMANN_SI * AU_SI * AU_SI), 0.25);
    std::cout << "one L_sun star at 1 AU -> " << earthT << " K\n";

    // ------------------------------------------------------------------
    // 0. The specified equation at 1 AU / 1 L_sun, and the three-star sum.
    // ------------------------------------------------------------------
    std::cout << "\n[0] specified radiative-equilibrium formula\n";
    ThreeBodyState one;
    one.body[0] = OrbitState(Vec3(0.0, 0.0, 0.0), Vec3());
    one.body[1] = OrbitState(Vec3(100.0, 0.0, 0.0), Vec3());
    one.body[2] = OrbitState(Vec3(-100.0, 0.0, 0.0), Vec3());
    one.body[3] = OrbitState(Vec3(1.0, 0.0, 0.0), Vec3());
    const ThreeLuminosities onlyS1 = {{1.0, 0.0, 0.0}};
    const double tEarth = planet_temperature(one, onlyS1);
    std::cout << "  computed T(1 AU, 1 L_sun) = " << tEarth << " K\n";
    check(luminosities_valid(onlyS1), "non-negative finite luminosities are valid");
    check(std::fabs(tEarth - earthT) < 1e-12 * earthT && tEarth > 278.0 && tEarth < 279.0,
          "1 L_sun at 1 AU gives the standard blackbody value ~278.3 K");

    // Superposition: total T^4 is the sum of every star's individual T_i^4,
    // and the formula equals sum_i L_i / (16 pi sigma r_i^2) in kelvin^4.
    const DefaultSystem sys = make_default_system();
    const ThreeLuminosities lum = {{1.0, 2.0, 0.5}};
    const double combined = planet_temperature(sys.state, lum);
    double fourthPowerSum = 0.0;
    double expectedFourth = 0.0;
    for (int i = 0; i < STAR_COUNT; ++i) {
        ThreeLuminosities single = {{0.0, 0.0, 0.0}};
        single[i] = lum[i];
        const double ti = planet_temperature(sys.state, single);
        fourthPowerSum += ti * ti * ti * ti;
        const Vec3 d = sys.state.body[i].r - sys.state.body[3].r;
        const double r = d.length() * AU_SI;
        expectedFourth += lum[i] * SOLAR_LUMINOSITY_SI / (16.0 * pi * STEFAN_BOLTZMANN_SI * r * r);
    }
    std::cout << "  default state, (L1,L2,L3)=(1,2,0.5): T = " << combined << " K\n";
    check(std::fabs(std::pow(fourthPowerSum, 0.25) - combined) < 1e-12 * combined,
          "three-star temperature is the fourth-root superposition of all three contributions");
    check(std::fabs(std::pow(expectedFourth, 0.25) - combined) < 1e-12 * combined,
          "temperature satisfies sum(L_i*pi/(4*pi*r_i^2)) = 4*pi*sigma*T^4 in SI units");
    check(combined > 300.0 && combined < 1000.0, "default configuration has a physically sensible finite temperature");

    // ------------------------------------------------------------------
    // 1. Scaling laws and non-negativity.
    // ------------------------------------------------------------------
    std::cout << "\n[1] scaling laws, zero luminosity and coincident sources\n";
    {
        const ThreeLuminosities allOne = {{1.0, 1.0, 1.0}};
        const ThreeLuminosities allTwo = {{2.0, 2.0, 2.0}};
        const double t1 = planet_temperature(sys.state, allOne);
        const double t2 = planet_temperature(sys.state, allTwo);
        check(thermal::default_luminosities() == allOne, "built-in default luminosity is 1 L_sun for each star");
        check(std::fabs(t2 / t1 - std::pow(2.0, 0.25)) < 1e-12,
              "doubling all luminosities multiplies temperature by 2^(1/4)");
        ThreeBodyState far = sys.state;
        for (int i = 0; i < STAR_COUNT; ++i) far.body[i].r = far.body[3].r + (far.body[i].r - far.body[3].r) * 2.0;
        const double tFar = planet_temperature(far, allOne);
        check(std::fabs(tFar / t1 - std::pow(0.5, 0.5)) < 1e-12,
              "doubling all star-Planet distances divides temperature by sqrt(2) (inverse-square flux)");
        const ThreeLuminosities allDark = {{0.0, 0.0, 0.0}};
        check(planet_temperature(sys.state, allDark) == 0.0, "zero luminosity from every star gives 0 K");
        ThreeLuminosities bad = allOne;
        bad[1] = -0.1;
        check(!luminosities_valid(bad) && std::isnan(planet_temperature(sys.state, bad)),
              "negative luminosity is rejected; no negative temperatures are produced");
        bad[1] = std::numeric_limits<double>::quiet_NaN();
        check(!luminosities_valid(bad), "non-finite luminosity is rejected");
    }
    {
        ThreeBodyState co = sys.state;
        co.body[1].r = co.body[3].r; // Planet exactly at the centre of S2
        const ThreeLuminosities darkAtPlanet = {{1.0, 0.0, 1.0}};
        const ThreeLuminosities brightAtPlanet = {{1.0, 1.0, 0.0}};
        const double darkT = planet_temperature(co, darkAtPlanet);
        const double brightT = planet_temperature(co, brightAtPlanet);
        std::cout << "  coincident dark S2 at Planet -> " << darkT << " K; positive-luminosity S2 -> " << brightT << " K\n";
        check(std::isfinite(darkT) && darkT > 0.0, "a zero-luminosity star at the Planet adds no 0/0 singularity");
        check(std::isinf(brightT) && brightT > 0.0, "a positive-luminosity point star at the Planet gives +infinity, not NaN");
    }
    {
        const double eps = softening_length(1e-7, sys.masses);
        const double eBefore = energy_com(sys.state, sys.masses, eps);
        const ThreeLuminosities changed = {{10.0, 0.2, 3.0}};
        const double tChanged = planet_temperature(sys.state, changed);
        const double eAfter = energy_com(sys.state, sys.masses, eps);
        check(std::isfinite(tChanged) && tChanged > 0.0, "arbitrary non-negative luminosities produce a finite temperature");
        check(eAfter == eBefore, "luminosity is used only thermally and does not change gravitational energy");
    }

    std::cout << "\n[2] empirical radii, surface temperatures and Planck blackbody colours\n";
    check(std::fabs(stellar_radius_si(1.0) - SUN_RADIUS_SI) < 1e-6 &&
          std::fabs(SUN_RADIUS_SI - 6.96134e8) < 1e-3,
          "solar radius is exactly the requested 696134 km = 6.96134e8 m");
    const double rHalf = stellar_radius_si(0.5) / SUN_RADIUS_SI;
    check(std::fabs(rHalf - std::pow(0.5, 0.8)) < 1e-14 && rHalf < 1.0,
          "R/R_sun = (M/M_sun)^0.8 for a solar-mass star and a 0.5 solar-mass star");
    const double tSun = stellar_surface_temperature(1.0, 1.0);
    const double tHalf = stellar_surface_temperature(0.5, 1.0);
    std::cout << "  T_surface(M=1,L=1) = " << tSun << " K, T_surface(M=0.5,L=1) = " << tHalf << " K\n";
    const double radius1 = stellar_radius_si(1.0);
    const double expectedSunT = std::pow(SOLAR_LUMINOSITY_SI / (4.0 * pi * radius1 * radius1 * STEFAN_BOLTZMANN_SI), 0.25);
    check(std::fabs(tSun - expectedSunT) < 1e-12 * tSun && tSun > 5700.0 && tSun < 5800.0,
          "1 M_sun and 1 L_sun from R=Rsun gives a solar-like surface temperature near 5770 K");
    const double tDoubleL = stellar_surface_temperature(1.0, 2.0);
    const double tDoubleM = stellar_surface_temperature(2.0, 1.0);
    check(std::fabs(tDoubleL / tSun - std::pow(2.0, 0.25)) < 1e-12,
          "at fixed radius, L=4*pi*R^2*sigma*T^4 makes T scale as L^(1/4)");
    check(std::fabs(tDoubleM / tSun - std::pow(2.0, -0.4)) < 1e-12,
          "with R proportional to M^0.8 and fixed L, surface temperature scales as M^(-0.4)");
    check(stellar_surface_temperature(1.0, 0.0) == 0.0 && std::isnan(stellar_surface_temperature(-1.0, 1.0)),
          "zero luminosity gives 0 K and invalid mass/luminosity gives NaN");
    {
        struct NamedColor { const char* name; Rgb c; };
        const NamedColor palette[] = {
            {"1500K", blackbody_srgb(1500.0)}, {"3000K", blackbody_srgb(3000.0)},
            {"5772K", blackbody_srgb(tSun)}, {"7600K", blackbody_srgb(tHalf)},
            {"12000K", blackbody_srgb(12000.0)},
            {"S1 default", star_color(0.5, 1.0)}, {"S2 default", star_color(1.0, 1.0)},
            {"S3 default", star_color(0.5, 1.0)}
        };
        for (const auto& item : palette) {
            std::cout << "  color " << item.name << " = (" << item.c.r << ", " << item.c.g << ", " << item.c.b << ")\n";
            check(item.c.r >= 0.0 && item.c.r <= 1.0 && item.c.g >= 0.0 && item.c.g <= 1.0 && item.c.b >= 0.0 && item.c.b <= 1.0 &&
                  std::max(item.c.r, std::max(item.c.g, item.c.b)) > 0.999999,
                  "Planck-integrated colour is valid normalized sRGB");
        }
        const Rgb cool = blackbody_srgb(3000.0), hot = blackbody_srgb(12000.0);
        check(cool.r > cool.g && cool.g > cool.b, "cool blackbody is red/orange (R>G>B)");
        check(hot.b > hot.r && hot.g > hot.r, "hot blackbody is blue-white (B>R)");
        const Rgb s2 = star_color(1.0, 1.0);
        check(s2.r > s2.b && s2.b > 0.7 && s2.g > 0.8, "Sun-like 5770 K star is warm white rather than saturated yellow");
        const Rgb c1 = star_color(0.5, 1.0), c1Again = star_color(0.5, 1.0), c2 = star_color(0.5, 2.0);
        check(c1.r == c1Again.r && c1.g == c1Again.g && c1.b == c1Again.b &&
              c2.r / c2.b < c1.r / c1.b,
              "a given (M,L) pair is deterministic; higher luminosity/temperature shifts the colour bluer");
        const Rgb dark = star_color(1.0, 0.0);
        check(dark.r == 0.0 && dark.g == 0.0 && dark.b == 0.0, "a zero-luminosity star emits no visible blackbody colour");
        for (double T = 1000.0; T <= 40000.0; T *= 2.0) {
            const Rgb c = blackbody_srgb(T);
            check(std::isfinite(c.r) && std::isfinite(c.g) && std::isfinite(c.b), "blackbody colour is finite over a wide temperature range");
        }
    }

    if (g_failures == 0) {
        std::cout << "\nALL THERMAL TESTS PASSED\n";
        return 0;
    }
    std::cout << "\n" << g_failures << " TEST(S) FAILED\n";
    return 1;
}
