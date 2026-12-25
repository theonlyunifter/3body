#ifndef THERMAL_H
#define THERMAL_H

// ===========================================================================
//  Radiative equilibrium temperature of the massless Planet
//
//  Each star i has luminosity L_i in solar luminosities.  At the Planet's
//  instantaneous distance r_i from that star, the absorbed/emitted blackbody
//  balance used by the program is
//
//      sum_i (L_i * pi) / (4 pi r_i^2) = 4 pi sigma T^4.
//
//  With L_i converted to watts and r_i to metres, this gives
//
//      T = [ sum_i L_i / (16 pi sigma r_i^2) ]^(1/4)   kelvin.
//
//  The planet cross-section cancels (perfect absorption and emission, no
//  albedo or greenhouse), so no Planet mass or radius is needed.  Luminosity
//  affects only this temperature: it is not part of gravity, the Hamiltonian,
//  momentum, COM velocity, or the gravitational energy.
//
//  Radiation uses the true geometric star-Planet distance (no gravitational
//  softening).  A positive-luminosity star exactly at the Planet's position
//  therefore gives +infinity; all-zero luminosity gives 0 K.
// ===========================================================================

#include "threebody.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <limits>

using ThreeLuminosities = std::array<double, 3>;

namespace thermal {

inline ThreeLuminosities default_luminosities() noexcept {
    return ThreeLuminosities{{1.0, 1.0, 1.0}};
}

inline bool luminosities_valid(const ThreeLuminosities& values) noexcept {
    for (int i = 0; i < threebody::STAR_COUNT; ++i) {
        if (!(values[i] >= 0.0) || !std::isfinite(values[i])) return false;
    }
    return true;
}

// Empirical stellar radius R/R_sun = (M/M_sun)^0.8, using the adopted
// R_sun = 696134 km from constcal.h.  Returns metres.
inline double stellar_radius_si(double massSolar) noexcept {
    if (!(massSolar > 0.0) || !std::isfinite(massSolar)) return std::numeric_limits<double>::quiet_NaN();
    return SUN_RADIUS_SI * std::pow(massSolar, 0.8);
}

// Surface temperature from L = 4 pi R^2 sigma T^4.  L is in L_sun,
// mass in M_sun and the result is in kelvin (K).  L=0 gives T=0.
inline double stellar_surface_temperature(double massSolar, double luminositySolar) noexcept {
    if (!(massSolar > 0.0) || !std::isfinite(massSolar) ||
        !(luminositySolar > 0.0) || !std::isfinite(luminositySolar)) {
        if (massSolar > 0.0 && std::isfinite(massSolar) && luminositySolar == 0.0) return 0.0;
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double radius = stellar_radius_si(massSolar);
    const double luminosity = luminositySolar * SOLAR_LUMINOSITY_SI;
    const double area = 4.0 * symplectic::PI * radius * radius;
    return std::pow(luminosity / (area * STEFAN_BOLTZMANN_SI), 0.25);
}

// Display colour of a star derived from its Planck spectrum.  r,g,b are
// gamma-encoded sRGB in [0,1], with the largest linear channel normalised to
// one so a blackbody hue remains visible on the dark UI.  L=0 gives black.
struct Rgb {
    double r, g, b;
};

inline double cie_gaussian(double wavelengthNm, double centre, double sigmaLow, double sigmaHigh) noexcept {
    const double sigma = wavelengthNm < centre ? sigmaLow : sigmaHigh;
    const double d = (wavelengthNm - centre) / sigma;
    return std::exp(-0.5 * d * d);
}

// Analytic CIE 1931 2-degree colour matching functions (Wyman/Sloan/Shirley).
inline void cie_xyz(double wavelengthNm, double& x, double& y, double& z) noexcept {
    const double gx1 = cie_gaussian(wavelengthNm, 599.8, 37.9, 31.0);
    const double gx2 = cie_gaussian(wavelengthNm, 442.0, 16.0, 26.7);
    const double gx3 = cie_gaussian(wavelengthNm, 501.1, 20.4, 26.2);
    x = 1.056 * gx1 + 0.362 * gx2 - 0.065 * gx3;
    y = 0.821 * cie_gaussian(wavelengthNm, 568.8, 46.9, 40.5) +
        0.286 * cie_gaussian(wavelengthNm, 530.9, 16.3, 31.1);
    z = 1.217 * cie_gaussian(wavelengthNm, 437.0, 11.8, 36.0) +
        0.681 * cie_gaussian(wavelengthNm, 459.0, 26.0, 13.8);
}

// Planck spectral radiance integrated against the CIE 1931 colour matching
// functions over 380..780 nm (5 nm samples), converted to normalized sRGB.
// T in kelvin; no emitted visible light at T=0 gives black.
inline Rgb blackbody_srgb(double temperature) noexcept {
    if (!(temperature > 0.0) || !std::isfinite(temperature)) return Rgb{0.0, 0.0, 0.0};
    const int sampleCount = 81;
    double logRadiance[sampleCount];
    double maxLog = -std::numeric_limits<double>::infinity();
    const double hcOverK = h_SI * c_SI / BOLTZMANN_SI;
    for (int k = 0; k < sampleCount; ++k) {
        const double lambda = (380.0 + 5.0 * k) * 1.0e-9;
        const double x = hcOverK / (lambda * temperature);
        double logB;
        if (x > 700.0) {
            logB = -5.0 * std::log(lambda) - x;
        } else {
            const double em = std::expm1(x);
            if (em > 0.0) logB = -5.0 * std::log(lambda) - std::log(em);
            else logB = -4.0 * std::log(lambda) + std::log(temperature / hcOverK);
        }
        logRadiance[k] = logB;
        if (logB > maxLog) maxLog = logB;
    }
    double X = 0.0, Y = 0.0, Z = 0.0;
    for (int k = 0; k < sampleCount; ++k) {
        const double b = std::exp(logRadiance[k] - maxLog); // common constants cancel
        double xbar, ybar, zbar;
        cie_xyz(380.0 + 5.0 * k, xbar, ybar, zbar);
        X += b * xbar;
        Y += b * ybar;
        Z += b * zbar;
    }
    // CIE XYZ -> linear sRGB (D65).
    double r = 3.2404544 * X - 1.5371385 * Y - 0.4985314 * Z;
    double g = -0.9692661 * X + 1.8760108 * Y + 0.0415560 * Z;
    double b = 0.0556439 * X - 0.2040259 * Y + 1.0572252 * Z;
    r = std::max(0.0, r);
    g = std::max(0.0, g);
    b = std::max(0.0, b);
    const double peak = std::max(r, std::max(g, b));
    if (!(peak > 0.0)) return Rgb{0.0, 0.0, 0.0};
    r /= peak; g /= peak; b /= peak;
    const auto encode = [](double value) {
        return value <= 0.0031308 ? 12.92 * value : 1.055 * std::pow(value, 1.0 / 2.4) - 0.055;
    };
    return Rgb{encode(r), encode(g), encode(b)};
}

// Star colour for one (mass, luminosity) pair: radius -> surface temperature
// from the two requested relations, then the Planck blackbody spectrum -> RGB.
inline Rgb star_color(double massSolar, double luminositySolar) noexcept {
    return blackbody_srgb(stellar_surface_temperature(massSolar, luminositySolar));
}

// Instantaneous blackbody equilibrium temperature of Planet in kelvin.
// Luminosity order is Star 1, Star 2, Star 3 and each value is in L_sun.
inline double planet_temperature(const ThreeBodyState& s, const ThreeLuminosities& luminosity) noexcept {
    if (!luminosities_valid(luminosity)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double heating = 0.0;
    for (int i = 0; i < threebody::STAR_COUNT; ++i) {
        if (luminosity[i] == 0.0) continue;
        const double distanceAU = (s.body[i].r - s.body[threebody::PLANET_INDEX].r).length();
        const double distance = distanceAU * AU_SI;
        const double r2 = distance * distance;
        if (!(r2 > 0.0)) {
            if (luminosity[i] > 0.0) return std::numeric_limits<double>::infinity();
            continue;
        }
        const double L = luminosity[i] * SOLAR_LUMINOSITY_SI;
        heating += L * symplectic::PI / (4.0 * symplectic::PI * r2);
    }
    if (!(heating > 0.0)) return 0.0;
    const double temperature4 = heating / (4.0 * symplectic::PI * STEFAN_BOLTZMANN_SI);
    return std::pow(temperature4, 0.25);
}

} // namespace thermal

#endif // THERMAL_H
