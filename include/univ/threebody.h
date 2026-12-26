#ifndef THREEBODY_H
#define THREEBODY_H

// ===========================================================================
//  Three massive stars with mutually softened gravity + one massless tracer
//
//      body[0] = Star 1 (S1),  body[1] = Star 2 (S2),  body[2] = Star 3 (S3)
//      body[3] = Planet (P),   a test particle with no mass and no back-reaction
//
//  The three-star Hamiltonian is
//
//      H = sum_i |p_i|^2 / (2 m_i) + U,
//      U = -G sum_{i<j} m_i m_j / sqrt(|r_i-r_j|^2 + epsilon^2),
//      p_i = m_i v_i.
//
//  Planet feels the sum of the three star fields but contributes neither to
//  any star's acceleration, nor to the centre-of-mass momentum, nor to U.
//  Its equation of motion is
//
//      dv_P/dt = sum_i G m_i (r_i - r_P) / (|r_i - r_P|^2 + epsilon^2)^(3/2).
//
//  In addition, a weak "gravitational cage" acts on Planet only: whenever
//  |r_P| > 10 AU it adds an acceleration toward the origin of magnitude
//  50 (|r_P| - 10)^3 AU/yr^2.  Stars never feel this term.
//
//  Plummer softening with one positive length epsilon replaces every 1/r^2
//  force by r/(r^2+epsilon^2)^(3/2).  It is finite at coincidence (zero
//  acceleration there) and is the exact negative gradient of the softened U.
//  The softening length is tied to the time step:
//
//      epsilon = SOFTENING_ETA * cbrt(G * (m1+m2+m3) * dt^2).
//
//  It is the free-fall length scale of a step dt for the total stellar mass,
//  so a larger dt uses a larger core and the peak core frequency stays
//  resolved (omega_core * dt <= SOFTENING_ETA^(-3/2)).  For a fixed dt,
//  epsilon is fixed, every kick uses the same softened kernel, and the
//  three-star Yoshida map is symplectic for this softened Hamiltonian.
//
//  The 4th-order Yoshida composition is used for the complete extended
//  system.  Every star-to-star kick is a pair of equal and opposite impulses;
//  Planet receives a kick from the current star positions only.  Thus the
//  three massive bodies have a symplectic integrator and Planet follows the
//  same fourth-order kick-drift-kick stages without perturbing the stars.
//
//  Energy is the total COM-frame energy of the three massive stars:
//
//      V_cm = (m1 v1 + m2 v2 + m3 v3) / (m1 + m2 + m3)
//      E    = sum_i 1/2 m_i |v_i - V_cm|^2 + U(epsilon).
//
//  Planet has no mass and is not part of E or of the zero-momentum gate.
// ===========================================================================

#include "symplectic.h"

#include <array>
#include <cmath>
#include <limits>

struct ThreeBodyState {
    // 0..2: Star 1..3, 3: massless Planet.
    std::array<OrbitState, 4> body;
};

using ThreeMasses = std::array<double, 3>;

namespace threebody {

constexpr int STAR_COUNT = 3;
constexpr int PLANET_INDEX = 3;
constexpr double COM_ZERO_REL_TOL = 1e-9;
constexpr double SOFTENING_ETA = 2.0;
constexpr double DAMP_RADIUS_AU = 10.0;
constexpr double DAMP_STRENGTH = 0.04;
constexpr double CAGE_RADIUS_AU = 40.0;
constexpr double CAGE_STRENGTH = 50.0;
constexpr double DAMP_RADIUS_AU4 = DAMP_RADIUS_AU*DAMP_RADIUS_AU*DAMP_RADIUS_AU*DAMP_RADIUS_AU;

// Step-adaptive Plummer softening length (AU).  dt is in years.  Using dt^2
// makes the length independent of the forward/backward sign of dt.
inline double softening_length(double dt, const ThreeMasses& m) noexcept {
    const double mt = m[0] + m[1] + m[2];
    if (!std::isfinite(mt) || !(mt > 0.0) || !std::isfinite(dt)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (dt == 0.0) return 0.0;
    return SOFTENING_ETA * std::cbrt(G * mt * dt * dt);
}

inline bool masses_valid(const ThreeMasses& m) noexcept {
    double mt = 0.0;
    for (int i = 0; i < STAR_COUNT; ++i) {
        if (!(m[i] > 0.0) || !std::isfinite(m[i])) return false;
        mt += m[i];
    }
    return std::isfinite(mt) && mt > 0.0;
}

inline Vec3 total_momentum(const ThreeBodyState& s, const ThreeMasses& m) noexcept {
    Vec3 p;
    for (int i = 0; i < STAR_COUNT; ++i) p += s.body[i].v * m[i];
    return p;
}

inline Vec3 center_of_mass_velocity(const ThreeBodyState& s, const ThreeMasses& m) noexcept {
    const double mt = m[0] + m[1] + m[2];
    return total_momentum(s, m) / mt;
}

inline Vec3 center_of_mass_position(const ThreeBodyState& s, const ThreeMasses& m) noexcept {
    Vec3 r;
    for (int i = 0; i < STAR_COUNT; ++i) r += s.body[i].r * m[i];
    return r / (m[0] + m[1] + m[2]);
}

// Zero centre-of-mass velocity is a condition on the three massive stars.
// Planet has no mass and cannot contribute momentum.  The scale-free relative
// threshold absorbs round-off left by the automatic tools and by the finite
// number of decimal digits displayed in the velocity input boxes.
inline bool has_zero_com_velocity(const ThreeBodyState& s, const ThreeMasses& m) noexcept {
    if (!masses_valid(m)) return false;
    const double mt = m[0] + m[1] + m[2];
    for (int i = 0; i < STAR_COUNT; ++i) {
        const Vec3& v = s.body[i].v;
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) return false;
    }
    double weightedSpeed = 0.0;
    for (int i = 0; i < STAR_COUNT; ++i) weightedSpeed += m[i] * s.body[i].v.length();
    const double scale = weightedSpeed / mt;
    if (!(scale > 0.0)) return true;
    const Vec3 p = total_momentum(s, m);
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
    return p.length() <= COM_ZERO_REL_TOL * mt * scale;
}

// Total kinetic energy of the three stars as seen from their common COM
// frame.  Planet does not enter: it has no mass.
inline double kinetic_energy_com(const ThreeBodyState& s, const ThreeMasses& m) noexcept {
    const Vec3 vcm = center_of_mass_velocity(s, m);
    double kinetic = 0.0;
    for (int i = 0; i < STAR_COUNT; ++i) {
        kinetic += 0.5 * m[i] * (s.body[i].v - vcm).length_squared();
    }
    return kinetic;
}

// Sum of the three pairwise Plummer-softened mutual potentials of the massive
// stars.  epsilon is the length returned by softening_length(dt, m).
inline double potential_energy(const ThreeBodyState& s, const ThreeMasses& m, double epsilon) noexcept {
    double potential = 0.0;
    const double epsilon2 = epsilon * epsilon;
    for (int i = 0; i < STAR_COUNT; ++i) {
        for (int j = i + 1; j < STAR_COUNT; ++j) {
            const double r2 = (s.body[i].r - s.body[j].r).length_squared();
            potential -= G * m[i] * m[j] / std::sqrt(r2 + epsilon2);
        }
    }
    return potential;
}

inline double energy_com(const ThreeBodyState& s, const ThreeMasses& m, double epsilon) noexcept {
    return kinetic_energy_com(s, m) + potential_energy(s, m, epsilon);
}

inline bool is_finite_state(const ThreeBodyState& s) noexcept {
    for (int b = 0; b < 4; ++b) {
        const OrbitState& body = s.body[b];
        if (!std::isfinite(body.r.x) || !std::isfinite(body.r.y) || !std::isfinite(body.r.z) ||
            !std::isfinite(body.v.x) || !std::isfinite(body.v.y) || !std::isfinite(body.v.z)) {
            return false;
        }
    }
    return true;
}

// Smallest distance among all six pairs (three star-star pairs and three
// star-planet pairs).  Returns zero for non-finite coordinates so callers can
// reject such a state with the same separation check.
inline double minimum_separation(const ThreeBodyState& s) noexcept {
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            const double d = (s.body[i].r - s.body[j].r).length();
            if (!std::isfinite(d)) return 0.0;
            if (d < best) best = d;
        }
    }
    return best;
}

// Additional acceleration that confines Planet only.  For r=|r_P|>10 AU it
// points toward the origin with magnitude 50*(r-10)^3 AU/yr^2; it is exactly
// zero at and inside 10 AU.  Its potential outside the cage is 12.5*(r-10)^4.
inline Vec3 additional_acceleration(const Vec3& planetPosition,const Vec3& planetVelocity) noexcept {
    const double r2 = planetPosition.length_squared();
    if (!std::isfinite(r2) || r2 <= DAMP_RADIUS_AU * DAMP_RADIUS_AU) return Vec3();
    if (r2 <= CAGE_RADIUS_AU * CAGE_RADIUS_AU) return -DAMP_STRENGTH*(r2*r2/DAMP_RADIUS_AU4)*planetVelocity;
    const double r = std::sqrt(r2);
    if (!(r > CAGE_RADIUS_AU)) return Vec3();
    const double excess = r - CAGE_RADIUS_AU;
    const double magnitude = CAGE_STRENGTH * excess * excess * excess;
    return planetPosition * (-magnitude / r);
}
// Acceleration of the massless test particle from all three softened star
// fields plus the origin-centred cage.  There is no term from Planet back on
// any star.
inline Vec3 planet_acceleration(const ThreeBodyState& s, const ThreeMasses& m, double epsilon) noexcept {
    Vec3 acceleration;
    const double epsilon2 = epsilon * epsilon;
    for (int i = 0; i < STAR_COUNT; ++i) {
        const Vec3 d = s.body[i].r - s.body[PLANET_INDEX].r;
        const double r2 = d.length_squared();
        const double softR2 = r2 + epsilon2;
        if (!(softR2 > 0.0)) continue;
        acceleration += d * (G * m[i] / (softR2 * std::sqrt(softR2)));
    }
    return acceleration + additional_acceleration(s.body[PLANET_INDEX].r,s.body[PLANET_INDEX].v);
}

// ---------------------------------------------------------------------------
//  Elementary maps for the three massive stars plus the test particle.
// ---------------------------------------------------------------------------
inline void drift(ThreeBodyState& s, double h) noexcept {
    for (int b = 0; b < 4; ++b) s.body[b].r += s.body[b].v * h;
}

inline void kick(ThreeBodyState& s, double h, const ThreeMasses& m, double epsilon) noexcept {
    const double epsilon2 = epsilon * epsilon;
    for (int i = 0; i < STAR_COUNT; ++i) {
        for (int j = i + 1; j < STAR_COUNT; ++j) {
            const Vec3 d = s.body[j].r - s.body[i].r;
            const double r2 = d.length_squared();
            const double softR2 = r2 + epsilon2;
            if (!(softR2 > 0.0)) continue;
            const double inv_r3 = 1.0 / (softR2 * std::sqrt(softR2));
            const Vec3 impulse = d * (h * G * m[i] * m[j] * inv_r3);
            s.body[i].v += impulse / m[i];
            s.body[j].v -= impulse / m[j];
        }
    }
    // Planet's kick uses the current star positions; it never kicks a star.
    s.body[PLANET_INDEX].v += planet_acceleration(s, m, epsilon) * h;
}

inline void yoshida4_step(ThreeBodyState& s, double dt, const ThreeMasses& m) noexcept {
    const double epsilon = softening_length(dt, m);
    kick(s, symplectic::C1 * dt, m, epsilon);
    drift(s, symplectic::W1 * dt);
    kick(s, symplectic::C2 * dt, m, epsilon);
    drift(s, symplectic::W0 * dt);
    kick(s, symplectic::C2 * dt, m, epsilon);
    drift(s, symplectic::W1 * dt);
    kick(s, symplectic::C1 * dt, m, epsilon);
}

// ---------------------------------------------------------------------------
//  Sidebar velocity tools.
// ---------------------------------------------------------------------------

// Set Star i (0=S1, 1=S2, 2=S3) from the other two stars so that
// m1 v1 + m2 v2 + m3 v3 = 0.  The other stars and Planet stay untouched.
inline void adjust_velocity_for_zero_com(ThreeBodyState& s, const ThreeMasses& m, int starIndex) noexcept {
    if (starIndex < 0 || starIndex >= STAR_COUNT || !(m[starIndex] > 0.0)) return;
    Vec3 otherMomentum;
    for (int j = 0; j < STAR_COUNT; ++j) {
        if (j != starIndex) otherMomentum += s.body[j].v * m[j];
    }
    s.body[starIndex].v = otherMomentum * (-1.0 / m[starIndex]);
}

// Planet is massless, so its velocity cannot change the stellar COM.  Its
// adjustment places it at rest relative to that COM: v_P = V_cm(stars).
// This changes only Planet's velocity and makes its motion purely relative to
// the massive system's centre-of-mass frame.
inline void adjust_planet_velocity_to_com_frame(ThreeBodyState& s, const ThreeMasses& m) noexcept {
    s.body[PLANET_INDEX].v = center_of_mass_velocity(s, m);
}

// Give all FOUR bodies the same additive velocity shift -V_cm(stars).
// Three-star total momentum becomes zero; every relative velocity, including
// planet-minus-star velocities, is unchanged.
inline void shift_velocities_to_zero_com(ThreeBodyState& s, const ThreeMasses& m) noexcept {
    const Vec3 shift = center_of_mass_velocity(s, m);
    for (int b = 0; b < 4; ++b) s.body[b].v -= shift;
}

// ---------------------------------------------------------------------------
//  Built-in hierarchical configuration (used by the GUI defaults and tests).
//  Inner S1/S2 binary keeps the previous default relative orbit; distant S3
//  circles the inner binary's COM; Planet is a light test orbit around S3.
//  All velocities are built in the full COM frame (V_cm of the stars = 0).
// ---------------------------------------------------------------------------
struct DefaultSystem {
    ThreeMasses masses;
    ThreeBodyState state;
};

inline DefaultSystem make_default_system() noexcept {
    DefaultSystem result;
    ThreeMasses& m = result.masses;
    m = {{0.5, 1.0, 0.5}}; // S1, S2, S3 in solar masses
    ThreeBodyState& s = result.state;

    const double m12 = m[0] + m[1];
    const double mt = m12 + m[2];

    // Inner binary: r1-r2 and v1-v2 retain the original default pair.
    const Vec3 innerR(0.80, 0.50, 0.30);
    const Vec3 innerV(-2.60, 5.30, -1.90);
    s.body[0] = OrbitState(innerR * (m[1] / m12), innerV * (m[1] / m12));
    s.body[1] = OrbitState(innerR * (-m[0] / m12), innerV * (-m[0] / m12));

    // Outer S3 orbit around the inner binary's COM.  The extra z component
    // and the tilted orbital normal make all three projections non-degenerate.
    const Vec3 outerR(2.20, 1.70, 0.55);
    const double outerLength = outerR.length();
    const double omegaOuter = std::sqrt(G * mt / (outerLength * outerLength * outerLength));
    const Vec3 outerHint(0.30, 0.60, 1.00);
    Vec3 outerNormal = outerHint - outerR * (outerHint.dot(outerR) / outerR.length_squared());
    outerNormal.normalize();
    const Vec3 outerV = outerNormal.cross(outerR) * omegaOuter;
    const Vec3 binaryR = outerR * (-m[2] / mt);
    const Vec3 binaryV = outerV * (-m[2] / mt);
    s.body[0] = OrbitState(s.body[0].r + binaryR, s.body[0].v + binaryV);
    s.body[1] = OrbitState(s.body[1].r + binaryR, s.body[1].v + binaryV);
    s.body[2] = OrbitState(outerR * (m12 / mt), outerV * (m12 / mt));

    // Planet: a prograde test orbit around S3, coplanar with S3's outer orbit.
    // Staying close to S3's orbital plane avoids a polar Kozai resonance; the
    // 0.3 AU radius is small compared with S3's Hill radius for this binary.
    const Vec3 planetSeed(0.24, 0.18, 0.0);
    Vec3 planetR = planetSeed - outerNormal * planetSeed.dot(outerNormal);
    planetR = planetR.normalized() * 0.30;
    const double planetLength = planetR.length();
    const double omegaPlanet = std::sqrt(G * m[2] / (planetLength * planetLength * planetLength));
    const Vec3 planetV = outerNormal.cross(planetR) * omegaPlanet;
    s.body[PLANET_INDEX] = OrbitState(s.body[2].r + planetR, s.body[2].v + planetV);

    return result;
}

} // namespace threebody

#endif // THREEBODY_H
