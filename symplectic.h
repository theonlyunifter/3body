#ifndef SYMPLECTIC_H
#define SYMPLECTIC_H

// ===========================================================================
//  4th-order symplectic integrator (Yoshida 1990)
//
//  For a fixed central body the Hamiltonian of a unit-mass planet is
//
//      H(r, p) = |p|^2 / 2 - mu / |r|,        mu = G * M_central,
//
//  with p = v.  The equations of motion are
//
//      dr/dt = p,       dp/dt = -mu r / |r|^3 .
//
//  The building block is the symmetric (time reversible) leapfrog / Störmer-
//  Verlet step (kick - drift - kick)
//
//      S2(h) = K(h/2) D(h) K(h/2).
//
//  Yoshida's 4th-order composition is
//
//      S4(h) = S2(w1 h) S2(w0 h) S2(w1 h),
//      w1 = 1 / (2 - 2^(1/3)),   w0 = -2^(1/3) / (2 - 2^(1/3)).
//
//  Because S2 is symmetric and symplectic, S4 is symmetric, symplectic and of
//  order 4 (its local error is O(h^5)).  Adjacent kicks of the three S2 steps
//  are merged, so one S4 step costs only 4 force evaluations:
//
//      K(c1 h) D(w1 h) K(c2 h) D(w0 h) K(c2 h) D(w1 h) K(c1 h)
//      c1 = w1 / 2,  c2 = (w1 + w0) / 2.
//
//  This file is independent of SFML so that it can also be used by the
//  head-less tests in tests/.
// ===========================================================================

#include "constcal.h"

struct OrbitState {
    Vec3 r;   // position  [AU]
    Vec3 v;   // velocity  [AU / yr]  (p = v for a unit-mass test planet)

    OrbitState() = default;
    OrbitState(const Vec3& position, const Vec3& velocity) : r(position), v(velocity) {}
};

namespace symplectic {

constexpr double PI = 3.14159265358979323846;

// 2^(1/3), written out so that the coefficients are usable in constexpr code.
constexpr double CBRT2 = 1.25992104989487316476712972619298;

// Yoshida's sub-step coefficients.
constexpr double W1 = 1.0 / (2.0 - CBRT2);            //  1.3512071919596578
constexpr double W0 = -CBRT2 / (2.0 - CBRT2);         // -1.7024143839193156

// Merged kick coefficients (see derivation above).
constexpr double C1 = 0.5 * W1;                       //  0.6756035959798289
constexpr double C2 = 0.5 * (W1 + W0);                // -0.1756035959798289

// ---------------------------------------------------------------------------
//  Elementary symplectic maps.  K: velocity kick, D: position drift.
// ---------------------------------------------------------------------------
inline void kick(OrbitState& s, double h, const Vec3& acceleration) noexcept {
    s.v += acceleration * h;
}

inline void drift(OrbitState& s, double h) noexcept {
    s.r += s.v * h;
}

// One 4th-order Yoshida step with a user supplied acceleration function.
template <typename Accel>
inline void yoshida4_step(OrbitState& s, double dt, Accel&& accel) {
    kick(s, C1 * dt, accel(s.r));
    drift(s, W1 * dt);
    kick(s, C2 * dt, accel(s.r));
    drift(s, W0 * dt);
    kick(s, C2 * dt, accel(s.r));
    drift(s, W1 * dt);
    kick(s, C1 * dt, accel(s.r));
}

// Convenience overload: fixed central body at the origin, mu = G M.
inline void yoshida4_step(OrbitState& s, double dt, double mu) {
    yoshida4_step(s, dt, [mu](const Vec3& r) { return central_gravity(mu, r); });
}

} // namespace symplectic

#endif // SYMPLECTIC_H
