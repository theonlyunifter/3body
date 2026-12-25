#ifndef CONSTCAL_H
#define CONSTCAL_H

#include <cmath>
#include <cstddef>
#include <ostream>

// ---------------------------------------------------------------------------
//  Units used by the simulation
//  length: AU, time: year, mass: solar mass
// ---------------------------------------------------------------------------
const double G_SI = 6.6743e-11, c_SI = 2.99792458e+8,
             h_SI = 6.62607015e-34, hbar_SI = 1.054571817e-34;
const double YEAR_SI = 3.1556952e+7, MASS_SUN_SI = 1.98892e+30,
             MASS_EARTH_SI = 5.97237e+24, AU_SI = 1.495978707e+11,
             ly_SI = 9.4607304725808e+15, pc_SI = 3.08567758149137e+16;
const double G = G_SI * YEAR_SI * YEAR_SI * MASS_SUN_SI / (AU_SI * AU_SI * AU_SI);
const double SOLAR_LUMINOSITY_SI = 3.828e26;            // W, IAU nominal L_sun
const double STEFAN_BOLTZMANN_SI = 5.670374419e-8;        // W m^-2 K^-4
const double BOLTZMANN_SI = 1.380649e-23;                 // J K^-1, exact SI
const double SUN_RADIUS_KM = 696134.0;                    // adopted solar radius
const double SUN_RADIUS_SI = SUN_RADIUS_KM * 1000.0;      // m
const double MASS_EARTH = MASS_EARTH_SI / MASS_SUN_SI;
const double ly = ly_SI / AU_SI, pc = pc_SI / AU_SI;
const double kpc = pc * 1e3, Mpc = pc * 1e6;

// ---------------------------------------------------------------------------
//  Small 3-D vector class (used for positions, velocities and accelerations)
// ---------------------------------------------------------------------------
class Vec3 {
public:
    double x, y, z;

    constexpr Vec3() noexcept : x(0.0), y(0.0), z(0.0) {}
    constexpr Vec3(double x_, double y_, double z_) noexcept : x(x_), y(y_), z(z_) {}
    explicit constexpr Vec3(double s) noexcept : x(s), y(s), z(s) {}

    constexpr double& operator[](std::size_t i) noexcept { return (i == 0) ? x : ((i == 1) ? y : z); }
    constexpr const double& operator[](std::size_t i) const noexcept { return (i == 0) ? x : ((i == 1) ? y : z); }

    double* data() noexcept { return &x; }
    const double* data() const noexcept { return &x; }

    Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(double s) noexcept { x *= s; y *= s; z *= s; return *this; }
    Vec3& operator/=(double s) noexcept { x /= s; y /= s; z /= s; return *this; }

    constexpr Vec3 operator-() const noexcept { return Vec3(-x, -y, -z); }
    constexpr Vec3 operator+() const noexcept { return *this; }

    constexpr Vec3 operator+(const Vec3& o) const noexcept { return Vec3(x + o.x, y + o.y, z + o.z); }
    constexpr Vec3 operator-(const Vec3& o) const noexcept { return Vec3(x - o.x, y - o.y, z - o.z); }
    constexpr Vec3 operator*(double s) const noexcept { return Vec3(x * s, y * s, z * s); }
    constexpr Vec3 operator/(double s) const noexcept { return Vec3(x / s, y / s, z / s); }
    constexpr Vec3 operator*(const Vec3& o) const noexcept { return Vec3(x * o.x, y * o.y, z * o.z); }
    constexpr Vec3 operator/(const Vec3& o) const noexcept { return Vec3(x / o.x, y / o.y, z / o.z); }

    constexpr double dot(const Vec3& o) const noexcept { return x * o.x + y * o.y + z * o.z; }
    constexpr Vec3 cross(const Vec3& o) const noexcept {
        return Vec3(y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x);
    }

    double length() const noexcept { return std::sqrt(length_squared()); }
    constexpr double length_squared() const noexcept { return x * x + y * y + z * z; }

    Vec3& normalize() noexcept {
        const double len = length();
        if (len != 0.0) {
            const double inv = 1.0 / len;
            x *= inv; y *= inv; z *= inv;
        }
        return *this;
    }
    Vec3 normalized() const noexcept {
        const double len = length();
        if (len == 0.0) return Vec3();
        const double inv = 1.0 / len;
        return Vec3(x * inv, y * inv, z * inv);
    }

    double distance(const Vec3& o) const noexcept { return (*this - o).length(); }
    constexpr double distance_squared(const Vec3& o) const noexcept { return (*this - o).length_squared(); }

    Vec3 reflected(const Vec3& n) const noexcept { return *this - n * (2.0 * dot(n)); }
    Vec3 projected(const Vec3& n) const noexcept { return n * dot(n); }
    Vec3 lerp(const Vec3& o, double t) const noexcept {
        return Vec3(x + (o.x - x) * t, y + (o.y - y) * t, z + (o.z - z) * t);
    }
    double angle(const Vec3& o) const noexcept {
        const double denom_sq = length_squared() * o.length_squared();
        if (denom_sq == 0.0) return 0.0;
        double c = dot(o) / std::sqrt(denom_sq);
        if (c < -1.0) c = -1.0;
        else if (c > 1.0) c = 1.0;
        return std::acos(c);
    }

    constexpr bool operator==(const Vec3& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
    constexpr bool operator!=(const Vec3& o) const noexcept { return !(*this == o); }
    bool approx_equal(const Vec3& o, double eps = 1e-9) const noexcept {
        return component_abs(x - o.x) <= eps && component_abs(y - o.y) <= eps && component_abs(z - o.z) <= eps;
    }

    constexpr Vec3 abs() const noexcept {
        return Vec3(component_abs(x), component_abs(y), component_abs(z));
    }
    constexpr Vec3 min(const Vec3& o) const noexcept {
        return Vec3(x < o.x ? x : o.x, y < o.y ? y : o.y, z < o.z ? z : o.z);
    }
    constexpr Vec3 max(const Vec3& o) const noexcept {
        return Vec3(x > o.x ? x : o.x, y > o.y ? y : o.y, z > o.z ? z : o.z);
    }
    Vec3 clamp(const Vec3& lo, const Vec3& hi) const noexcept {
        return min(hi).max(lo);
    }

    friend std::ostream& operator<<(std::ostream& os, const Vec3& v) {
        return os << '(' << v.x << ", " << v.y << ", " << v.z << ')';
    }

private:
    static constexpr double component_abs(double v) noexcept { return v < 0.0 ? -v : v; }
};

constexpr Vec3 operator*(double s, const Vec3& v) noexcept { return v * s; }

// ---------------------------------------------------------------------------
//  Gravity of a fixed central body
// ---------------------------------------------------------------------------
// Acceleration of a (unit test) planet at obj_pos caused by a central body of
// mass central_mass at central_pos:
//
//     a = G M (r_central - r_obj) / |r_central - r_obj|^3
//
// The original version divided by |dr| instead of |dr|^3 (and hence did not
// describe Keplerian gravity at all).  It is fixed here.
inline Vec3 gravitation_a(double central_mass, const Vec3& central_pos, const Vec3& obj_pos) {
    const Vec3 dr = central_pos - obj_pos;
    const double r2 = dr.length_squared();
    if (!(r2 > 0.0)) return Vec3();           // guard against the exact singularity
    const double inv_r = 1.0 / std::sqrt(r2);
    const double inv_r3 = inv_r / r2;          // 1 / r^3
    return dr * (G * central_mass * inv_r3);
}

// Convenience overload for the usual case of a central body fixed at the origin.
inline Vec3 central_gravity(double mu, const Vec3& r) {
    const double r2 = r.length_squared();
    if (!(r2 > 0.0)) return Vec3();
    const double inv_r = 1.0 / std::sqrt(r2);
    const double inv_r3 = inv_r / r2;
    return r * (-mu * inv_r3);
}

inline double potential_energy(double sun_mass, double obj_mass, const Vec3& sun_pos, const Vec3& obj_pos) {
    return -G * sun_mass * obj_mass / (sun_pos - obj_pos).length();
}

// Specific (per unit mass) orbital energy: E = |v|^2 / 2 - mu / |r|.
inline double specific_energy(const Vec3& r, const Vec3& v, double mu) {
    return 0.5 * v.length_squared() - mu / r.length();
}

#endif // CONSTCAL_H
