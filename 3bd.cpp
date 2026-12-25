// ===========================================================================
//  3-D three-star + test-planet viewer
//
//  Star 1, Star 2 and Star 3 are three massive bodies moving under their
//  mutual Plummer-softened gravity (length tied to dt and total mass).
//  Planet is a massless test particle: it feels all three star fields but
//  exerts no gravitational force and has no mass, momentum or energy term.
//  The 4th-order symplectic Yoshida composition is in threebody.h.  Per-star
//  luminosity inputs give Planet's radiative-equilibrium temperature (thermal.h).
//
//  Window layout
//    left sidebar  : live measurements only (time, energy, Planet temperature,
//                    r and v of all four bodies)
//    centre        : ONE orthographic view, switchable between XY, XZ and YZ
//    right sidebar : three stellar masses/luminosities, initial conditions of
//                    all four bodies, velocity tools, views, integration/export
//
//  While running normally the program keeps only the current state (r, v, t,
//  energy0) -- no trail and no time-series are accumulated.  CSV recording is
//  opt-in: press "Export" to enter export state, rows are collected for the
//  steps of one frame and written in one batch at the end of that frame.
// ===========================================================================

#include <SFML/Graphics.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "univ/3bdgraph.h"
#include "univ/constcal.h"
#include "univ/symplectic.h"
#include "univ/threebody.h"
#include "univ/thermal.h"
#include "univ/initial_data.h"

namespace {

// ---------------------------------------------------------------------------
//  Window layout
// ---------------------------------------------------------------------------
const unsigned int WIN_W = 1852, WIN_H = 1000;
const float LEFT_W = 300.0f, RIGHT_W = 520.0f, RIGHT_X = 1332.0f;
const float VIEW_X = 316.0f, VIEW_Y = 0.0f, VIEW_W = 1000.0f, VIEW_H = 1000.0f;

// ---------------------------------------------------------------------------
//  Numerical settings.  The built-in hierarchical four-body state and the
//  three stellar masses live in include/univ/threebody.h (make_default_system).
// ---------------------------------------------------------------------------
// dt values in years (ascending).  Default: 2e-3 yr.
const double DT_VALUES[] = {
    1.000e-8, 1.585e-8, 2.512e-8, 3.981e-8, 6.310e-8, 1.000e-7, 1.585e-7, 2.512e-7, 3.981e-7, 6.310e-7, 1.000e-6, 1.585e-6, 2.512e-6, 3.981e-6, 6.310e-6, 
	1.000e-5, 1.585e-5, 2.512e-5, 3.981e-5, 6.310e-5, 1.000e-4, 1.585e-4, 2.512e-4, 3.981e-4, 6.310e-4, 1.000e-3, 1.585e-3, 2.512e-3, 3.981e-3, 6.310e-3, 
	1.000e-2, 1.585e-2, 2.512e-2, 3.981e-2, 6.310e-2, 1.000e-1
};
const int DT_COUNT = static_cast<int>(sizeof(DT_VALUES) / sizeof(DT_VALUES[0]));
const int DEFAULT_DT_INDEX = 5;             // 1e-7 yr

// Real seconds spent per integration step (ascending). Default: 5 ms.
const double SPEED_VALUES[] = {
    1.000e-8, 1.259e-8, 1.585e-8, 1.995e-8, 2.512e-8, 3.162e-8, 3.981e-8, 5.012e-8, 6.310e-8, 7.943e-8,
	1.000e-7, 1.259e-7, 1.585e-7, 1.995e-7, 2.512e-7, 3.162e-7, 3.981e-7, 5.012e-7, 6.310e-7, 7.943e-7,
	1.000e-6, 1.259e-6, 1.585e-6, 1.995e-6, 2.512e-6, 3.162e-6, 3.981e-6, 5.012e-6, 6.310e-6, 7.943e-6,
	1.000e-5, 1.259e-5, 1.585e-5, 1.995e-5, 2.512e-5, 3.162e-5, 3.981e-5, 5.012e-5, 6.310e-5, 7.943e-5,
	1.000e-4, 1.259e-4, 1.585e-4, 1.995e-4, 2.512e-4, 3.162e-4, 3.981e-4, 5.012e-4, 6.310e-4, 7.943e-4,
	1.000e-3, 1.259e-3, 1.585e-3, 1.995e-3, 2.512e-3, 3.162e-3, 3.981e-3, 5.012e-3, 6.310e-3, 7.943e-3,
	1.000e-2, 1.259e-2, 1.585e-2, 1.995e-2, 2.512e-2, 3.162e-2, 3.981e-2, 5.012e-2, 6.310e-2, 7.943e-2,
	1.000e-1, 1.259e-1, 1.585e-1, 1.995e-1, 2.512e-1, 3.162e-1, 3.981e-1, 5.012e-1, 6.310e-1, 7.943e-1,
	1.000e+0
};
const double STEPS_VALUES[] = {
    1.000e+8, 7.943e+7, 6.310e+7, 5.012e+7, 3.981e+7, 3.162e+7, 2.512e+7, 1.995e+7, 1.585e+7, 1.259e+7,
	1.000e+7, 7.943e+6, 6.310e+6, 5.012e+6, 3.981e+6, 3.162e+6, 2.512e+6, 1.995e+6, 1.585e+6, 1.259e+6,
	1.000e+6, 7.943e+5, 6.310e+5, 5.012e+5, 3.981e+5, 3.162e+5, 2.512e+5, 1.995e+5, 1.585e+5, 1.259e+5,
	1.000e+5, 7.943e+4, 6.310e+4, 5.012e+4, 3.981e+4, 3.162e+4, 2.512e+4, 1.995e+4, 1.585e+4, 1.259e+4,
	1.000e+4, 7.943e+3, 6.310e+3, 5.012e+3, 3.981e+3, 3.162e+3, 2.512e+3, 1.995e+3, 1.585e+3, 1.259e+3,
	1.000e+3, 7.943e+2, 6.310e+2, 5.012e+2, 3.981e+2, 3.162e+2, 2.512e+2, 1.995e+2, 1.585e+2, 1.259e+2,
	1.000e+2, 7.943e+1, 6.310e+1, 5.012e+1, 3.981e+1, 3.162e+1, 2.512e+1, 1.995e+1, 1.585e+1, 1.259e+1,
	1.000e+1, 7.943e+0, 6.310e+0, 5.012e+0, 3.981e+0, 3.162e+0, 2.512e+0, 1.995e+0, 1.585e+0, 1.259e+0,
	1.000e+0,
};
const int SPEED_COUNT = static_cast<int>(sizeof(SPEED_VALUES) / sizeof(SPEED_VALUES[0]));
const int DEFAULT_SPEED_INDEX = 20;          // 1e-6 s / step

const int MAX_STEPS_PER_FRAME = 200000;
const std::size_t EXPORT_BUFFER_LIMIT = 64 * 1024;

// ---------------------------------------------------------------------------
//  Colour palette
// ---------------------------------------------------------------------------
namespace pal {
const sf::Color BG(8, 12, 22);
const sf::Color SIDEBAR(14, 20, 35);
const sf::Color PANEL(13, 20, 35);
const sf::Color PANEL_BORDER(38, 56, 86);
const sf::Color GRID(33, 52, 79);
const sf::Color AXIS(48, 69, 103);
const sf::Color TEXT_MAIN(229, 238, 252);
const sf::Color TEXT_DIM(139, 154, 182);
const sf::Color TEXT_FAINT(94, 114, 144);
const sf::Color ACCENT(77, 203, 255);
const sf::Color ACCENT_DIM(100, 165, 232);
const sf::Color GREEN(97, 232, 170);
const sf::Color AMBER(255, 188, 91);
const sf::Color RED(255, 112, 122);
const sf::Color BUTTON(37, 55, 88);
const sf::Color BUTTON_PRIMARY(24, 128, 145);
const sf::Color BUTTON_PAUSE(183, 92, 56);
const sf::Color BUTTON_EXPORT_ON(135, 93, 36);
} // namespace pal

// Body order: Star 1, Star 2, Star 3, massless Planet.  Star colours are
// computed from (mass, luminosity) through thermal::star_color(); Planet keeps
// the existing fixed green.
const char* BODY_NAMES[4] = {"Star 1", "Star 2", "Star 3", "Planet"};
const sf::Color PLANET_GREEN(130, 235, 170);

// ---------------------------------------------------------------------------
//  Tiny UTF-8 / text helpers
// ---------------------------------------------------------------------------
sf::String toSf(const std::string& s) {
    return sf::String::fromUtf8(s.c_str(), s.c_str() + s.size());
}

sf::Text makeText(const sf::Font& font, const std::string& utf8, unsigned int size, sf::Color color) {
    sf::Text text;
    text.setFont(font);
    text.setString(toSf(utf8));
    text.setCharacterSize(size);
    text.setFillColor(color);
    return text;
}

void drawText(sf::RenderTarget& target, const sf::Font& font, const std::string& s,
              unsigned int size, sf::Color color, float x, float y) {
    sf::Text text = makeText(font, s, size, color);
    text.setPosition(x, y);
    target.draw(text);
}

void drawTextRight(sf::RenderTarget& target, const sf::Font& font, const std::string& s,
                   unsigned int size, sf::Color color, float rightX, float y) {
    sf::Text text = makeText(font, s, size, color);
    const sf::FloatRect bounds = text.getLocalBounds();
    text.setPosition(rightX - bounds.left - bounds.width, y);
    target.draw(text);
}

void drawTextCentered(sf::RenderTarget& target, const sf::Font& font, const std::string& s,
                      unsigned int size, sf::Color color, float centerX, float y) {
    sf::Text text = makeText(font, s, size, color);
    const sf::FloatRect bounds = text.getLocalBounds();
    text.setPosition(centerX - bounds.left - bounds.width / 2.0f, y);
    target.draw(text);
}

void drawRect(sf::RenderTarget& target, float x, float y, float w, float h, sf::Color color) {
    sf::RectangleShape rect(sf::Vector2f(w, h));
    rect.setPosition(x, y);
    rect.setFillColor(color);
    target.draw(rect);
}

void drawHRule(sf::RenderTarget& target, float x, float y, float w, sf::Color color) {
    drawRect(target, x, y, w, 1.0f, color);
}

void drawDisk(sf::RenderTarget& target, float cx, float cy, float radius, sf::Color color) {
    sf::CircleShape circle(radius, 24);
    circle.setOrigin(radius, radius);
    circle.setPosition(cx, cy);
    circle.setFillColor(color);
    target.draw(circle);
}

// ---------------------------------------------------------------------------
//  Simulation state (only the current state is kept)
// ---------------------------------------------------------------------------
struct Simulation {
    ThreeBodyState state, initial;
    ThreeMasses mass;
    ThreeLuminosities luminosity;
    double dt = DT_VALUES[DEFAULT_DT_INDEX];
    double t = 0.0;
    double energy0 = 0.0;
    long long steps = 0;
    bool running = false;
    bool diverged = false;

    Simulation() {
        const threebody::DefaultSystem defaults = threebody::make_default_system();
        initial = defaults.state;
        mass = defaults.masses;
        luminosity = thermal::default_luminosities();
        reset();
    }

    // Step-adaptive Plummer softening length for the current dt and masses.
    double softening() const { return threebody::softening_length(dt, mass); }

    // Total COM-frame energy of the three massive stars: kinetic energy of all
    // three about their common COM plus the sum of all three softened mutual
    // potentials U(epsilon).  Massless Planet is not part of either term.
    double energy() const { return threebody::energy_com(state, mass, softening()); }
    // Instantaneous blackbody temperature of Planet from all three stars.
    double temperature() const { return thermal::planet_temperature(state, luminosity); }
    double absoluteError() const { return energy() - energy0; }

    double relativeError() const {
        const double delta = absoluteError();
        if (std::fabs(energy0) < 1e-30) return std::numeric_limits<double>::quiet_NaN();
        return delta / energy0;
    }

    Vec3 comVelocity() const { return threebody::center_of_mass_velocity(state, mass); }
    bool hasZeroComVelocity() const { return threebody::has_zero_com_velocity(state, mass); }

    void reset() {
        state = initial;
        t = 0.0;
        steps = 0;
        energy0 = threebody::energy_com(initial, mass, softening());
        running = false;
        diverged = false;
    }

    // One Yoshida4 step: the three stars recoil under their mutual softened
    // gravity (Plummer kernel with epsilon from dt and the total mass) and
    // Planet follows their combined softened field without any back-reaction.
    // Softening makes coincident positions finite.  No trail/history is stored.
    void advance() {
        ThreeBodyState next = state;
        const double epsilon = softening();
        threebody::yoshida4_step(next, dt, mass);
        if (!threebody::is_finite_state(next) ||
            !std::isfinite(threebody::energy_com(next, mass, epsilon))) {
            diverged = true;
            running = false;
            return;
        }
        state = next;
        t += dt;
        ++steps;
    }
};

// Planck-derived star colour (mass -> radius -> surface T -> blackbody RGB).
// Planet keeps its existing green.  A zero-luminosity star emits no visible
// blackbody light; use a dim neutral grey so its dot and legend stay legible.
sf::Color bodyColor(const Simulation& sim, int body) {
    if (body == 3) return PLANET_GREEN;
    const thermal::Rgb c = thermal::star_color(sim.mass[body], sim.luminosity[body]);
    const auto byte = [](double v) {
        return static_cast<sf::Uint8>(std::lround(std::max(0.0, std::min(1.0, v)) * 255.0));
    };
    if (c.r == 0.0 && c.g == 0.0 && c.b == 0.0) return sf::Color(86, 90, 100);
    return sf::Color(byte(c.r), byte(c.g), byte(c.b));
}

std::string formatInputValue(double value, bool zeroSmall = false) {
    if (value == 0.0 || (zeroSmall && std::fabs(value) < 1e-14)) value = 0.0; // no negative zero/round-off noise
    std::ostringstream oss;
    oss.unsetf(std::ios::floatfield);
    oss << std::setprecision(10) << value;
    return oss.str();
}

const char* CSV_HEADER =
    "step,t,s1x,s1y,s1z,s1vx,s1vy,s1vz,s2x,s2y,s2z,s2vx,s2vy,s2vz,"
    "s3x,s3y,s3z,s3vx,s3vy,s3vz,px,py,pz,pvx,pvy,pvz,"
    "energy,energy0,abs_error,rel_error,dt,m1,m2,m3,temperature,l1,l2,l3\n";

// Append one CSV row to the export batch buffer (only used while exporting).
// s1*=Star 1, s2*=Star 2, s3*=Star 3, p*=Planet.  The masses are m1,m2,m3 for
// the three stars (Planet has none).  energy/energy0 are three-star COM energy.
void appendCsvRow(std::string& buffer, const Simulation& sim) {
    const double e = sim.energy();
    const double e0 = sim.energy0;
    const double absError = e - e0;
    const double relError = sim.relativeError();
    const OrbitState& s1 = sim.state.body[0];
    const OrbitState& s2 = sim.state.body[1];
    const OrbitState& s3 = sim.state.body[2];
    const OrbitState& p = sim.state.body[3];
    char row[2048];
    const int n = std::snprintf(
        row, sizeof(row),
        "%lld,"
        "%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
        "%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
        "%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
        "%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
        "%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
        sim.steps, sim.t,
        s1.r.x, s1.r.y, s1.r.z, s1.v.x, s1.v.y, s1.v.z,
        s2.r.x, s2.r.y, s2.r.z, s2.v.x, s2.v.y, s2.v.z,
        s3.r.x, s3.r.y, s3.r.z, s3.v.x, s3.v.y, s3.v.z,
        p.r.x, p.r.y, p.r.z, p.v.x, p.v.y, p.v.z,
        e, e0, absError, relError, sim.dt, sim.mass[0], sim.mass[1], sim.mass[2],
        sim.temperature(), sim.luminosity[0], sim.luminosity[1], sim.luminosity[2]);
    if (n > 0 && static_cast<std::size_t>(n) < sizeof(row)) buffer.append(row, static_cast<std::size_t>(n));
}

// ---------------------------------------------------------------------------
//  Single orthographic view
// ---------------------------------------------------------------------------
struct ViewDef {
    const char* title;
    const char* subtitle;
    int horizontalAxis; // 0 = x, 1 = y, 2 = z
    int verticalAxis;
    const char* horizontalLabel;
    const char* verticalLabel;
};

const ViewDef VIEW_DEFS[3] = {
    {"XY 视图", "俯视 · 沿 z 轴看", 0, 1, "x →", "y ↑"},
    {"XZ 视图", "正视 · 沿 y 轴看", 0, 2, "x →", "z ↑"},
    {"YZ 视图", "侧视 · 沿 x 轴看", 1, 2, "y →", "z ↑"}
};

void drawView(sf::RenderTarget& target, const sf::Font& font, const Simulation& sim,
              int viewIndex, double zoom, float x, float y, float w, float h) {
    const ViewDef& def = VIEW_DEFS[viewIndex];

    // Panel frame and header.
    sf::RectangleShape panel(sf::Vector2f(w, h));
    panel.setPosition(x, y);
    panel.setFillColor(pal::PANEL);
    panel.setOutlineThickness(1.0f);
    panel.setOutlineColor(pal::PANEL_BORDER);
    target.draw(panel);

    drawText(target, font, def.title, 16, pal::ACCENT, x + 14.0f, y + 12.0f);
    {
        std::ostringstream info;
        info << def.subtitle << "   ·   缩放 " << std::fixed << std::setprecision(0)
             << zoom * 100.0 << "%   ·   滚轮缩放";
        drawTextRight(target, font, info.str(), 12, pal::TEXT_FAINT, x + w - 14.0f, y + 15.0f);
    }
    drawHRule(target, x + 14.0f, y + 40.0f, w - 28.0f, pal::PANEL_BORDER);

    // Clip the plot to the panel below its header.
    const float clipTop = y + 41.0f;
    const float clipH = h - 41.0f;
    sf::View clipView(sf::FloatRect(x, clipTop, w, clipH));
    const sf::Vector2u targetSize = target.getSize();
    clipView.setViewport(sf::FloatRect(x / static_cast<float>(targetSize.x),
                                       clipTop / static_cast<float>(targetSize.y),
                                       w / static_cast<float>(targetSize.x),
                                       clipH / static_cast<float>(targetSize.y)));
    target.setView(clipView);

    const float cx = x + w / 2.0f;
    const float cy = clipTop + clipH / 2.0f;
    const float halfW = w / 2.0f;
    const float halfH = clipH / 2.0f;
    const double pixelsPerAU = 100.0 * zoom;

    // Thin coordinate axes through the world origin (the default COM).
    {
        sf::VertexArray axes(sf::Lines, 4);
        axes[0].position = sf::Vector2f(cx - halfW, cy);
        axes[1].position = sf::Vector2f(cx + halfW, cy);
        axes[2].position = sf::Vector2f(cx, cy - halfH);
        axes[3].position = sf::Vector2f(cx, cy + halfH);
        for (std::size_t i = 0; i < 4; ++i) axes[i].color = pal::AXIS;
        target.draw(axes);
    }

    // One 1-AU reference circle (kept only while it fits the view).
    const float referenceRadius = static_cast<float>(pixelsPerAU);
    if (referenceRadius <= std::min(halfW, halfH) * 1.01f) {
        sf::CircleShape ring(referenceRadius, 64);
        ring.setOrigin(referenceRadius, referenceRadius);
        ring.setPosition(cx, cy);
        ring.setFillColor(sf::Color::Transparent);
        ring.setOutlineThickness(1.0f);
        ring.setOutlineColor(pal::GRID);
        target.draw(ring);
    }
    if (referenceRadius <= std::min(halfW, halfH) * 0.101f) {
        sf::CircleShape largering(referenceRadius*10.0f, 64);
        largering.setOrigin(referenceRadius*10.0f, referenceRadius*10.0f);
        largering.setPosition(cx, cy);
        largering.setFillColor(sf::Color::Transparent);
        largering.setOutlineThickness(1.0f);
        largering.setOutlineColor(pal::GRID);
        target.draw(largering);
    }
    // Axis hints in the corners of the plot area.
    drawText(target, font, def.verticalLabel, 11, pal::TEXT_FAINT, x + 12.0f, clipTop + 6.0f);
    drawTextRight(target, font, def.horizontalLabel, 11, pal::TEXT_FAINT, x + w - 12.0f, y + h - 22.0f);

    sf::Color colors[4];
    for (int b = 0; b < 4; ++b) colors[b] = bodyColor(sim, b);

    // Each body is one plain disk at its own moving position (radius 2 px,
    // the same size for all four; no glow layers, trails or other effects).
    for (int b = 0; b < 4; ++b) {
        const Vec3& r = sim.state.body[b].r;
        const float px = cx + static_cast<float>(r[def.horizontalAxis] * pixelsPerAU);
        const float py = cy - static_cast<float>(r[def.verticalAxis] * pixelsPerAU);
        drawDisk(target, px, py, 2.0f, colors[b]);
    }

    // Four names in their body colours, in the lower-left corner of the view.
    float legendX = x + 16.0f;
    const float legendY = y + h - 26.0f;
    for (int b = 0; b < 4; ++b) {
        drawDisk(target, legendX + 4.0f, legendY + 8.0f, 3.0f, colors[b]);
        sf::Text label = makeText(font, BODY_NAMES[b], 12, colors[b]);
        label.setPosition(legendX + 13.0f, legendY);
        target.draw(label);
        legendX += 13.0f + label.getLocalBounds().width + 22.0f;
    }

    target.setView(target.getDefaultView());
}

// ---------------------------------------------------------------------------
//  Small helpers used by the event loop
// ---------------------------------------------------------------------------
bool parseNumber(const sf::String& text, double& out) {
    const std::string s = text.toAnsiString(); // boxes accept ASCII digits/signs only
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || errno == ERANGE || !std::isfinite(value)) return false;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return false;
    out = value;
    return true;
}

bool loadFont(sf::Font& font, const std::string& argv0) {
    std::vector<std::string> candidates;
    candidates.push_back("fonts/fzkt.ttf");
    candidates.push_back("fzkt.ttf");
    const std::size_t slash = argv0.find_last_of("\\/");
    if (slash != std::string::npos) {
        candidates.push_back(argv0.substr(0, slash + 1) + "fonts/fzkt.ttf");
        candidates.push_back(argv0.substr(0, slash + 1) + "fzkt.ttf");
    }
    for (const std::string& path : candidates) {
        if (font.loadFromFile(path)) return true;
    }
    return false;
}

// Format an error value and normalise negative zero for display.
std::string formatError(double value) {
    if (!std::isfinite(value)) return "n/a";
    if (std::fabs(value) < 1e-30) value = 0.0;
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << value;
    return oss.str();
}

std::string formatTemperature(double value) {
    if (std::isnan(value) || value < 0.0) return "n/a";
    if (std::isinf(value)) return "inf K";
    std::ostringstream oss;
    if (value >= 73.15 && value <= 1073.15) {
        oss << std::fixed << std::setprecision(2) << value-273.15 << " °C";
    } else if (value >= 1.0e6 || (value > 0.0 && value < 0.01)) {
        oss << std::scientific << std::setprecision(3) << value << " K";
    } else {
        oss << std::fixed << std::setprecision(2) << value << " K";
    }
    return oss.str();
}

} // namespace

// ===========================================================================
//  main
// ===========================================================================
int main(int argc, char** argv) {
    const std::string programPath = argc > 0 && argv[0] ? argv[0] : "";
    std::vector<std::string> importPaths;
    const std::size_t slash = programPath.find_last_of("\\/");
    if (slash != std::string::npos) {
        importPaths.push_back(programPath.substr(0, slash + 1) + "initial_data.txt");
    }
    importPaths.push_back("initial_data.txt");
    sf::Font font;
    if (!loadFont(font, argc > 0 ? argv[0] : "")) {
        std::cerr << "Cannot load fonts/fzkt.ttf.\n";
        return 1;
    }

    sf::ContextSettings settings;
    settings.antialiasingLevel = 4;
    sf::RenderWindow window(sf::VideoMode(WIN_W, WIN_H),
                            toSf("三维天体运动模拟 · 四阶辛算法"),
                            sf::Style::Titlebar | sf::Style::Close, settings);
    {
        // Centre the viewer on the primary desktop so it stays on a 1280x720 screen.
        const sf::VideoMode desktop = sf::VideoMode::getDesktopMode();
        const int px = std::max(0, (static_cast<int>(desktop.width) - static_cast<int>(WIN_W) - 4) / 2);
        const int py = std::max(0, (static_cast<int>(desktop.height) - static_cast<int>(WIN_H) - 40) / 2);
        window.setPosition(sf::Vector2i(px, py));
    }
    window.setFramerateLimit(60);
    window.setKeyRepeatEnabled(false);

    Simulation sim;
    int dtIndex = DEFAULT_DT_INDEX, speedIndex = DEFAULT_SPEED_INDEX, viewIndex = 0, stepcount=0;
    sim.dt = DT_VALUES[dtIndex];
    double speed = SPEED_VALUES[speedIndex], timecount=1e-60, speeddet=0.0;
    double zoom = 1.0;
    const float VALUE_RIGHT = LEFT_W - 20.0f;
	const float VALUE_Y[15]={20.0f,52.0f,77.0f,102.0f,127.0f,152.0f,182.0f,192.0f,224.0f,249.0f,279.0f,289.0f,321.0f,346.0f,370.0f};

    // ----- widgets ---------------------------------------------------------
    // Left: integration step-size controls.  Right: everything below.
    const int BODY_COUNT = 4; // 0..2 stars, 3 massless Planet
    const float EXTRA_Y = 54.0f; // extra room for the luminosity entry row
    const float LOWER_Y = 144.0f + EXTRA_Y;
    const float ROW_TOP = 244.0f + EXTRA_Y, ROW_PITCH = 35.0f, BODY_PITCH = 70.0f;
    Button btnStart(1380.0f, 570.0f + LOWER_Y, 160.0f, 44.0f, 18, font, toSf("开始"), pal::BUTTON_PRIMARY);
    Button btnReset(1552.0f, 570.0f + LOWER_Y, 90.0f, 44.0f, 15, font, toSf("重置"), pal::BUTTON);
    Button btnExport(1654.0f, 570.0f + LOWER_Y, 90.0f, 44.0f, 14, font, toSf("导出"), pal::BUTTON);
    Button btnImport(1758.0f, 570.0f + LOWER_Y, 74.0f, 44.0f, 14, font, toSf("导入"), pal::BUTTON);
    Button btnDtMinus(237.0f, VALUE_Y[3], 20.0f, 20.0f, 18, font, toSf("-"), pal::BUTTON);
    Button btnDtPlus(265.0f, VALUE_Y[3], 20.0f, 20.0f, 18, font, toSf("+"), pal::BUTTON);
    Button btnSpPlus(237.0f, VALUE_Y[4], 20.0f, 20.0f, 18, font, toSf("-"), pal::BUTTON);
    Button btnSpMinus(265.0f, VALUE_Y[4], 20.0f, 20.0f, 18, font, toSf("+"), pal::BUTTON);
    Button btnViewXY(1382.0f, 470.0f + LOWER_Y, 108.0f, 38.0f, 14, font, toSf("XY 视图"), pal::BUTTON_PRIMARY);
    Button btnViewXZ(1508.0f, 470.0f + LOWER_Y, 108.0f, 38.0f, 14, font, toSf("XZ 视图"), pal::BUTTON);
    Button btnViewYZ(1634.0f, 470.0f + LOWER_Y, 108.0f, 38.0f, 14, font, toSf("YZ 视图"), pal::BUTTON);

    // Right-side rows.  Columns are shared by the three-component fields.
    const float colX[3] = {1416.0f, 1532.0f, 1648.0f};
    const float boxW = 108.0f, boxH = 30.0f;
    const float AUTO_X = 1764.0f, AUTO_W = 68.0f, AUTO_H = 30.0f;
    std::vector<Button> btnAuto;
    btnAuto.reserve(BODY_COUNT);
    for (int b = 0; b < BODY_COUNT; ++b) {
        btnAuto.emplace_back(AUTO_X, ROW_TOP + ROW_PITCH + b * BODY_PITCH,
                             AUTO_W, AUTO_H, 12, font, toSf("自动调整"), pal::BUTTON);
    }
    Button btnShiftSpeed(1352.0f, 524.0f + EXTRA_Y, 128.0f, 32.0f, 12, font, toSf("参考系平移"), pal::BUTTON);

    // Field indices: 0..2 masses m1,m2,m3; 27..29 luminosities L1,L2,L3
    // (solar luminosities).  Each of the four bodies owns r0 then v0 in
    // S1,S2,S3,Planet order: r0 = 3+6b..5+6b, v0 = 6+6b..8+6b.
    // Planet has neither a mass nor a luminosity field.
    std::array<InputBox, 30> boxes;
    for (int b = 0; b < BODY_COUNT; ++b) {
        const float top = ROW_TOP + b * BODY_PITCH;
        for (int c = 0; c < 3; ++c) {
            boxes[3 + 6 * b + c] = InputBox(colX[c], top, boxW, boxH, 13, font);
            boxes[6 + 6 * b + c] = InputBox(colX[c], top + ROW_PITCH, boxW, boxH, 13, font);
        }
    }
    for (int c = 0; c < 3; ++c) {
        boxes[c] = InputBox(colX[c], 148.0f, boxW, boxH, 13, font); // m1,m2,m3
        boxes[27 + c] = InputBox(colX[c], 148.0f + EXTRA_Y, boxW, boxH, 13, font); // L1,L2,L3
    }

    // ----- state-holding variables for the UI ------------------------------
    std::string message = "就绪 · 空格开始模拟";
    bool messageIsError = false;
    std::ofstream exportFile;
    std::string exportFileName;
    std::string exportBuffer;

    sf::Clock frameClock;
    double accum = 0.0;

    auto setMessage = [&](const std::string& s, bool isError) {
        message = s;
        messageIsError = isError;
    };
    auto updateViewButtons = [&]() {
        btnViewXY.setColor(viewIndex == 0 ? pal::BUTTON_PRIMARY : pal::BUTTON);
        btnViewXZ.setColor(viewIndex == 1 ? pal::BUTTON_PRIMARY : pal::BUTTON);
        btnViewYZ.setColor(viewIndex == 2 ? pal::BUTTON_PRIMARY : pal::BUTTON);
    };
    updateViewButtons();

    auto refreshInputBoxes = [&]() {
        for (int i = 0; i < 3; ++i) {
            boxes[i].setContent(toSf(formatInputValue(sim.mass[i])));
            boxes[27 + i].setContent(toSf(formatInputValue(sim.luminosity[i])));
        }
        for (int b = 0; b < BODY_COUNT; ++b) {
            for (int c = 0; c < 3; ++c) {
                boxes[3 + 6 * b + c].setContent(toSf(formatInputValue(sim.initial.body[b].r[c], true)));
                boxes[6 + 6 * b + c].setContent(toSf(formatInputValue(sim.initial.body[b].v[c], true)));
            }
        }
    };
    auto flushExportBuffer = [&]() {
        if (!exportBuffer.empty()) {
            exportFile.write(exportBuffer.data(), static_cast<std::streamsize>(exportBuffer.size()));
            exportBuffer.clear();
        }
    };
    auto finishExport = [&](bool announce) {
        if (!exportFile.is_open()) return;
        flushExportBuffer();
        exportFile.flush();
        exportFile.close();
        btnExport.setLabel(toSf("导出"));
        btnExport.setColor(pal::BUTTON);
        if (announce) setMessage("导出完成", false);
    };
    auto startExport = [&]() {
        const std::time_t now = std::time(nullptr);
        const std::tm* lt = std::localtime(&now);
        char timebuf[64];
        std::strftime(timebuf, sizeof(timebuf), "%Y%m%d_%H%M%S", lt);
        exportFileName = std::string("orbit_data_") + timebuf + ".csv";
        exportFile.open(exportFileName.c_str(), std::ios::out | std::ios::trunc);
        if (!exportFile.is_open()) {
            setMessage("导出失败：无法创建文件", true);
            return;
        }
        exportBuffer.reserve(EXPORT_BUFFER_LIMIT + 1024);
        exportFile << CSV_HEADER;
        exportFile.flush();
        btnExport.setLabel(toSf("停止导出"));
        btnExport.setColor(pal::BUTTON_EXPORT_ON);
        setMessage("导出已开启，将按步批量写入", false);
    };
    auto toggleExport = [&]() {
        if (exportFile.is_open()) finishExport(true);
        else startExport();
    };
    auto setRunning = [&](bool run) {
        if (run && sim.diverged) { // allow a fresh start after a failed run
            if (exportFile.is_open()) finishExport(false);
            sim.reset();
        }
        if (run && !sim.hasZeroComVelocity()) {
            setMessage("当前不处于质心系，无法开始模拟", true);
            return;
        }
        sim.running = run;
        btnStart.setLabel(toSf(run ? "暂停" : "开始"));
        btnStart.setColor(run ? pal::BUTTON_PAUSE : pal::BUTTON_PRIMARY);
        for (InputBox& box : boxes) box.clearFocus();
        accum = 0.0;
        frameClock.restart();
        setMessage(run ? "模拟中 · 空格暂停" : "已暂停 · 可编辑初始条件", false);
    };
    auto applyReset = [&]() {
        if (exportFile.is_open()) finishExport(false);
        sim.reset();
        setRunning(false);
        setMessage("已重置到初始条件", false);
    };

    // Apply a complete initial state (either one edited field or a velocity
    // adjustment), close any export using the old state and reset the run.
    auto acceptInitialChange = [&](const ThreeBodyState& next, const ThreeMasses& nextMass,
                                   const std::string& success) {
        if (exportFile.is_open()) finishExport(false);
        sim.initial = next;
        sim.mass = nextMass;
        sim.reset();
        setRunning(false);
        refreshInputBoxes();
        if (sim.hasZeroComVelocity()) setMessage(success, false);
        else setMessage(success + "；不处于质心系", true);
    };

    // Load the fixed-name text file beside the executable (or in the current
    // working directory as a fallback).  Import is a complete replacement of
    // masses, luminosities and all four initial (r0,v0) pairs.
    auto importInitialData = [&]() {
        InitialData incoming;
        std::string error;
        bool loaded = false;
        for (const std::string& path : importPaths) {
            std::ifstream probe(path.c_str());
            if (!probe.good()) continue;
            probe.close();
            loaded = initialdata::load_initial_data_file(path, incoming, error);
            break;
        }
        if (!loaded) {
            if (error.empty()) setMessage("导入失败：未找到 initial_data.txt", true);
            else setMessage("导入失败：" + error, true);
            return;
        }
        const double epsilon = threebody::softening_length(sim.dt, incoming.masses);
        if (!threebody::is_finite_state(incoming.state) ||
            !std::isfinite(threebody::energy_com(incoming.state, incoming.masses, epsilon))) {
            setMessage("导入失败：质量或初始条件超出可计算范围", true);
            return;
        }
        if (exportFile.is_open()) finishExport(false);
        sim.initial = incoming.state;
        sim.mass = incoming.masses;
        sim.luminosity = incoming.luminosities;
        sim.reset();
        setRunning(false);
        refreshInputBoxes();
        if (sim.hasZeroComVelocity()) setMessage("初始数据已导入", false);
        else setMessage("初始数据已导入；不处于质心系", true);
    };

    // Attach all 30 fields: masses m1..m3, r0/v0 of S1,S2,S3,P, then L1..L3.
    for (int i = 0; i < 30; ++i) {
        boxes[i].onSubmit = [&, i](const sf::String& content) {
            const auto reject = [&](const std::string& why) {
                setMessage(why, true);
                refreshInputBoxes();
                boxes[i].clearFocus();
            };
            double value = 0.0;
            if (!parseNumber(content, value)) {
                reject("输入无效：请输入有限数字");
                return;
            }
            if (i >= 27) {
                if (!(value >= 0.0) || !std::isfinite(value)) {
                    reject("输入无效：光度需为有限非负数");
                    return;
                }
                sim.luminosity[i - 27] = value;
                refreshInputBoxes();
                setMessage("光度已应用", false);
                return;
            }
            ThreeBodyState next = sim.initial;
            ThreeMasses nextMass = sim.mass;
            if (i < 3) {
                nextMass[i] = value;
            } else {
                const int k = i - 3;
                const int body = k / 6;
                const int offset = k % 6;
                if (offset < 3) next.body[body].r[offset] = value;
                else next.body[body].v[offset - 3] = value;
            }

            if (!threebody::masses_valid(nextMass)) {
                reject("输入无效：质量需为有限正数");
                return;
            }

            const double epsilon = threebody::softening_length(sim.dt, nextMass);
            if (!threebody::is_finite_state(next) || !std::isfinite(threebody::energy_com(next, nextMass, epsilon))) {
                reject("输入无效：质量或初始条件超出可计算范围");
                return;
            }
            acceptInitialChange(next, nextMass, "初始条件已应用，模拟已重置");
        };
    }
    refreshInputBoxes();

    // ----- main loop -------------------------------------------------------
    while (window.isOpen()) {
        sf::Event event;
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed) {
                window.close();
                break;
            }

            if (event.type == sf::Event::MouseWheelScrolled) {
                const int mx = event.mouseWheelScroll.x;
                const int my = event.mouseWheelScroll.y;
                if (mx >= static_cast<int>(VIEW_X) && mx < static_cast<int>(VIEW_X + VIEW_W) &&
                    my >= static_cast<int>(VIEW_Y) && my < static_cast<int>(VIEW_Y + VIEW_H)) {
                    zoom *= std::pow(1.1, static_cast<double>(event.mouseWheelScroll.delta));
                    zoom = std::max(0.01, std::min(10.0, zoom));
                }
            }

            // Editable fields only receive input while the simulation is paused.
            bool uiConsumed = false;
            if (!sim.running) {
                for (InputBox& box : boxes) uiConsumed = box.handleEvent(event) || uiConsumed;
            }
            bool editing = false;
            for (const InputBox& box : boxes) editing = editing || box.isFocused();

            if (event.type == sf::Event::KeyPressed && !editing && !uiConsumed) {
                if (event.key.code == sf::Keyboard::Escape) {
                    window.close();
                } else if (event.key.code == sf::Keyboard::Space) {
                    setRunning(!sim.running);
                } else if (event.key.code == sf::Keyboard::R) {
                    applyReset();
                } else if (event.key.code == sf::Keyboard::V) {
                    viewIndex = (viewIndex + 1) % 3;
                    updateViewButtons();
                }
            }

            if (event.type == sf::Event::MouseButtonPressed) {
                if (btnStart.isClicked(event)) {
                    setRunning(!sim.running);
                } else if (btnReset.isClicked(event)) {
                    applyReset();
                } else if (btnExport.isClicked(event)) {
                    toggleExport();
                } else if (btnImport.isClicked(event)) {
                    importInitialData();
                } else if (btnAuto[0].isClicked(event) || btnAuto[1].isClicked(event) ||
                           btnAuto[2].isClicked(event) || btnAuto[3].isClicked(event) ||
                           btnShiftSpeed.isClicked(event)) {
                    // Like the input fields, the velocity tools act on the
                    // initial state only while the simulation is paused.
                    if (!sim.running) {
                        int autoBody = -1;
                        for (int b = 0; b < BODY_COUNT; ++b) {
                            if (btnAuto[b].isClicked(event)) autoBody = b;
                        }
                        const bool shiftAll = btnShiftSpeed.isClicked(event);
                        ThreeBodyState next = sim.initial;
                        if (autoBody >= 0 && autoBody < 3) {
                            threebody::adjust_velocity_for_zero_com(next, sim.mass, autoBody);
                        } else if (autoBody == 3) {
                            threebody::adjust_planet_velocity_to_com_frame(next, sim.mass);
                        } else if (shiftAll) {
                            threebody::shift_velocities_to_zero_com(next, sim.mass);
                        }
                        const double epsilon = threebody::softening_length(sim.dt, sim.mass);
                        const bool finite = threebody::is_finite_state(next) &&
                                            std::isfinite(threebody::energy_com(next, sim.mass, epsilon));
                        if (!finite) {
                            setMessage("速度调整失败：数值超出范围", true);
                        } else if (autoBody >= 0) {
                            if (autoBody < 3 && !threebody::has_zero_com_velocity(next, sim.mass)) {
                                setMessage("速度调整失败：数值超出范围", true);
                            } else {
                                static const char* autoMessages[4] = {
                                    "S1 速度已自动调整", "S2 速度已自动调整",
                                    "S3 速度已自动调整", "Planet 速度已自动调整"
                                };
                                acceptInitialChange(next, sim.mass, autoMessages[autoBody]);
                            }
                        } else if (shiftAll && threebody::has_zero_com_velocity(next, sim.mass)) {
                            acceptInitialChange(next, sim.mass, "已自动调整至质心系");
                        } else {
                            setMessage("速度调整失败：数值超出范围", true);
                        }
                    }
                } else if (btnDtMinus.isClicked(event)) {
                    if (dtIndex > 0) {
                        --dtIndex;
                        sim.dt = DT_VALUES[dtIndex];
                        sim.energy0 = sim.energy(); // new dt => new softening length/Hamiltonian
                        std::ostringstream oss;
                        oss << "步长 dt = " << std::scientific << std::setprecision(2) << sim.dt << " yr";
                        setMessage(oss.str(), false);
                    }
                } else if (btnDtPlus.isClicked(event)) {
                    if (dtIndex < DT_COUNT - 1) {
                        ++dtIndex;
                        sim.dt = DT_VALUES[dtIndex];
                        sim.energy0 = sim.energy(); // new dt => new softening length/Hamiltonian
                        std::ostringstream oss;
                        oss << "步长 dt = " << std::scientific << std::setprecision(2) << sim.dt << " yr";
                        setMessage(oss.str(), false);
                    }
                } else if (btnSpMinus.isClicked(event)) {
                    if (speedIndex > 0) {
                        --speedIndex;
                        speed = SPEED_VALUES[speedIndex];
                    }
                } else if (btnSpPlus.isClicked(event)) {
                    if (speedIndex < SPEED_COUNT - 1) {
                        ++speedIndex;
                        speed = SPEED_VALUES[speedIndex];
                    }
                } else if (btnViewXY.isClicked(event)) {
                    viewIndex = 0;
                    updateViewButtons();
                } else if (btnViewXZ.isClicked(event)) {
                    viewIndex = 1;
                    updateViewButtons();
                } else if (btnViewYZ.isClicked(event)) {
                    viewIndex = 2;
                    updateViewButtons();
                }
            }
        }

        if (!window.isOpen()) break;

        // ----- advance simulation according to real elapsed time -----------
        const double frameSeconds = frameClock.restart().asSeconds();
        if (sim.running) {
            accum += std::min(frameSeconds, 0.25);
            int stepsThisFrame = 0;
            while (sim.running && accum >= speed && stepsThisFrame < MAX_STEPS_PER_FRAME) {
                accum -= speed;
                sim.advance();
                ++stepsThisFrame;
                if (!sim.diverged && exportFile.is_open()) {
                    appendCsvRow(exportBuffer, sim);
                    if (exportBuffer.size() >= EXPORT_BUFFER_LIMIT) flushExportBuffer();
                }
                if (sim.diverged) {
                    setRunning(false);
                    setMessage("数值发散：已停止，请重置", true);
                    break;
                }
            }
            if (stepsThisFrame >= MAX_STEPS_PER_FRAME) accum = 0.0; // drop an unattainable backlog
            if (exportFile.is_open()) {
                flushExportBuffer();
                exportFile.flush();
            }
            stepcount+=stepsThisFrame;
            timecount+=frameSeconds;
            if(stepcount*speed>1) {
            	speeddet=stepcount/timecount;
            	stepcount=0;
            	timecount=1e-60;
			}
        } else {
            accum = 0.0;
        }

        if (!sim.running) {
            for (InputBox& box : boxes) box.update();
        }

        // ----- draw ---------------------------------------------------------
        window.clear(pal::BG);

        // ===== left sidebar =============================
        drawRect(window, 0.0f, 0.0f, LEFT_W, static_cast<float>(WIN_H), pal::SIDEBAR);
        drawRect(window, LEFT_W - 1.0f, 0.0f, 1.0f, static_cast<float>(WIN_H), pal::PANEL_BORDER);

        const double e = sim.energy();
        const double relErr = sim.relativeError();
        const double temp = sim.temperature();
		
        drawText(window, font, "时间与步长", 13, pal::ACCENT_DIM, 20.0f, VALUE_Y[0]);
        {
            std::ostringstream text;
            text << std::fixed << std::setprecision(6) << sim.t << " yr";
            drawText(window, font, "时间 t", 14, pal::TEXT_DIM, 20.0f, VALUE_Y[1]);
            drawText(window, font, text.str(), 15, pal::TEXT_MAIN, 100.0f, VALUE_Y[1]-1.0f);
        }
	    {
	        drawText(window, font, "积分步数", 13, pal::TEXT_DIM, 20.0f, VALUE_Y[2]);
	        drawText(window, font, std::to_string(sim.steps), 14, pal::TEXT_MAIN, 100.0f, VALUE_Y[2]-1.0f);
		}
        {
            std::ostringstream osDt, osSp;
            osDt << std::scientific << std::setprecision(3) << sim.dt << " yr";
            osSp << std::scientific << std::setprecision(3) << STEPS_VALUES[speedIndex];
            drawText(window, font, "步长 dt", 13, pal::TEXT_DIM, 20.0f, VALUE_Y[3]);
            drawText(window, font, osDt.str(), 13, pal::TEXT_MAIN, 100.0f, VALUE_Y[3]);
            drawText(window, font, "每秒步数", 13, pal::TEXT_DIM, 20.0f, VALUE_Y[4]);
            drawText(window, font, osSp.str(), 13, pal::TEXT_MAIN, 100.0f, VALUE_Y[4]);
        }
        {
            std::ostringstream text;
            text << std::scientific << std::setprecision(6) << speeddet;
            drawText(window, font, "实际步数", 13, pal::TEXT_DIM, 20.0f, VALUE_Y[5]);
            drawText(window, font, text.str(), 13, pal::TEXT_MAIN, 100.0f, VALUE_Y[5]-1.0f);
        }
        btnDtMinus.draw(window);
        btnDtPlus.draw(window);
        btnSpMinus.draw(window);
        btnSpPlus.draw(window);
        drawHRule(window, 20.0f, VALUE_Y[6], LEFT_W - 40.0f, pal::PANEL_BORDER);
        
        drawText(window, font, "能量", 13, pal::ACCENT_DIM, 20.0f, VALUE_Y[7]);
        {
            std::ostringstream text;
            text << std::fixed << std::setprecision(8) << e;
            drawText(window, font, "能量 E", 14, pal::TEXT_DIM, 20.0f, VALUE_Y[8]);
            drawTextRight(window, font, text.str(), 15, pal::TEXT_MAIN, VALUE_RIGHT-30.0f, VALUE_Y[8]-1.0f);
        }
        {
            const bool warn = std::isfinite(relErr) && std::fabs(relErr) > 1e-3;
            drawText(window, font, "能量相对误差 ΔE/E0", 13, pal::TEXT_DIM, 20.0f, VALUE_Y[9]);
            drawTextRight(window, font, formatError(relErr), 14, warn ? pal::RED : pal::GREEN, VALUE_RIGHT-30.0f, VALUE_Y[9]-1.0f);
        }

        drawHRule(window, 20.0f, VALUE_Y[10], LEFT_W - 40.0f, pal::PANEL_BORDER);
        drawText(window, font, "温度", 13, pal::ACCENT_DIM, 20.0f, 292.0f);
        drawText(window, font, "行星温度 T", 14, pal::TEXT_DIM, 20.0f, 324.0f);
        drawTextRight(window, font, formatTemperature(temp), 15, pal::TEXT_MAIN, VALUE_RIGHT - 30.0f, 323.0f);
        const float POS_SHIFT = 81.0f;
        drawHRule(window, 20.0f, 356.0f, LEFT_W - 40.0f, pal::PANEL_BORDER);
        drawText(window, font, "位置 r  (AU)", 13, pal::ACCENT_DIM, 20.0f, VALUE_Y[11] + POS_SHIFT);
        drawText(window, font, "速度 v  (AU/yr)", 13, pal::ACCENT_DIM, 160.0f, VALUE_Y[11] + POS_SHIFT);
        const char* bodyNames[BODY_COUNT] = {"Star 1", "Star 2", "Star 3", "Planet"};
        for (int b = 0; b < BODY_COUNT; ++b) {
            const OrbitState& body = sim.state.body[b];
            const float labelY = 321.0f + 75.0f * b + POS_SHIFT;
            drawText(window, font, bodyNames[b], 13, pal::TEXT_DIM, 25.0f, labelY);
            {
                std::ostringstream text;
                text << "r=(" << std::fixed << std::setprecision(6)
                     << std::setw(10) << body.r.x << ", " << std::setw(10) << body.r.y << ", " << std::setw(10) << body.r.z << ')';
                drawText(window, font, text.str(), 13, pal::TEXT_MAIN, 25.0f, labelY + 25.0f);
            }
            {
                std::ostringstream text;
                text << "v=(" << std::fixed << std::setprecision(6)
                     << std::setw(10) << body.v.x << ", " << std::setw(10) << body.v.y << ", " << std::setw(10) << body.v.z << ')';
                drawText(window, font, text.str(), 13, sf::Color(164, 222, 255), 25.0f, labelY + 49.0f);
            }
        }

        // ===== centre: one view ============================================
        drawView(window, font, sim, viewIndex, zoom, VIEW_X, VIEW_Y, VIEW_W, VIEW_H);

        // ===== right sidebar: controls =================================
        drawRect(window, RIGHT_X, 0.0f, RIGHT_W, static_cast<float>(WIN_H), pal::SIDEBAR);
        drawRect(window, RIGHT_X, 0.0f, 1.0f, static_cast<float>(WIN_H), pal::PANEL_BORDER);

        drawText(window, font, "控制与输入", 20, pal::TEXT_MAIN, 1352.0f, 19.0f);
        drawText(window, font, "初始条件 · 视图 · 积分 · 导出", 12, pal::ACCENT, 1352.0f, 65.0f);
        drawHRule(window, 1352.0f, 98.0f, RIGHT_W - 40.0f, pal::PANEL_BORDER);

        drawText(window, font, "质量（太阳质量）", 13, pal::ACCENT_DIM, 1352.0f, 110.0f);
        drawTextRight(window, font, "光度（太阳光度）", 13, pal::ACCENT_DIM, 1832.0f, 110.0f);
        const char* massNames[3] = {"Star 1 m1", "Star 2 m2", "Star 3 m3"};
        const char* lumNames[3] = {"Star 1 L1", "Star 2 L2", "Star 3 L3"};
        for (int c = 0; c < 3; ++c) {
            drawTextCentered(window, font, massNames[c], 11, pal::TEXT_FAINT, colX[c] + boxW / 2.0f, 132.0f);
            boxes[c].draw(window);
            drawTextCentered(window, font, lumNames[c], 11, pal::TEXT_FAINT, colX[c] + boxW / 2.0f, 132.0f + EXTRA_Y);
            boxes[27 + c].draw(window);
        }
        drawHRule(window, 1352.0f, 190.0f + EXTRA_Y, RIGHT_W - 40.0f, pal::PANEL_BORDER);

        drawText(window, font, "初始条件（修改后按 Enter 应用）", 13, pal::ACCENT_DIM, 1352.0f, 206.0f + EXTRA_Y);
        const char* colNames[3] = {"x", "y", "z"};
        for (int c = 0; c < 3; ++c) {
            drawTextCentered(window, font, colNames[c], 11, pal::TEXT_FAINT, colX[c] + boxW / 2.0f, 226.0f + EXTRA_Y);
        }
        const char* shortNames[4] = {"S1", "S2", "S3", "P"};
        for (int b = 0; b < BODY_COUNT; ++b) {
            const float top = ROW_TOP + b * BODY_PITCH;
            drawText(window, font, std::string(shortNames[b]) + " r0", 13, pal::TEXT_DIM, 1352.0f, top + 8.0f);
            drawText(window, font, std::string(shortNames[b]) + " v0", 13, pal::TEXT_DIM, 1352.0f, top + ROW_PITCH + 8.0f);
        }
        for (int i = 0; i < 30; ++i) boxes[i].draw(window);
        for (int b = 0; b < BODY_COUNT; ++b) btnAuto[b].draw(window);
        btnShiftSpeed.draw(window);
        drawHRule(window, 1352.0f, 568.0f + EXTRA_Y, RIGHT_W - 40.0f, pal::PANEL_BORDER);

        drawText(window, font, "视图切换（V 键循环）", 13, pal::ACCENT_DIM, 1352.0f, 444.0f + LOWER_Y);
        btnViewXY.draw(window);
        btnViewXZ.draw(window);
        btnViewYZ.draw(window);
        drawHRule(window, 1352.0f, 526.0f + LOWER_Y, RIGHT_W - 40.0f, pal::PANEL_BORDER);

        drawText(window, font, "积分控制", 13, pal::ACCENT_DIM, 1352.0f, 546.0f + LOWER_Y);
        btnStart.draw(window);
        btnReset.draw(window);
        btnExport.draw(window);
        btnImport.draw(window);
        drawHRule(window, 1352.0f, 634.0f + LOWER_Y, RIGHT_W - 40.0f, pal::PANEL_BORDER);


        drawText(window, font, "数据导出", 13, pal::ACCENT_DIM, 1352.0f, 654.0f + LOWER_Y);
        {
            const bool exporting = exportFile.is_open();
            drawText(window, font, exporting ? "导出状态：开启（按步批量写入）" : "导出状态：关闭",
                     13, exporting ? pal::AMBER : pal::TEXT_DIM, 1352.0f, 692.0f + LOWER_Y);
        }
        {
            const bool exporting = exportFile.is_open();
            const std::string line = exportFileName.empty() ? "尚未导出任何文件" : ("文件：" + exportFileName);
            drawText(window, font, line, 11,
                     exporting ? pal::AMBER : (exportFileName.empty() ? pal::TEXT_FAINT : pal::TEXT_DIM),
                     1352.0f, 720.0f + LOWER_Y);
        }
        drawText(window, font, message, 12, messageIsError ? pal::RED : pal::GREEN, 1352.0f, 748.0f + LOWER_Y);

        window.display();
    }

    if (exportFile.is_open()) finishExport(false);
    return 0;
}
