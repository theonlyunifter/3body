// ===========================================================================
//  3-D Kepler orbit viewer
//
//  A single planet moves in the gravitational field of a fixed central body
//  at the origin.  The integrator is the 4th-order symplectic Yoshida
//  composition (see symplectic.h); the state is 3-dimensional (x, y, z).
//
//  The window shows three orthographic views of the same orbit
//    XY : top view    (looking along -z)
//    XZ : front view  (looking along -y)
//    YZ : side view   (looking along -x)
//  plus a live plot of the relative energy error |dE/E0|.
// ===========================================================================

#include <SFML/Graphics.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "3bdgraph.h"
#include "constcal.h"
#include "symplectic.h"

namespace {

// ---------------------------------------------------------------------------
//  Window layout (a 1280x720 desktop fits a 1240x670 client area).
// ---------------------------------------------------------------------------
const unsigned int WIN_W = 1240, WIN_H = 670;
const float LEFT_W = 320.0f;
const float VIEW_X = 336.0f, VIEW_Y = 48.0f, VIEW_W = 284.0f, VIEW_H = 292.0f;
const float VIEW_GAP = 14.0f;
const float VIEWS_TOTAL_W = 3.0f * VIEW_W + 2.0f * VIEW_GAP; // 880
const float CHART_X = VIEW_X;
const float CHART_Y = VIEW_Y + VIEW_H + 16.0f;               // 356
const float CHART_W = VIEWS_TOTAL_W;
const float CHART_H = WIN_H - CHART_Y - 14.0f;               // 300

// ---------------------------------------------------------------------------
//  Physics / numerical settings
// ---------------------------------------------------------------------------
const double MU = G;                 // central mass = 1 solar mass
const Vec3 DEFAULT_R(0.80, 0.50, 0.30);    // AU
const Vec3 DEFAULT_V(-2.60, 5.30, -1.90);  // AU/yr

// dt values in years (ascending).  Default: 2e-3 yr.
const double DT_VALUES[] = {
    1e-8, 2e-8, 5e-8, 1e-7, 2e-7, 5e-7, 1e-6, 2e-6, 5e-6, 1e-5,
    2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2
};
const int DT_COUNT = static_cast<int>(sizeof(DT_VALUES) / sizeof(DT_VALUES[0]));
const int DEFAULT_DT_INDEX = 16;     // 2e-3 yr

// Real seconds spent per integration step (ascending). Default: 5 ms.
const double SPEED_VALUES[] = {
    1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4,
    1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2
};
const int SPEED_COUNT = static_cast<int>(sizeof(SPEED_VALUES) / sizeof(SPEED_VALUES[0]));
const int DEFAULT_SPEED_INDEX = 11;  // 5e-3 s / step

const double TRAIL_SPACING = 0.0025; // AU between stored trail points
const std::size_t TRAIL_MAX = 12000;
const std::size_t ENERGY_HISTORY_MAX = 3000;
const int MAX_STEPS_PER_FRAME = 200000;

// ---------------------------------------------------------------------------
//  Colour palette
// ---------------------------------------------------------------------------
namespace pal {
const sf::Color BG(8, 12, 22);
const sf::Color SIDEBAR(14, 20, 35);
const sf::Color PANEL(13, 20, 35);
const sf::Color PLOT_BG(8, 14, 26);
const sf::Color PANEL_BORDER(38, 56, 86);
const sf::Color GRID(29, 45, 70);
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

void drawHRule(sf::RenderTarget& target, float x, float y, float w, sf::Color color, float thickness = 1.0f) {
    drawRect(target, x, y, w, thickness, color);
}

// ---------------------------------------------------------------------------
//  Simulation state
// ---------------------------------------------------------------------------
struct EnergySample {
    double t;
    double relativeError;
};

struct Simulation {
    OrbitState state;
    Vec3 initialR, initialV;
    double dt = 2e-3;
    double t = 0.0;
    double energy0 = 0.0;
    long long steps = 0;
    bool running = false;
    bool diverged = false;
    std::deque<Vec3> trail;
    std::vector<EnergySample> energyHistory;
    int energyEvery = 1;

    Simulation() : state(DEFAULT_R, DEFAULT_V), initialR(DEFAULT_R), initialV(DEFAULT_V) { reset(); }

    double energy() const { return specific_energy(state.r, state.v, MU); }

    double relativeError() const {
        const double e = energy();
        if (std::fabs(energy0) < 1e-14) return e - energy0; // E0 ~ 0: show absolute error
        return (e - energy0) / energy0;
    }

    void reset() {
        state = OrbitState(initialR, initialV);
        t = 0.0;
        steps = 0;
        energy0 = specific_energy(initialR, initialV, MU);
        running = false;
        diverged = false;
        trail.clear();
        trail.push_back(initialR);
        energyHistory.clear();
        energyEvery = 1;
    }

    void advance() {
        OrbitState next = state;
        symplectic::yoshida4_step(next, dt, MU);
        if (!(std::isfinite(next.r.x) && std::isfinite(next.r.y) && std::isfinite(next.r.z) &&
              std::isfinite(next.v.x) && std::isfinite(next.v.y) && std::isfinite(next.v.z))) {
            diverged = true;
            running = false;
            return;
        }
        state = next;
        t += dt;
        ++steps;

        if (trail.empty() || (state.r - trail.back()).length_squared() >= TRAIL_SPACING * TRAIL_SPACING) {
            trail.push_back(state.r);
            if (trail.size() > TRAIL_MAX) trail.pop_front();
        }

        const double rel = relativeError();
        if (steps % energyEvery == 0) energyHistory.push_back({t, rel});
        if (energyHistory.size() >= ENERGY_HISTORY_MAX) {
            std::vector<EnergySample> compacted;
            compacted.reserve(energyHistory.size() / 2 + 1);
            for (std::size_t i = 0; i < energyHistory.size(); i += 2) compacted.push_back(energyHistory[i]);
            energyHistory.swap(compacted);
            energyEvery *= 2;
        }
    }
};

// ---------------------------------------------------------------------------
//  Three orthographic views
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

void drawCircle(sf::RenderTarget& target, float cx, float cy, float radius, sf::Color color) {
    sf::CircleShape circle(radius, 48);
    circle.setOrigin(radius, radius);
    circle.setPosition(cx, cy);
    circle.setFillColor(color);
    target.draw(circle);
}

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

    drawText(target, font, def.title, 15, pal::ACCENT, x + 12.0f, y + 7.0f);
    drawTextRight(target, font, def.subtitle, 11, pal::TEXT_FAINT, x + w - 12.0f, y + 11.0f);
    drawHRule(target, x + 12.0f, y + 30.0f, w - 24.0f, pal::PANEL_BORDER);

    // Clip all drawing of this view to the plot part of its panel.
    const float clipTop = y + 31.0f;
    const float clipH = h - 31.0f;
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
    const double pixelsPerAU = 108.0 * zoom;

    // Axes through the central body.
    {
        sf::VertexArray axes(sf::Lines, 4);
        axes[0].position = sf::Vector2f(cx - halfW, cy);
        axes[1].position = sf::Vector2f(cx + halfW, cy);
        axes[2].position = sf::Vector2f(cx, cy - halfH);
        axes[3].position = sf::Vector2f(cx, cy + halfH);
        for (std::size_t i = 0; i < 4; ++i) axes[i].color = pal::AXIS;
        target.draw(axes);
    }

    // Concentric reference circles (spacing 0.5 AU).
    {
        const float maxRadius = std::min(halfW, halfH);
        for (int i = 1; i <= 12; ++i) {
            const float radius = static_cast<float>(0.5 * i * pixelsPerAU);
            if (radius > maxRadius) break;
            sf::CircleShape circle(radius, 72);
            circle.setOrigin(radius, radius);
            circle.setPosition(cx, cy);
            circle.setFillColor(sf::Color::Transparent);
            circle.setOutlineThickness(1.0f);
            circle.setOutlineColor(pal::GRID);
            target.draw(circle);
        }
    }

    // Orbit trail projected onto this view.
    const std::deque<Vec3>& trail = sim.trail;
    if (trail.size() >= 2) {
        sf::VertexArray line(sf::LineStrip, trail.size());
        const std::size_t n = trail.size();
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3& p = trail[i];
            line[i].position = sf::Vector2f(
                cx + static_cast<float>(p[def.horizontalAxis] * pixelsPerAU),
                cy - static_cast<float>(p[def.verticalAxis] * pixelsPerAU));
            const float fade = static_cast<float>(i) / static_cast<float>(n - 1);
            line[i].color = sf::Color(72, 202, 255, static_cast<sf::Uint8>(14 + fade * 230.0f));
        }
        target.draw(line);
    }

    // Axis hints in the corners of the plot area.
    drawText(target, font, def.verticalLabel, 11, pal::TEXT_FAINT, x + 10.0f, clipTop + 5.0f);
    drawTextRight(target, font, def.horizontalLabel, 11, pal::TEXT_FAINT, x + w - 10.0f, y + h - 22.0f);

    // Central body (fixed at the origin, hence always at the view centre).
    drawCircle(target, cx, cy, 25.0f, sf::Color(255, 170, 62, 12));
    drawCircle(target, cx, cy, 14.0f, sf::Color(255, 178, 70, 28));
    drawCircle(target, cx, cy, 8.0f, sf::Color(255, 194, 92, 78));
    drawCircle(target, cx, cy, 4.2f, sf::Color(255, 226, 154));
    drawCircle(target, cx, cy, 2.1f, sf::Color(255, 248, 226));

    // Planet at its current (projected) position.
    const float px = cx + static_cast<float>(sim.state.r[def.horizontalAxis] * pixelsPerAU);
    const float py = cy - static_cast<float>(sim.state.r[def.verticalAxis] * pixelsPerAU);
    drawCircle(target, px, py, 13.0f, sf::Color(70, 200, 255, 26));
    drawCircle(target, px, py, 7.5f, sf::Color(75, 210, 255, 68));
    drawCircle(target, px, py, 4.5f, sf::Color(84, 220, 255));
    drawCircle(target, px, py, 1.9f, sf::Color(236, 252, 255));

    target.setView(target.getDefaultView());
}

// ---------------------------------------------------------------------------
//  Energy-error chart
// ---------------------------------------------------------------------------
void drawChart(sf::RenderTarget& target, const sf::Font& font, const Simulation& sim,
               float x, float y, float w, float h) {
    sf::RectangleShape panel(sf::Vector2f(w, h));
    panel.setPosition(x, y);
    panel.setFillColor(pal::PANEL);
    panel.setOutlineThickness(1.0f);
    panel.setOutlineColor(pal::PANEL_BORDER);
    target.draw(panel);

    const std::vector<EnergySample>& hist = sim.energyHistory;
    const bool hasData = !hist.empty();
    double maxAbs = 0.0;
    for (const EnergySample& sample : hist) maxAbs = std::max(maxAbs, std::fabs(sample.relativeError));

    drawText(target, font, "能量守恒诊断 · |ΔE/E0| 随 t (yr) 变化（对数纵轴）", 16, pal::TEXT_MAIN,
             x + 16.0f, y + 10.0f);
    drawText(target, font, "Yoshida4 辛算法：能量误差有界振荡，无长期漂移", 12, pal::TEXT_DIM,
             x + 16.0f, y + 35.0f);

    if (hasData) {
        std::ostringstream maxText;
        maxText << "max |ΔE/E0| = " << std::scientific << std::setprecision(3) << maxAbs;
        drawTextRight(target, font, maxText.str(), 13, pal::GREEN, x + w - 16.0f, y + 13.0f);
        std::ostringstream timeText;
        timeText << "t = " << std::fixed << std::setprecision(4) << sim.t << " yr";
        drawTextRight(target, font, timeText.str(), 12, pal::TEXT_DIM, x + w - 16.0f, y + 36.0f);
    } else {
        drawTextRight(target, font, "等待数据", 13, pal::TEXT_FAINT, x + w - 16.0f, y + 13.0f);
    }

    const float L = x + 74.0f;
    const float R = x + w - 22.0f;
    const float T = y + 62.0f;
    const float B = y + h - 44.0f;

    sf::RectangleShape plot(sf::Vector2f(R - L, B - T));
    plot.setPosition(L, T);
    plot.setFillColor(pal::PLOT_BG);
    plot.setOutlineThickness(1.0f);
    plot.setOutlineColor(pal::PANEL_BORDER);
    target.draw(plot);

    if (!hasData) {
        drawTextCentered(target, font, "开始模拟后，这里显示能量相对误差曲线", 14, pal::TEXT_FAINT,
                         (L + R) / 2.0f, T + (B - T) / 2.0f - 8.0f);
        drawTextRight(target, font, "t (yr)", 11, pal::TEXT_FAINT, R, B + 23.0f);
        return;
    }

    double minLog = 1e300, maxLog = -1e300;
    for (const EnergySample& sample : hist) {
        double a = std::max(std::fabs(sample.relativeError), 1e-18);
        double l = std::log10(a);
        if (!std::isfinite(l)) l = -18.0;
        minLog = std::min(minLog, l);
        maxLog = std::max(maxLog, l);
    }
    int eLo = static_cast<int>(std::floor(minLog));
    int eHi = static_cast<int>(std::ceil(maxLog));
    if (eHi - eLo < 2) eHi = eLo + 2;
    const double ySpan = static_cast<double>(eHi - eLo);
    const int yStep = std::max(1, static_cast<int>(std::ceil(ySpan / 5.0)));

    auto yPosition = [&](double logv) -> float {
        double frac = (logv - eLo) / ySpan;
        if (frac < 0.0) frac = 0.0;
        if (frac > 1.0) frac = 1.0;
        return static_cast<float>(B - frac * (B - T));
    };

    // Horizontal (decade) grid lines and labels.
    for (int e = eLo; e <= eHi; ++e) {
        if (e != eLo && e != eHi && ((e - eLo) % yStep) != 0) continue;
        const float gy = yPosition(static_cast<double>(e));
        drawRect(target, L, gy, R - L, 1.0f, pal::GRID);
        std::ostringstream label;
        label << "1e" << e;
        drawTextRight(target, font, label.str(), 11, pal::TEXT_FAINT, L - 10.0f, gy - 8.0f);
    }

    // x range and vertical grid lines.
    double tMax = hasData ? std::max(hist.back().t, sim.dt * 10.0) : 1.0;
    if (!(tMax > 0.0) || !std::isfinite(tMax)) tMax = 1.0;
    int decimals = 2 - static_cast<int>(std::floor(std::log10(tMax)));
    if (decimals < 0) decimals = 0;
    if (decimals > 6) decimals = 6;
    const int X_INTERVALS = 5;
    for (int i = 0; i <= X_INTERVALS; ++i) {
        const float px = L + (R - L) * (static_cast<float>(i) / X_INTERVALS);
        if (i > 0 && i < X_INTERVALS) drawRect(target, px, T, 1.0f, B - T, pal::GRID);
        const double tv = tMax * (static_cast<double>(i) / X_INTERVALS);
        std::ostringstream label;
        label << std::fixed << std::setprecision(decimals) << tv;
        drawTextCentered(target, font, label.str(), 11, pal::TEXT_FAINT, px, B + 6.0f);
    }
    drawTextRight(target, font, "t (yr)", 11, pal::TEXT_FAINT, R, B + 23.0f);

    // Trace (logarithm of |dE/E0|).
    sf::VertexArray trace(sf::LineStrip, hist.size());
    for (std::size_t i = 0; i < hist.size(); ++i) {
        const EnergySample& sample = hist[i];
        double tt = sample.t;
        if (!(tt > 0.0) || !std::isfinite(tt)) tt = 0.0;
        if (tt > tMax) tt = tMax;
        const float px = L + static_cast<float>((tt / tMax) * (R - L));
        const double a = std::max(std::fabs(sample.relativeError), 1e-18);
        const float py = yPosition(std::log10(a));
        trace[i].position = sf::Vector2f(px, py);
        trace[i].color = sf::Color(99, 232, 172, 225);
    }
    target.draw(trace);

    // Marker on the newest sample.
    if (!hist.empty()) {
        const EnergySample& last = hist.back();
        double tt = std::max(0.0, std::min(last.t, tMax));
        const float px = L + static_cast<float>((tt / tMax) * (R - L));
        const double a = std::max(std::fabs(last.relativeError), 1e-18);
        const float py = yPosition(std::log10(a));
        drawCircle(target, px, py, 5.0f, sf::Color(99, 232, 172, 55));
        drawCircle(target, px, py, 2.6f, sf::Color(170, 255, 213));
    }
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

std::string formatInputValue(double value) {
    std::ostringstream oss;
    oss.unsetf(std::ios::floatfield);
    oss << std::setprecision(6) << value;
    return oss.str();
}

void writeCsvRow(std::ostream& out, const Simulation& sim) {
    const double e = sim.energy();
    out << sim.steps << ','
        << std::setprecision(12) << sim.t << ','
        << sim.state.r.x << ',' << sim.state.r.y << ',' << sim.state.r.z << ','
        << sim.state.v.x << ',' << sim.state.v.y << ',' << sim.state.v.z << ','
        << std::setprecision(17) << e << ',' << sim.energy0 << ',' << sim.relativeError() << ','
        << std::setprecision(12) << sim.dt << '\n';
}

bool loadFont(sf::Font& font, const std::string& argv0) {
    std::vector<std::string> candidates;
    candidates.push_back("fzkt.ttf");
    const std::size_t slash = argv0.find_last_of("\\/");
    if (slash != std::string::npos) candidates.push_back(argv0.substr(0, slash + 1) + "fzkt.ttf");
    for (const std::string& path : candidates) {
        if (font.loadFromFile(path)) return true;
    }
    return false;
}

} // namespace

// ===========================================================================
//  main
// ===========================================================================
int main(int argc, char** argv) {
    (void)argc;

    sf::Font font;
    if (!loadFont(font, argc > 0 ? argv[0] : "")) {
        std::cerr << "Cannot load font fzkt.ttf (it should be next to the executable).\n";
        return 1;
    }

    sf::ContextSettings settings;
    settings.antialiasingLevel = 4;
    sf::RenderWindow window(sf::VideoMode(WIN_W, WIN_H),
                            toSf("三维天体运动模拟 · 四阶辛算法"),
                            sf::Style::Titlebar | sf::Style::Close, settings);
    {
        // Centre the viewer on the primary desktop so that it stays on a 1280x720 screen.
        const sf::VideoMode desktop = sf::VideoMode::getDesktopMode();
        const int px = std::max(0, (static_cast<int>(desktop.width) - static_cast<int>(WIN_W) - 4) / 2);
        const int py = std::max(0, (static_cast<int>(desktop.height) - static_cast<int>(WIN_H) - 40) / 2);
        window.setPosition(sf::Vector2i(px, py));
    }
    window.setFramerateLimit(60);
    window.setKeyRepeatEnabled(false);

    Simulation sim;
    int dtIndex = DEFAULT_DT_INDEX;
    int speedIndex = DEFAULT_SPEED_INDEX;
    sim.dt = DT_VALUES[dtIndex];
    double speed = SPEED_VALUES[speedIndex];
    double zoom = 1.0;

    // ----- widgets ---------------------------------------------------------
    Button btnStart(18.0f, 466.0f, 128.0f, 42.0f, 18, font, toSf("开始"), pal::BUTTON_PRIMARY);
    Button btnReset(154.0f, 466.0f, 66.0f, 42.0f, 15, font, toSf("重置"), pal::BUTTON);
    Button btnExport(228.0f, 466.0f, 74.0f, 42.0f, 14, font, toSf("导出"), pal::BUTTON);
    Button btnDtMinus(228.0f, 393.0f, 28.0f, 26.0f, 18, font, toSf("-"), pal::BUTTON);
    Button btnDtPlus(262.0f, 393.0f, 28.0f, 26.0f, 18, font, toSf("+"), pal::BUTTON);
    Button btnSpMinus(228.0f, 424.0f, 28.0f, 26.0f, 18, font, toSf("-"), pal::BUTTON);
    Button btnSpPlus(262.0f, 424.0f, 28.0f, 26.0f, 18, font, toSf("+"), pal::BUTTON);

    const float colX[3] = {72.0f, 147.0f, 222.0f};
    const float boxW = 70.0f, boxH = 26.0f;
    std::array<InputBox, 6> boxes;
    for (int i = 0; i < 6; ++i) {
        const float rowY = (i < 3) ? 303.0f : 334.0f;
        boxes[i] = InputBox(colX[i % 3], rowY, boxW, boxH, 13, font);
    }

    // ----- small state-holding variables for the UI ------------------------
    std::string message = "就绪 · 按空格开始模拟";
    bool messageIsError = false;
    std::ofstream exportFile;
    std::string exportFileName;

    sf::Clock frameClock;
    double accum = 0.0;

    auto setMessage = [&](const std::string& s, bool isError) {
        message = s;
        messageIsError = isError;
    };
    auto refreshInputBoxes = [&]() {
        for (int i = 0; i < 6; ++i) {
            const double value = (i < 3) ? sim.initialR[i] : sim.initialV[i - 3];
            boxes[i].setContent(toSf(formatInputValue(value)));
        }
    };
    auto setRunning = [&](bool run) {
        if (run && sim.diverged) sim.reset(); // allow a fresh start after a failed run
        sim.running = run;
        btnStart.setLabel(toSf(run ? "暂停" : "开始"));
        btnStart.setColor(run ? pal::BUTTON_PAUSE : pal::BUTTON_PRIMARY);
        for (InputBox& box : boxes) box.clearFocus();
        accum = 0.0;
        frameClock.restart();
        setMessage(run ? "正在模拟 · 空格暂停" : "已暂停 · 可编辑初始条件或步长", false);
    };
    auto applyReset = [&]() {
        sim.reset();
        setRunning(false);
        setMessage("已重置到初始条件", false);
    };
    auto toggleExport = [&]() {
        if (exportFile.is_open()) {
            exportFile.close();
            btnExport.setLabel(toSf("导出"));
            btnExport.setColor(pal::BUTTON);
            setMessage("导出完成：" + exportFileName, false);
            return;
        }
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
        exportFile << "step,t,x,y,z,vx,vy,vz,energy,energy0,rel_error,dt\n";
        btnExport.setLabel(toSf("停止"));
        btnExport.setColor(pal::BUTTON_EXPORT_ON);
        setMessage("正在导出：" + exportFileName, false);
    };

    // Attach the six initial-condition fields. Indices 0..2 are r0, 3..5 are v0.
    for (int i = 0; i < 6; ++i) {
        boxes[i].onSubmit = [&, i](const sf::String& content) {
            double value = 0.0;
            if (!parseNumber(content, value)) {
                setMessage("输入无效：请输入一个有限数字", true);
                refreshInputBoxes();
                boxes[i].clearFocus();
                return;
            }
            Vec3 r = sim.initialR;
            Vec3 v = sim.initialV;
            if (i < 3) r[i] = value;
            else v[i - 3] = value;

            const double radius = r.length();
            if (!std::isfinite(radius) || radius < 0.02) {
                setMessage("输入无效：初始半径需大于 0.02 AU", true);
                refreshInputBoxes();
                boxes[i].clearFocus();
                return;
            }
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
                setMessage("输入无效：速度必须是有限数字", true);
                refreshInputBoxes();
                boxes[i].clearFocus();
                return;
            }

            sim.initialR = r;
            sim.initialV = v;
            sim.reset();
            setRunning(false);
            refreshInputBoxes();
            setMessage("初始条件已应用，模拟已重置", false);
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
                if (mx >= static_cast<int>(VIEW_X) && mx < static_cast<int>(VIEW_X + VIEWS_TOTAL_W) &&
                    my >= static_cast<int>(VIEW_Y) && my < static_cast<int>(VIEW_Y + VIEW_H)) {
                    zoom *= std::pow(1.1, static_cast<double>(event.mouseWheelScroll.delta));
                    zoom = std::max(0.35, std::min(3.5, zoom));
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
                }
            }

            if (event.type == sf::Event::MouseButtonPressed) {
                if (btnStart.isClicked(event)) {
                    setRunning(!sim.running);
                } else if (btnReset.isClicked(event)) {
                    applyReset();
                } else if (btnExport.isClicked(event)) {
                    toggleExport();
                } else if (btnDtMinus.isClicked(event)) {
                    if (dtIndex > 0) {
                        --dtIndex;
                        sim.dt = DT_VALUES[dtIndex];
                        std::ostringstream oss;
                        oss << "步长 dt = " << std::scientific << std::setprecision(2) << sim.dt << " yr";
                        setMessage(oss.str(), false);
                    }
                } else if (btnDtPlus.isClicked(event)) {
                    if (dtIndex < DT_COUNT - 1) {
                        ++dtIndex;
                        sim.dt = DT_VALUES[dtIndex];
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
                if (exportFile.is_open() && !sim.diverged) writeCsvRow(exportFile, sim);
                if (sim.diverged) {
                    setRunning(false);
                    setMessage("数值发散：已停止，请重置或减小步长", true);
                    break;
                }
            }
            if (stepsThisFrame >= MAX_STEPS_PER_FRAME) accum = 0.0; // drop an unattainable backlog
            if (exportFile.is_open()) exportFile.flush();
        } else {
            accum = 0.0;
        }

        if (!sim.running) {
            for (InputBox& box : boxes) box.update();
        }

        // ----- draw ---------------------------------------------------------
        window.clear(pal::BG);

        // Left sidebar.
        drawRect(window, 0.0f, 0.0f, LEFT_W, static_cast<float>(WIN_H), pal::SIDEBAR);
        drawRect(window, LEFT_W - 1.0f, 0.0f, 1.0f, static_cast<float>(WIN_H), pal::PANEL_BORDER);

        drawText(window, font, "三维天体运动模拟", 26, pal::TEXT_MAIN, 18.0f, 12.0f);
        drawText(window, font, "固定中心天体 · 四阶辛算法 Yoshida4", 12, pal::ACCENT, 18.0f, 50.0f);
        drawHRule(window, 18.0f, 72.0f, LEFT_W - 36.0f, pal::PANEL_BORDER);

        drawText(window, font, "实时状态", 13, pal::ACCENT_DIM, 18.0f, 80.0f);

        const double e = sim.energy();
        const double rel = sim.relativeError();
        const double displayRel = (std::fabs(rel) < 1e-30) ? 0.0 : rel;
        std::ostringstream osTime, osEnergy, osRel;
        osTime << std::fixed << std::setprecision(6) << sim.t << " yr";
        osEnergy << std::fixed << std::setprecision(8) << e;
        osRel << std::scientific << std::setprecision(3) << displayRel;
        const float VALUE_X = 138.0f;
        drawText(window, font, "时间 t", 14, pal::TEXT_DIM, 18.0f, 100.0f);
        drawText(window, font, osTime.str(), 14, pal::TEXT_MAIN, VALUE_X, 100.0f);
        drawText(window, font, "能量 E", 14, pal::TEXT_DIM, 18.0f, 122.0f);
        drawText(window, font, osEnergy.str(), 14, pal::TEXT_MAIN, VALUE_X, 122.0f);
        drawText(window, font, "相对误差 ΔE/E0", 13, pal::TEXT_DIM, 18.0f, 144.0f);
        drawText(window, font, osRel.str(), 14,
                 (std::fabs(rel) > 1e-3 ? pal::RED : pal::GREEN), VALUE_X, 143.0f);
        drawHRule(window, 18.0f, 166.0f, LEFT_W - 36.0f, pal::PANEL_BORDER);

        drawText(window, font, "位置与速度（AU，AU/yr）", 13, pal::ACCENT_DIM, 18.0f, 174.0f);
        const char* posNames[3] = {"x", "y", "z"};
        const char* velNames[3] = {"vx", "vy", "vz"};
        for (int k = 0; k < 3; ++k) {
            const float rowY = 194.0f + 22.0f * k;
            std::ostringstream osP, osV;
            osP << std::fixed << std::setprecision(5) << sim.state.r[k];
            osV << std::fixed << std::setprecision(5) << sim.state.v[k];
            drawText(window, font, posNames[k], 15, pal::TEXT_DIM, 18.0f, rowY);
            drawText(window, font, osP.str(), 14, pal::TEXT_MAIN, 46.0f, rowY);
            drawText(window, font, velNames[k], 15, pal::TEXT_DIM, 164.0f, rowY);
            drawText(window, font, osV.str(), 14, sf::Color(164, 222, 255), 196.0f, rowY);
        }
        drawHRule(window, 18.0f, 262.0f, LEFT_W - 36.0f, pal::PANEL_BORDER);

        drawText(window, font, "初始条件（编辑后按回车应用）", 13, pal::ACCENT_DIM, 18.0f, 270.0f);
        drawTextCentered(window, font, "x", 11, pal::TEXT_FAINT, colX[0] + boxW / 2.0f, 291.0f);
        drawTextCentered(window, font, "y", 11, pal::TEXT_FAINT, colX[1] + boxW / 2.0f, 291.0f);
        drawTextCentered(window, font, "z", 11, pal::TEXT_FAINT, colX[2] + boxW / 2.0f, 291.0f);
        drawText(window, font, "位置 r0", 13, pal::TEXT_DIM, 18.0f, 308.0f);
        drawText(window, font, "速度 v0", 13, pal::TEXT_DIM, 18.0f, 339.0f);
        for (int i = 0; i < 6; ++i) boxes[i].draw(window);
        drawHRule(window, 18.0f, 366.0f, LEFT_W - 36.0f, pal::PANEL_BORDER);

        drawText(window, font, "积分步长与演示速度", 13, pal::ACCENT_DIM, 18.0f, 374.0f);
        drawText(window, font, "步长 dt", 13, pal::TEXT_DIM, 18.0f, 397.0f);
        drawText(window, font, "每步用时", 13, pal::TEXT_DIM, 18.0f, 428.0f);
        {
            std::ostringstream osDt, osSp;
            osDt << std::scientific << std::setprecision(3) << sim.dt << " yr";
            osSp << std::scientific << std::setprecision(3) << speed << " s";
            drawText(window, font, osDt.str(), 13, pal::TEXT_MAIN, 84.0f, 397.0f);
            drawText(window, font, osSp.str(), 13, pal::TEXT_MAIN, 84.0f, 428.0f);
        }
        btnDtMinus.draw(window);
        btnDtPlus.draw(window);
        btnSpMinus.draw(window);
        btnSpPlus.draw(window);
        drawHRule(window, 18.0f, 456.0f, LEFT_W - 36.0f, pal::PANEL_BORDER);

        btnStart.draw(window);
        btnReset.draw(window);
        btnExport.draw(window);

        drawText(window, font, "算法与提示", 13, pal::ACCENT_DIM, 18.0f, 521.0f);
        drawText(window, font, "Yoshida 四阶辛算法，每步 4 次引力计算", 12, pal::TEXT_DIM, 18.0f, 541.0f);
        drawText(window, font, "H = |v|^2 / 2 - G M / |r|", 12, pal::TEXT_DIM, 18.0f, 559.0f);
        drawText(window, font, "固定中心天体 M = 1 M_sun，位于坐标原点", 12, pal::TEXT_DIM, 18.0f, 577.0f);
        drawText(window, font, "三视图：滚轮缩放；空格：开始 / 暂停；R：重置", 12, pal::TEXT_DIM, 18.0f, 595.0f);
        drawText(window, font, message, 12, messageIsError ? pal::RED : pal::GREEN, 18.0f, 620.0f);

        // Right-hand heading.
        drawText(window, font, "三维轨道的三视图（正交投影）", 18, pal::TEXT_MAIN, VIEW_X, 12.0f);
        {
            std::ostringstream osZoom;
            osZoom << "缩放 " << std::fixed << std::setprecision(0) << zoom * 100.0 << "% · 滚轮缩放";
            drawTextRight(window, font, osZoom.str(), 12, pal::TEXT_DIM, VIEW_X + VIEWS_TOTAL_W, 17.0f);
        }

        for (int i = 0; i < 3; ++i) {
            drawView(window, font, sim, i, zoom,
                     VIEW_X + i * (VIEW_W + VIEW_GAP), VIEW_Y, VIEW_W, VIEW_H);
        }
        drawChart(window, font, sim, CHART_X, CHART_Y, CHART_W, CHART_H);

        window.display();
    }

    if (exportFile.is_open()) exportFile.close();
    return 0;
}
