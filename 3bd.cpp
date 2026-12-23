// ===========================================================================
//  3-D Kepler orbit viewer -- compact template version
//
//  One planet moves in the field of a fixed central body at the origin.  The
//  integrator is the 4th-order symplectic Yoshida composition (symplectic.h);
//  the state is three-dimensional (x, y, z).
//
//  Window layout
//    left sidebar  : live measurements only (time, energies, r, v, ...)
//    centre        : ONE orthographic view, switchable between XY, XZ and YZ
//    right sidebar : all inputs, buttons and status messages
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

namespace {

// ---------------------------------------------------------------------------
//  Window layout
// ---------------------------------------------------------------------------
const unsigned int WIN_W = 1240, WIN_H = 670;
const float LEFT_W = 250.0f, RIGHT_W = 340.0f, RIGHT_X = 900.0f;
const float VIEW_X = 266.0f, VIEW_Y = 52.0f, VIEW_W = 618.0f, VIEW_H = 596.0f;

// ---------------------------------------------------------------------------
//  Physics / numerical settings
// ---------------------------------------------------------------------------
const double MU = G;                         // central mass = 1 solar mass
const Vec3 DEFAULT_R(0.80, 0.50, 0.30);      // AU
const Vec3 DEFAULT_V(-2.60, 5.30, -1.90);    // AU/yr

// dt values in years (ascending).  Default: 2e-3 yr.
const double DT_VALUES[] = {
    1e-8, 2e-8, 5e-8, 1e-7, 2e-7, 5e-7, 1e-6, 2e-6, 5e-6, 1e-5,
    2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2
};
const int DT_COUNT = static_cast<int>(sizeof(DT_VALUES) / sizeof(DT_VALUES[0]));
const int DEFAULT_DT_INDEX = 16;             // 2e-3 yr

// Real seconds spent per integration step (ascending). Default: 5 ms.
const double SPEED_VALUES[] = {
    1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4,
    1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2
};
const int SPEED_COUNT = static_cast<int>(sizeof(SPEED_VALUES) / sizeof(SPEED_VALUES[0]));
const int DEFAULT_SPEED_INDEX = 11;          // 5e-3 s / step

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
    OrbitState state;
    Vec3 initialR, initialV;
    double dt = 2e-3;
    double t = 0.0;
    double energy0 = 0.0;
    long long steps = 0;
    bool running = false;
    bool diverged = false;

    Simulation() : state(DEFAULT_R, DEFAULT_V), initialR(DEFAULT_R), initialV(DEFAULT_V) { reset(); }

    double energy() const { return specific_energy(state.r, state.v, MU); }
    double absoluteError() const { return energy() - energy0; }

    double relativeError() const {
        const double delta = absoluteError();
        if (std::fabs(energy0) < 1e-30) return std::numeric_limits<double>::quiet_NaN();
        return delta / energy0;
    }

    void reset() {
        state = OrbitState(initialR, initialV);
        t = 0.0;
        steps = 0;
        energy0 = specific_energy(initialR, initialV, MU);
        running = false;
        diverged = false;
    }

    // One Yoshida4 step: only r, v, t and step count are updated.  No trail and
    // no energy history are stored.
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
    }
};

std::string formatInputValue(double value) {
    std::ostringstream oss;
    oss.unsetf(std::ios::floatfield);
    oss << std::setprecision(6) << value;
    return oss.str();
}

// Append one CSV row to the export batch buffer (only used while exporting).
void appendCsvRow(std::string& buffer, const Simulation& sim) {
    const double e = sim.energy();
    const double e0 = sim.energy0;
    const double absError = e - e0;
    const double relError = sim.relativeError();
    char row[512];
    const int n = std::snprintf(
        row, sizeof(row),
        "%lld,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.17g,%.17g,%.17g,%.17g,%.12g\n",
        sim.steps, sim.t,
        sim.state.r.x, sim.state.r.y, sim.state.r.z,
        sim.state.v.x, sim.state.v.y, sim.state.v.z,
        e, e0, absError, relError, sim.dt);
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

    drawText(target, font, def.title, 16, pal::ACCENT, x + 14.0f, y + 7.0f);
    drawTextRight(target, font, def.subtitle, 12, pal::TEXT_FAINT, x + w - 14.0f, y + 10.0f);
    drawHRule(target, x + 14.0f, y + 32.0f, w - 28.0f, pal::PANEL_BORDER);

    // Clip the plot to the panel below its header.
    const float clipTop = y + 33.0f;
    const float clipH = h - 33.0f;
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
    const double pixelsPerAU = 250.0 * zoom;

    // Thin axes through the fixed central body.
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

    // Axis hints in the corners of the plot area.
    drawText(target, font, def.verticalLabel, 11, pal::TEXT_FAINT, x + 12.0f, clipTop + 6.0f);
    drawTextRight(target, font, def.horizontalLabel, 11, pal::TEXT_FAINT, x + w - 12.0f, y + h - 22.0f);

    // Central body and planet: one plain disk each (no glow layers).
    drawDisk(target, cx, cy, 5.5f, sf::Color(255, 198, 105));
    const float px = cx + static_cast<float>(sim.state.r[def.horizontalAxis] * pixelsPerAU);
    const float py = cy - static_cast<float>(sim.state.r[def.verticalAxis] * pixelsPerAU);
    drawDisk(target, px, py, 6.0f, sf::Color(77, 203, 255));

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

} // namespace

// ===========================================================================
//  main
// ===========================================================================
int main(int argc, char** argv) {
    (void)argc;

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
    int dtIndex = DEFAULT_DT_INDEX;
    int speedIndex = DEFAULT_SPEED_INDEX;
    sim.dt = DT_VALUES[dtIndex];
    double speed = SPEED_VALUES[speedIndex];
    double zoom = 1.0;
    int viewIndex = 0;

    // ----- widgets (all on the right sidebar) ------------------------------
    Button btnStart(916.0f, 304.0f, 132.0f, 44.0f, 18, font, toSf("开始"), pal::BUTTON_PRIMARY);
    Button btnReset(1056.0f, 304.0f, 76.0f, 44.0f, 15, font, toSf("重置"), pal::BUTTON);
    Button btnExport(1140.0f, 304.0f, 80.0f, 44.0f, 14, font, toSf("导出"), pal::BUTTON);
    Button btnDtMinus(1112.0f, 362.0f, 50.0f, 30.0f, 18, font, toSf("-"), pal::BUTTON);
    Button btnDtPlus(1170.0f, 362.0f, 50.0f, 30.0f, 18, font, toSf("+"), pal::BUTTON);
    Button btnSpMinus(1112.0f, 402.0f, 50.0f, 30.0f, 18, font, toSf("-"), pal::BUTTON);
    Button btnSpPlus(1170.0f, 402.0f, 50.0f, 30.0f, 18, font, toSf("+"), pal::BUTTON);
    Button btnViewXY(916.0f, 218.0f, 96.0f, 34.0f, 14, font, toSf("XY 视图"), pal::BUTTON_PRIMARY);
    Button btnViewXZ(1020.0f, 218.0f, 96.0f, 34.0f, 14, font, toSf("XZ 视图"), pal::BUTTON);
    Button btnViewYZ(1124.0f, 218.0f, 96.0f, 34.0f, 14, font, toSf("YZ 视图"), pal::BUTTON);

    const float colX[3] = {974.0f, 1058.0f, 1142.0f};
    const float boxW = 78.0f, boxH = 26.0f;
    std::array<InputBox, 6> boxes;
    for (int i = 0; i < 6; ++i) {
        const float rowY = (i < 3) ? 114.0f : 146.0f;
        boxes[i] = InputBox(colX[i % 3], rowY, boxW, boxH, 13, font);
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
        for (int i = 0; i < 6; ++i) {
            const double value = (i < 3) ? sim.initialR[i] : sim.initialV[i - 3];
            boxes[i].setContent(toSf(formatInputValue(value)));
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
        exportFile << "step,t,x,y,z,vx,vy,vz,energy,energy0,abs_error,rel_error,dt\n";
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

    // Attach the six initial-condition fields. Indices 0..2 are r0, 3..5 are v0.
    for (int i = 0; i < 6; ++i) {
        boxes[i].onSubmit = [&, i](const sf::String& content) {
            double value = 0.0;
            if (!parseNumber(content, value)) {
                setMessage("输入无效：请输入有限数字", true);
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
                setMessage("输入无效：初始半径需 > 0.02 AU", true);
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

            if (exportFile.is_open()) finishExport(false);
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
                if (mx >= static_cast<int>(VIEW_X) && mx < static_cast<int>(VIEW_X + VIEW_W) &&
                    my >= static_cast<int>(VIEW_Y) && my < static_cast<int>(VIEW_Y + VIEW_H)) {
                    zoom *= std::pow(1.1, static_cast<double>(event.mouseWheelScroll.delta));
                    zoom = std::max(0.35, std::min(2.5, zoom));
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
        } else {
            accum = 0.0;
        }

        if (!sim.running) {
            for (InputBox& box : boxes) box.update();
        }

        // ----- draw ---------------------------------------------------------
        window.clear(pal::BG);

        // ===== left sidebar: measurements only =============================
        drawRect(window, 0.0f, 0.0f, LEFT_W, static_cast<float>(WIN_H), pal::SIDEBAR);
        drawRect(window, LEFT_W - 1.0f, 0.0f, 1.0f, static_cast<float>(WIN_H), pal::PANEL_BORDER);

        drawText(window, font, "实时测量值", 20, pal::TEXT_MAIN, 18.0f, 13.0f);
        drawText(window, font, "固定中心天体 · 三维轨道", 12, pal::ACCENT, 18.0f, 44.0f);
        drawHRule(window, 18.0f, 66.0f, LEFT_W - 36.0f, pal::PANEL_BORDER);

        drawText(window, font, "时间与能量", 13, pal::ACCENT_DIM, 18.0f, 78.0f);

        const double e = sim.energy();
        const double absErr = e - sim.energy0;
        const double relErr = sim.relativeError();
        const float VALUE_RIGHT = LEFT_W - 18.0f;

        {
            std::ostringstream text;
            text << std::fixed << std::setprecision(6) << sim.t << " yr";
            drawText(window, font, "时间 t", 14, pal::TEXT_DIM, 18.0f, 104.0f);
            drawTextRight(window, font, text.str(), 15, pal::TEXT_MAIN, VALUE_RIGHT, 103.0f);
        }
        {
            std::ostringstream text;
            text << std::fixed << std::setprecision(8) << e;
            drawText(window, font, "能量 E", 14, pal::TEXT_DIM, 18.0f, 130.0f);
            drawTextRight(window, font, text.str(), 15, pal::TEXT_MAIN, VALUE_RIGHT, 129.0f);
        }
        {
            const bool warn = std::isfinite(relErr) && std::fabs(relErr) > 1e-3;
            drawText(window, font, "能量绝对误差 ΔE", 13, pal::TEXT_DIM, 18.0f, 156.0f);
            drawTextRight(window, font, formatError(absErr), 14, warn ? pal::RED : pal::GREEN, VALUE_RIGHT, 155.0f);
            drawText(window, font, "能量相对误差 ΔE/E0", 13, pal::TEXT_DIM, 18.0f, 182.0f);
            drawTextRight(window, font, formatError(relErr), 14, warn ? pal::RED : pal::GREEN, VALUE_RIGHT, 181.0f);
        }
        drawHRule(window, 18.0f, 204.0f, LEFT_W - 36.0f, pal::PANEL_BORDER);

        drawText(window, font, "位置 r  (AU)", 13, pal::ACCENT_DIM, 18.0f, 216.0f);
        const char* posNames[3] = {"x", "y", "z"};
        for (int k = 0; k < 3; ++k) {
            std::ostringstream text;
            text << std::fixed << std::setprecision(6) << sim.state.r[k];
            drawText(window, font, posNames[k], 15, pal::TEXT_DIM, 18.0f, 244.0f + 24.0f * k);
            drawTextRight(window, font, text.str(), 14, pal::TEXT_MAIN, VALUE_RIGHT, 243.0f + 24.0f * k);
        }
        drawHRule(window, 18.0f, 310.0f, LEFT_W - 36.0f, pal::PANEL_BORDER);

        drawText(window, font, "速度 v  (AU/yr)", 13, pal::ACCENT_DIM, 18.0f, 322.0f);
        const char* velNames[3] = {"vx", "vy", "vz"};
        for (int k = 0; k < 3; ++k) {
            std::ostringstream text;
            text << std::fixed << std::setprecision(6) << sim.state.v[k];
            drawText(window, font, velNames[k], 15, pal::TEXT_DIM, 18.0f, 350.0f + 24.0f * k);
            drawTextRight(window, font, text.str(), 14, sf::Color(164, 222, 255), VALUE_RIGHT, 349.0f + 24.0f * k);
        }
        drawHRule(window, 18.0f, 416.0f, LEFT_W - 36.0f, pal::PANEL_BORDER);

        drawText(window, font, "轨道即时量", 13, pal::ACCENT_DIM, 18.0f, 428.0f);
        {
            std::ostringstream text;
            text << std::fixed << std::setprecision(6) << sim.state.r.length() << " AU";
            drawText(window, font, "半径 |r|", 13, pal::TEXT_DIM, 18.0f, 454.0f);
            drawTextRight(window, font, text.str(), 14, pal::TEXT_MAIN, VALUE_RIGHT, 453.0f);
        }
        {
            std::ostringstream text;
            text << std::fixed << std::setprecision(6) << sim.state.v.length() << " AU/yr";
            drawText(window, font, "速率 |v|", 13, pal::TEXT_DIM, 18.0f, 478.0f);
            drawTextRight(window, font, text.str(), 14, pal::TEXT_MAIN, VALUE_RIGHT, 477.0f);
        }
        {
            drawText(window, font, "积分步数", 13, pal::TEXT_DIM, 18.0f, 502.0f);
            drawTextRight(window, font, std::to_string(sim.steps), 14, pal::TEXT_MAIN, VALUE_RIGHT, 501.0f);
        }

        drawHRule(window, 18.0f, 522.0f, LEFT_W - 36.0f, pal::PANEL_BORDER);
        drawText(window, font, "单位：AU、yr、M_sun", 12, pal::TEXT_DIM, 18.0f, 538.0f);
        drawText(window, font, "中心天体固定于坐标原点", 12, pal::TEXT_DIM, 18.0f, 558.0f);
        drawText(window, font, "Yoshida4 · 每步 4 次引力计算", 12, pal::TEXT_DIM, 18.0f, 578.0f);

        // ===== centre: one view ============================================
        drawText(window, font, "轨道投影视图", 18, pal::TEXT_MAIN, VIEW_X, 12.0f);
        {
            std::ostringstream osZoom;
            osZoom << "缩放 " << std::fixed << std::setprecision(0) << zoom * 100.0 << "% · 滚轮缩放";
            drawTextRight(window, font, osZoom.str(), 12, pal::TEXT_DIM, VIEW_X + VIEW_W, 17.0f);
        }
        drawView(window, font, sim, viewIndex, zoom, VIEW_X, VIEW_Y, VIEW_W, VIEW_H);

        // ===== right sidebar: all controls =================================
        drawRect(window, RIGHT_X, 0.0f, RIGHT_W, static_cast<float>(WIN_H), pal::SIDEBAR);
        drawRect(window, RIGHT_X, 0.0f, 1.0f, static_cast<float>(WIN_H), pal::PANEL_BORDER);

        drawText(window, font, "控制与输入", 20, pal::TEXT_MAIN, 916.0f, 13.0f);
        drawText(window, font, "初始条件 · 视图 · 积分 · 导出", 12, pal::ACCENT, 916.0f, 44.0f);
        drawHRule(window, 916.0f, 66.0f, RIGHT_W - 32.0f, pal::PANEL_BORDER);

        drawText(window, font, "初始条件（修改后按 Enter 应用）", 13, pal::ACCENT_DIM, 916.0f, 78.0f);
        const char* colNames[3] = {"x", "y", "z"};
        for (int c = 0; c < 3; ++c) {
            drawTextCentered(window, font, colNames[c], 11, pal::TEXT_FAINT, colX[c] + boxW / 2.0f, 98.0f);
        }
        drawText(window, font, "位置 r0", 13, pal::TEXT_DIM, 916.0f, 119.0f);
        drawText(window, font, "速度 v0", 13, pal::TEXT_DIM, 916.0f, 151.0f);
        for (int i = 0; i < 6; ++i) boxes[i].draw(window);
        drawHRule(window, 916.0f, 184.0f, RIGHT_W - 32.0f, pal::PANEL_BORDER);

        drawText(window, font, "视图切换（V 键循环）", 13, pal::ACCENT_DIM, 916.0f, 196.0f);
        btnViewXY.draw(window);
        btnViewXZ.draw(window);
        btnViewYZ.draw(window);
        drawHRule(window, 916.0f, 268.0f, RIGHT_W - 32.0f, pal::PANEL_BORDER);

        drawText(window, font, "积分控制", 13, pal::ACCENT_DIM, 916.0f, 280.0f);
        btnStart.draw(window);
        btnReset.draw(window);
        btnExport.draw(window);
        {
            std::ostringstream osDt, osSp;
            osDt << std::scientific << std::setprecision(3) << sim.dt << " yr";
            osSp << std::scientific << std::setprecision(3) << speed << " s";
            drawText(window, font, "步长 dt", 13, pal::TEXT_DIM, 916.0f, 369.0f);
            drawText(window, font, osDt.str(), 13, pal::TEXT_MAIN, 980.0f, 369.0f);
            drawText(window, font, "每步用时", 13, pal::TEXT_DIM, 916.0f, 409.0f);
            drawText(window, font, osSp.str(), 13, pal::TEXT_MAIN, 980.0f, 409.0f);
        }
        btnDtMinus.draw(window);
        btnDtPlus.draw(window);
        btnSpMinus.draw(window);
        btnSpPlus.draw(window);
        drawHRule(window, 916.0f, 444.0f, RIGHT_W - 32.0f, pal::PANEL_BORDER);

        drawText(window, font, "数据导出", 13, pal::ACCENT_DIM, 916.0f, 456.0f);
        {
            const bool exporting = exportFile.is_open();
            drawText(window, font, exporting ? "导出状态：开启（按步批量写入）" : "导出状态：关闭",
                     13, exporting ? pal::AMBER : pal::TEXT_DIM, 916.0f, 482.0f);
        }
        {
            const bool exporting = exportFile.is_open();
            const std::string line = exportFileName.empty() ? "尚未导出任何文件" : ("文件：" + exportFileName);
            drawText(window, font, line, 11,
                     exporting ? pal::AMBER : (exportFileName.empty() ? pal::TEXT_FAINT : pal::TEXT_DIM),
                     916.0f, 504.0f);
        }
        drawText(window, font, message, 12, messageIsError ? pal::RED : pal::GREEN, 916.0f, 524.0f);

        drawHRule(window, 916.0f, 544.0f, RIGHT_W - 32.0f, pal::PANEL_BORDER);
        drawText(window, font, "空格：开始 / 暂停    R：重置", 11, pal::TEXT_DIM, 916.0f, 556.0f);
        drawText(window, font, "V：切换视图    滚轮：缩放视图", 11, pal::TEXT_DIM, 916.0f, 574.0f);
        drawText(window, font, "导出开启后逐步写入 orbit_data_*.csv", 11, pal::TEXT_DIM, 916.0f, 592.0f);
        drawText(window, font, "正常模拟不存历史，只保留当前状态", 11, pal::TEXT_FAINT, 916.0f, 610.0f);

        window.display();
    }

    if (exportFile.is_open()) finishExport(false);
    return 0;
}
