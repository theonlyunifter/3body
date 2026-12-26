#ifndef INPUT_WINDOW_H
#define INPUT_WINDOW_H

// Separate input window, owned by its own thread.
//
// The simulation window keeps only a read-only view of the initial conditions.
// This window owns editable copies of the three masses, three luminosities and
// the four (r, v) pairs.  Its "传递参数" button posts a complete snapshot to the
// simulation thread; the simulation thread consumes snapshots at a frame
// boundary, so the two SFML windows never touch each other's objects directly.

#include "../univ/3bdgraph.h"
#include "../univ/threebody.h"
#include "../univ/thermal.h"

#include <SFML/Graphics.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace inputwin {

struct Snapshot {
    ThreeMasses mass;
    ThreeLuminosities luminosity;
    ThreeBodyState state;
};

inline Snapshot makeSnapshot(const ThreeMasses& mass, const ThreeLuminosities& luminosity,
                             const ThreeBodyState& state) {
    Snapshot s;
    s.mass = mass;
    s.luminosity = luminosity;
    s.state = state;
    return s;
}

class Bridge;

inline int runInputWindow(Bridge& bridge, const std::string& argv0);

class Bridge {
public:
    explicit Bridge(const Snapshot& initial) : authoritative_(initial) {}

    Bridge(const Bridge&) = delete;
    Bridge& operator=(const Bridge&) = delete;

    ~Bridge() {
        stop();
        join();
    }

    void start(const std::string& argv0) {
        if (thread_.joinable()) return;
        thread_ = std::thread([this, argv0]() { runInputWindow(*this, argv0); });
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }

    void join() {
        if (thread_.joinable()) thread_.join();
    }

    // Simulation thread: take the newest pending snapshot, if one exists.
    bool takePending(Snapshot& out) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!hasPending_) return false;
        out = pending_;
        hasPending_ = false;
        return true;
    }

    // Simulation thread: replace the authoritative copy after an import.
    void publishAuthoritative(const Snapshot& snapshot) {
        std::lock_guard<std::mutex> lock(mutex_);
        authoritative_ = snapshot;
        ++version_;
        hasPending_ = false; // a snapshot from before the import is stale
    }

    // Input thread: get the latest authoritative snapshot when its version
    // differs from the one this window has already displayed.
    bool latestChanged(unsigned long long seenVersion, Snapshot& out,
                       unsigned long long& outVersion) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (version_ == seenVersion) return false;
        out = authoritative_;
        outVersion = version_;
        return true;
    }

    bool stopRequested() {
        std::lock_guard<std::mutex> lock(mutex_);
        return stop_;
    }

    // Input thread: post the edited snapshot for the simulation thread.
    void submit(const Snapshot& snapshot) {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_ = snapshot;
        hasPending_ = true;
    }

private:
    std::mutex mutex_;
    Snapshot authoritative_;
    unsigned long long version_ = 1;
    Snapshot pending_;
    bool hasPending_ = false;
    bool stop_ = false;
    std::thread thread_;
};

namespace colours {
const sf::Color BG(8, 12, 22);
const sf::Color SIDEBAR(14, 20, 35);
const sf::Color PANEL_BORDER(38, 56, 86);
const sf::Color TEXT_MAIN(229, 238, 252);
const sf::Color TEXT_DIM(139, 154, 182);
const sf::Color TEXT_FAINT(94, 114, 144);
const sf::Color ACCENT(77, 203, 255);
const sf::Color ACCENT_DIM(100, 165, 232);
const sf::Color BUTTON(37, 55, 88);
const sf::Color BUTTON_PRIMARY(24, 128, 145);
} // namespace colours

inline sf::String toSf(const std::string& s) {
    return sf::String::fromUtf8(s.c_str(), s.c_str() + s.size());
}

inline sf::Text makeText(const sf::Font& font, const std::string& utf8, unsigned int size,
                         sf::Color color) {
    sf::Text text;
    text.setFont(font);
    text.setString(toSf(utf8));
    text.setCharacterSize(size);
    text.setFillColor(color);
    return text;
}

inline void drawText(sf::RenderTarget& target, const sf::Font& font, const std::string& s,
                     unsigned int size, sf::Color color, float x, float y) {
    sf::Text text = makeText(font, s, size, color);
    text.setPosition(x, y);
    target.draw(text);
}

inline void drawTextRight(sf::RenderTarget& target, const sf::Font& font, const std::string& s,
                          unsigned int size, sf::Color color, float rightX, float y) {
    sf::Text text = makeText(font, s, size, color);
    const sf::FloatRect bounds = text.getLocalBounds();
    text.setPosition(rightX - bounds.left - bounds.width, y);
    target.draw(text);
}

inline void drawTextCentered(sf::RenderTarget& target, const sf::Font& font, const std::string& s,
                             unsigned int size, sf::Color color, float centerX, float y) {
    sf::Text text = makeText(font, s, size, color);
    const sf::FloatRect bounds = text.getLocalBounds();
    text.setPosition(centerX - bounds.left - bounds.width / 2.0f, y);
    target.draw(text);
}

inline void drawRect(sf::RenderTarget& target, float x, float y, float w, float h,
                     sf::Color color) {
    sf::RectangleShape rect(sf::Vector2f(w, h));
    rect.setPosition(x, y);
    rect.setFillColor(color);
    target.draw(rect);
}

inline void drawHRule(sf::RenderTarget& target, float x, float y, float w, sf::Color color) {
    drawRect(target, x, y, w, 1.0f, color);
}

inline bool loadInputFont(sf::Font& font, const std::string& argv0) {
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

inline bool parseNumber(const sf::String& text, double& out) {
    const std::string s = text.toAnsiString();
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

inline std::string formatValue(double value, bool zeroSmall = false) {
    if (value == 0.0 || (zeroSmall && std::fabs(value) < 1e-14)) value = 0.0;
    std::ostringstream oss;
    oss.unsetf(std::ios::floatfield);
    oss << std::setprecision(10) << value;
    return oss.str();
}

struct Draft {
    ThreeMasses mass;
    ThreeLuminosities luminosity;
    ThreeBodyState state;
};

inline Draft draftFromSnapshot(const Snapshot& snapshot) {
    Draft draft;
    draft.mass = snapshot.mass;
    draft.luminosity = snapshot.luminosity;
    draft.state = snapshot.state;
    return draft;
}

inline bool isVectorField(int index) {
    return index >= 3 && index < 27;
}

inline double fieldValue(const Draft& draft, int index) {
    if (index < 3) return draft.mass[index];
    if (index >= 27) return draft.luminosity[index - 27];
    const int k = index - 3;
    const int body = k / 6;
    const int offset = k % 6;
    if (offset < 3) return draft.state.body[body].r[offset];
    return draft.state.body[body].v[offset - 3];
}

inline void setFieldValue(Draft& draft, int index, double value) {
    const int k = index - 3;
    const int body = k / 6;
    const int offset = k % 6;
    if (offset < 3) draft.state.body[body].r[offset] = value;
    else draft.state.body[body].v[offset - 3] = value;
}

// Read all boxes into a candidate draft.  An untouched box keeps the full
// double precision of the draft instead of being rounded through the ten
// displayed digits.
inline bool readEditedBoxes(const std::array<InputBox, 30>& boxes, const Draft& current,
                            Draft& out) {
    out = current;
    for (int i = 0; i < 30; ++i) {
        const sf::String& content = boxes[i].getContent();
        const std::string text = content.toAnsiString();
        if (text == formatValue(fieldValue(current, i), isVectorField(i))) continue;
        double value = 0.0;
        if (!parseNumber(content, value)) return false;
        if (i < 3) {
            if (!(value > 0.0)) return false;
            out.mass[i] = value;
        } else if (i >= 27) {
            if (!(value >= 0.0)) return false;
            out.luminosity[i - 27] = value;
        } else {
            setFieldValue(out, i, value);
        }
    }
    return threebody::masses_valid(out.mass) &&
           thermal::luminosities_valid(out.luminosity) &&
           threebody::is_finite_state(out.state);
}

inline int runInputWindow(Bridge& bridge, const std::string& argv0) {
    sf::Font font;
    if (!loadInputFont(font, argv0)) {
        std::cerr << "Cannot load fonts/fzkt.ttf for input window.\n";
        return 1;
    }

    sf::ContextSettings settings;
    settings.antialiasingLevel = 4;
    sf::RenderWindow window(sf::VideoMode(520, 622), toSf("控制与输入"),
                            sf::Style::Titlebar | sf::Style::Close, settings);
    window.setFramerateLimit(60);
    window.setKeyRepeatEnabled(false);
    {
        const sf::VideoMode desktop = sf::VideoMode::getDesktopMode();
        const int px = std::max(0, static_cast<int>(desktop.width) - 520 - 24);
        const int py = 40;
        window.setPosition(sf::Vector2i(px, py));
    }

    const float COL_X[3] = {84.0f, 200.0f, 316.0f};
    const float boxW = 108.0f, boxH = 30.0f;
    const float ROW_TOP = 298.0f, ROW_PITCH = 35.0f, BODY_PITCH = 70.0f;
    const float AUTO_X = 432.0f, AUTO_W = 68.0f, AUTO_H = 30.0f;

    std::array<InputBox, 30> boxes;
    for (int c = 0; c < 3; ++c) {
        boxes[c] = InputBox(COL_X[c], 148.0f, boxW, boxH, 13, font);
        boxes[27 + c] = InputBox(COL_X[c], 148.0f + 54.0f, boxW, boxH, 13, font);
    }
    for (int b = 0; b < 4; ++b) {
        const float top = ROW_TOP + b * BODY_PITCH;
        for (int c = 0; c < 3; ++c) {
            boxes[3 + 6 * b + c] = InputBox(COL_X[c], top, boxW, boxH, 13, font);
            boxes[6 + 6 * b + c] = InputBox(COL_X[c], top + ROW_PITCH, boxW, boxH, 13, font);
        }
    }

    std::vector<Button> btnAuto;
    btnAuto.reserve(4);
    for (int b = 0; b < 4; ++b) {
        btnAuto.emplace_back(AUTO_X, ROW_TOP + ROW_PITCH + b * BODY_PITCH,
                             AUTO_W, AUTO_H, 12, font, toSf("自动调整"), colours::BUTTON);
    }
    Button btnShiftSpeed(20.0f, 578.0f, 128.0f, 32.0f, 12, font,
                         toSf("参考系平移"), colours::BUTTON);
    Button btnSend(342.0f, 578.0f, 158.0f, 32.0f, 14, font,
                   toSf("传递参数"), colours::BUTTON_PRIMARY);

    Draft draft;
    unsigned long long seenVersion = 0;
    {
        Snapshot incoming;
        unsigned long long version = 0;
        if (bridge.latestChanged(seenVersion, incoming, version)) {
            seenVersion = version;
            draft = draftFromSnapshot(incoming);
        }
    }

    auto refreshBoxes = [&]() {
        for (int i = 0; i < 30; ++i) {
            boxes[i].setContent(toSf(formatValue(fieldValue(draft, i), isVectorField(i))));
        }
    };
    refreshBoxes();

    for (int i = 0; i < 30; ++i) {
        boxes[i].onSubmit = [&, i](const sf::String& content) {
            double value = 0.0;
            const auto reject = [&]() {
                boxes[i].setContent(toSf(formatValue(fieldValue(draft, i), isVectorField(i))));
            };
            if (!parseNumber(content, value)) {
                reject();
                return;
            }
            Draft candidate = draft;
            if (i < 3) {
                if (!(value > 0.0)) {
                    reject();
                    return;
                }
                candidate.mass[i] = value;
                if (!threebody::masses_valid(candidate.mass)) {
                    reject();
                    return;
                }
            } else if (i >= 27) {
                if (!(value >= 0.0)) {
                    reject();
                    return;
                }
                candidate.luminosity[i - 27] = value;
            } else {
                setFieldValue(candidate, i, value);
                if (!threebody::is_finite_state(candidate.state)) {
                    reject();
                    return;
                }
            }
            draft = candidate;
            refreshBoxes();
        };
    }

    while (window.isOpen()) {
        if (bridge.stopRequested()) {
            window.close();
            break;
        }
        {
            Snapshot incoming;
            unsigned long long version = 0;
            if (bridge.latestChanged(seenVersion, incoming, version)) {
                seenVersion = version;
                draft = draftFromSnapshot(incoming);
                for (InputBox& box : boxes) box.clearFocus();
                refreshBoxes();
            }
        }

        sf::Event event;
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed) {
                window.close();
                break;
            }

            bool consumed = false;
            for (InputBox& box : boxes) {
                consumed = box.handleEvent(event) || consumed;
            }
            bool editing = false;
            for (const InputBox& box : boxes) editing = editing || box.isFocused();

            if (event.type == sf::Event::KeyPressed && !editing && !consumed) {
                if (event.key.code == sf::Keyboard::Escape) {
                    window.close();
                }
            }

            if (event.type == sf::Event::MouseButtonPressed) {
                if (btnSend.isClicked(event)) {
                    Draft candidate;
                    if (readEditedBoxes(boxes, draft, candidate)) {
                        draft = candidate;
                        refreshBoxes();
                        bridge.submit(makeSnapshot(draft.mass, draft.luminosity, draft.state));
                    } else {
                        refreshBoxes();
                    }
                } else if (btnShiftSpeed.isClicked(event)) {
                    Draft candidate;
                    if (readEditedBoxes(boxes, draft, candidate)) {
                        threebody::shift_velocities_to_zero_com(candidate.state, candidate.mass);
                        if (threebody::is_finite_state(candidate.state)) {
                            draft = candidate;
                        }
                    }
                    refreshBoxes();
                } else {
                    for (int b = 0; b < 4; ++b) {
                        if (!btnAuto[b].isClicked(event)) continue;
                        Draft candidate;
                        if (readEditedBoxes(boxes, draft, candidate)) {
                            if (b < 3) {
                                threebody::adjust_velocity_for_zero_com(candidate.state,
                                                                        candidate.mass, b);
                            } else {
                                threebody::adjust_planet_velocity_to_com_frame(candidate.state,
                                                                              candidate.mass);
                            }
                            if (threebody::is_finite_state(candidate.state)) {
                                draft = candidate;
                            }
                        }
                        refreshBoxes();
                        break;
                    }
                }
            }
        }
        if (!window.isOpen()) break;

        window.clear(colours::SIDEBAR);
        drawText(window, font, "控制与输入", 20, colours::TEXT_MAIN, 20.0f, 19.0f);
        drawText(window, font, "初始条件 · 视图 · 积分 · 导出", 12, colours::ACCENT,
                 20.0f, 65.0f);
        drawHRule(window, 20.0f, 98.0f, 480.0f, colours::PANEL_BORDER);

        drawText(window, font, "质量（太阳质量）", 13, colours::ACCENT_DIM, 20.0f, 110.0f);
        drawTextRight(window, font, "光度（太阳光度）", 13, colours::ACCENT_DIM, 500.0f, 110.0f);
        const char* massNames[3] = {"Star 1 m1", "Star 2 m2", "Star 3 m3"};
        const char* lumNames[3] = {"Star 1 L1", "Star 2 L2", "Star 3 L3"};
        for (int c = 0; c < 3; ++c) {
            drawTextCentered(window, font, massNames[c], 11, colours::TEXT_FAINT,
                             COL_X[c] + boxW / 2.0f, 132.0f);
            boxes[c].draw(window);
            drawTextCentered(window, font, lumNames[c], 11, colours::TEXT_FAINT,
                             COL_X[c] + boxW / 2.0f, 132.0f + 54.0f);
            boxes[27 + c].draw(window);
        }
        drawHRule(window, 20.0f, 244.0f, 480.0f, colours::PANEL_BORDER);

        drawText(window, font, "初始条件（修改后按 Enter 应用）", 13, colours::ACCENT_DIM,
                 20.0f, 260.0f);
        const char* colNames[3] = {"x", "y", "z"};
        for (int c = 0; c < 3; ++c) {
            drawTextCentered(window, font, colNames[c], 11, colours::TEXT_FAINT,
                             COL_X[c] + boxW / 2.0f, 280.0f);
        }
        const char* shortNames[4] = {"S1", "S2", "S3", "P"};
        for (int b = 0; b < 4; ++b) {
            const float top = ROW_TOP + b * BODY_PITCH;
            drawText(window, font, std::string(shortNames[b]) + " r0", 13,
                     colours::TEXT_DIM, 20.0f, top + 8.0f);
            drawText(window, font, std::string(shortNames[b]) + " v0", 13,
                     colours::TEXT_DIM, 20.0f, top + ROW_PITCH + 8.0f);
        }
        for (int i = 0; i < 30; ++i) boxes[i].draw(window);
        for (int b = 0; b < 4; ++b) btnAuto[b].draw(window);
        btnShiftSpeed.draw(window);
        btnSend.draw(window);
        window.display();
    }
    return 0;
}

} // namespace inputwin

#endif // INPUT_WINDOW_H
