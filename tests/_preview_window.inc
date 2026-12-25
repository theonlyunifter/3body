#include <thread>
#include <chrono>
class PreviewWindow : public sf::RenderTexture {
    struct Batch {
        std::vector<sf::Event> events;
        int sleepMs = 0;
    };
    bool m_open = true;
    std::string m_dir;
    std::vector<Batch> m_batches;
    std::size_t m_batch = 0, m_pos = 0;
    int m_frame = 0;
    static sf::Keyboard::Key keyCode(const std::string& n) {
        if (n == "Space") return sf::Keyboard::Space;
        if (n == "Enter") return sf::Keyboard::Enter;
        if (n == "BackSpace") return sf::Keyboard::BackSpace;
        if (n == "Escape") return sf::Keyboard::Escape;
        return sf::Keyboard::Unknown;
    }
    void build(std::string script) {
        m_batches.push_back(Batch());
        std::istringstream ss(script);
        std::string cmd;
        while (std::getline(ss, cmd, ';')) {
            std::istringstream cs(cmd);
            std::string op;
            cs >> op;
            if (op == "click") {
                float x = 0, y = 0; cs >> x >> y;
                sf::Event e;
                e.type = sf::Event::MouseButtonPressed;
                e.mouseButton.button = sf::Mouse::Left;
                e.mouseButton.x = static_cast<int>(x);
                e.mouseButton.y = static_cast<int>(y);
                m_batches.back().events.push_back(e);
            } else if (op == "key") {
                std::string n; cs >> n;
                sf::Event e;
                e.type = sf::Event::KeyPressed;
                e.key.code = keyCode(n);
                m_batches.back().events.push_back(e);
            } else if (op == "run") {
                int n = 0, ms = 0; cs >> n >> ms;
                for (int i = 0; i < n; ++i) {
                    m_batches.push_back(Batch());
                    m_batches.back().sleepMs = ms;
                }
            } else if (op == "break") {
                m_batches.push_back(Batch());
            }
        }
    }
public:
    PreviewWindow(sf::VideoMode mode, const sf::String&, int, const sf::ContextSettings&) {
        const char* d = std::getenv("BODY3D_PREVIEW_DIR"); if (d) m_dir = d;
        const char* s = std::getenv("BODY3D_EVENTS");
        if (s && *s) build(s); else m_batches.push_back(Batch());
        if (!create(mode.width, mode.height)) std::cerr << "RenderTexture create failed\n";
    }
    bool isOpen() const { return m_open; }
    bool pollEvent(sf::Event& e) {
        if (m_batch >= m_batches.size()) return false;
        Batch& b = m_batches[m_batch];
        if (m_pos >= b.events.size()) return false;
        e = b.events[m_pos++];
        return true;
    }
    void setPosition(const sf::Vector2i&) {}
    void setFramerateLimit(unsigned int) {}
    void setKeyRepeatEnabled(bool) {}
    void close() { m_open = false; }
    void display() {
        sf::RenderTexture::display();
        ++m_frame;
        std::ostringstream name;
        name << m_dir << "/frame_" << std::setw(3) << std::setfill('0') << m_frame << ".png";
        sf::Image img = getTexture().copyToImage();
        img.saveToFile(name.str());
        if (m_batch < m_batches.size()) ++m_batch;
        m_pos = 0;
        m_open = m_batch < m_batches.size();
        if (m_open) {
            const int ms = m_batches[m_batch].sleepMs;
            if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        }
    }
};

