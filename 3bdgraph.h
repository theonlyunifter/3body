#ifndef THREE_BODY_GRAPH_H
#define THREE_BODY_GRAPH_H

// Small, dependency-free (apart from SFML) GUI widgets used by 3bd.cpp.

#include <SFML/Graphics.hpp>

#include <algorithm>
#include <functional>
#include <string>

// ---------------------------------------------------------------------------
//  Button: a filled rectangle with a centred, single-line label.
// ---------------------------------------------------------------------------
class Button {
private:
    sf::RectangleShape m_shape;
    sf::Text m_text;
    sf::Color m_baseColor;
    bool m_enabled = true;

    void centreLabel() {
        const sf::FloatRect bounds = m_text.getLocalBounds();
        m_text.setOrigin(bounds.left + bounds.width / 2.0f, bounds.top + bounds.height / 2.0f);
        const sf::Vector2f size = m_shape.getSize();
        m_text.setPosition(m_shape.getPosition().x + size.x / 2.0f,
                           m_shape.getPosition().y + size.y / 2.0f);
    }

public:
    Button(float x, float y, float w, float h, unsigned int fontsize, const sf::Font& font,
           const sf::String& label, sf::Color color, sf::Color textColor = sf::Color(235, 242, 252))
        : m_baseColor(color) {
        m_shape.setPosition(x, y);
        m_shape.setSize(sf::Vector2f(w, h));
        m_shape.setFillColor(color);
        m_shape.setOutlineThickness(1.0f);
        m_shape.setOutlineColor(sf::Color(255, 255, 255, 32));

        m_text.setFont(font);
        m_text.setString(label);
        m_text.setCharacterSize(fontsize);
        m_text.setFillColor(textColor);
        centreLabel();
    }

    bool isClicked(const sf::Event& event) const {
        if (!m_enabled) return false;
        if (event.type != sf::Event::MouseButtonPressed) return false;
        if (event.mouseButton.button != sf::Mouse::Left) return false;
        const sf::Vector2f mousePos(static_cast<float>(event.mouseButton.x),
                                    static_cast<float>(event.mouseButton.y));
        return m_shape.getGlobalBounds().contains(mousePos);
    }

    void draw(sf::RenderTarget& target) const {
        target.draw(m_shape);
        target.draw(m_text);
    }

    void setLabel(const sf::String& label) {
        m_text.setString(label);
        centreLabel();
    }

    void setColor(sf::Color color) {
        m_baseColor = color;
        m_shape.setFillColor(color);
    }

    sf::Color baseColor() const { return m_baseColor; }

    void setEnabled(bool enabled) {
        m_enabled = enabled;
        sf::Color color = m_baseColor;
        if (!m_enabled) color.a = 90;
        m_shape.setFillColor(color);
        sf::Color textColor = m_text.getFillColor();
        textColor.a = m_enabled ? 255 : 110;
        m_text.setFillColor(textColor);
    }

    bool isEnabled() const { return m_enabled; }
};

// ---------------------------------------------------------------------------
//  InputBox: a single-line editable text field, used for the six initial
//  conditions.  Only numeric characters are accepted; Enter submits.
// ---------------------------------------------------------------------------
class InputBox {
private:
    bool m_focused = false;
    sf::RectangleShape m_box;
    sf::Text m_text;
    sf::RectangleShape m_cursor;
    sf::String m_content;
    std::size_t m_cursorIndex = 0;
    unsigned int m_fontSize = 14;
    float m_paddingX = 6.0f;

    void updateTextPosition() {
        m_text.setString(m_content);
        return;
    }

    bool isAllowedCharacter(sf::Uint32 c) const {
        if (c >= '0' && c <= '9') return true;
        if (c == '.' || c == '+' || c == '-' || c == 'e' || c == 'E') return true;
        return false;
    }

    void refreshCursor() {
        const sf::Vector2f pos = m_text.findCharacterPos(m_cursorIndex);
        m_cursor.setPosition(pos.x, m_box.getPosition().y + 4.0f);
        m_cursor.setSize(sf::Vector2f(2.0f, std::max(10.0f, static_cast<float>(m_fontSize) + 4.0f)));
    }

public:
    InputBox() = default;

    InputBox(float x, float y, float w, float h, unsigned int fontsize, const sf::Font& font)
        : m_fontSize(fontsize) {
        m_box.setPosition(x, y);
        m_box.setSize(sf::Vector2f(w, h));
        m_box.setFillColor(sf::Color(12, 19, 34));
        m_box.setOutlineThickness(1.5f);
        m_box.setOutlineColor(sf::Color(66, 96, 138));

        m_text.setFont(font);
        m_text.setCharacterSize(fontsize);
        m_text.setFillColor(sf::Color(232, 241, 255));
        // Vertically centre the glyphs inside the box (approximate, robust to font metrics).
        m_text.setPosition(x + m_paddingX, y + h * 0.5f - fontsize * 0.68f);

        m_cursor.setFillColor(sf::Color(120, 220, 255));
        updateTextPosition();
        refreshCursor();
    }

    void setFont(const sf::Font& font) { m_text.setFont(font); }

    bool handleEvent(const sf::Event& event) {
        if (event.type == sf::Event::MouseButtonPressed) {
            if (event.mouseButton.button != sf::Mouse::Left) return false;
            const sf::Vector2f mousePos(static_cast<float>(event.mouseButton.x),
                                        static_cast<float>(event.mouseButton.y));
            const bool wasFocused = m_focused;
            m_focused = m_box.getGlobalBounds().contains(mousePos);
            if (m_focused) m_cursorIndex = m_content.getSize();
            refreshCursor();
            return wasFocused || m_focused;
        }
        if (!m_focused) return false;

        if (event.type == sf::Event::TextEntered) {
            const sf::Uint32 code = event.text.unicode;
            if (isAllowedCharacter(code) && m_content.getSize() < 24) {
                m_content.insert(m_cursorIndex, sf::String(code));
                ++m_cursorIndex;
                updateTextPosition();
                refreshCursor();
            }
            return true;
        }
        if (event.type == sf::Event::KeyPressed) {
            switch (event.key.code) {
            case sf::Keyboard::BackSpace:
                if (m_cursorIndex > 0) {
                    m_content.erase(m_cursorIndex - 1);
                    --m_cursorIndex;
                    updateTextPosition();
                }
                refreshCursor();
                return true;
            case sf::Keyboard::Delete:
                if (m_cursorIndex < m_content.getSize()) {
                    m_content.erase(m_cursorIndex);
                    updateTextPosition();
                }
                refreshCursor();
                return true;
            case sf::Keyboard::Left:
                if (m_cursorIndex > 0) --m_cursorIndex;
                refreshCursor();
                return true;
            case sf::Keyboard::Right:
                if (m_cursorIndex < m_content.getSize()) ++m_cursorIndex;
                refreshCursor();
                return true;
            case sf::Keyboard::Enter:
                if (onSubmit) onSubmit(m_content);
                m_focused = false;
                return true;
            case sf::Keyboard::Escape:
                m_focused = false;
                return true;
            default:
                break;
            }
        }
        return false;
    }

    void update() { refreshCursor(); }

    void draw(sf::RenderTarget& target) const {
        target.draw(m_box);
        target.draw(m_text);
        if (m_focused) target.draw(m_cursor);
    }

    const sf::String& getContent() const { return m_content; }

    void setContent(const sf::String& s) {
        m_content = s;
        m_cursorIndex = s.getSize();
        updateTextPosition();
        refreshCursor();
    }

    void clearFocus() { m_focused = false; }
    bool isFocused() const { return m_focused; }

    std::function<void(const sf::String&)> onSubmit;
};

#endif // THREE_BODY_GRAPH_H
