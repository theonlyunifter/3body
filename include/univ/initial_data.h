#ifndef INITIAL_DATA_H
#define INITIAL_DATA_H

// Text-file initial-state import.  Format (one key=value per line; keys are
// case-insensitive; blank lines and comments after # or ; are ignored):
//
//   m1=0.5
//   m2=1.0
//   m3=0.5
//   L1=1.0
//   L2=1.0
//   L3=1.0
//   S1_r=rx, ry, rz        S1_v=vx, vy, vz
//   S2_r=...               S2_v=...
//   S3_r=...               S3_v=...
//   P_r=...                P_v=...
//
// Vector components may be separated by commas and/or whitespace.  All 14
// keys are required exactly once.  The file carries masses, luminosities and
// all four (position, velocity) pairs; it carries no simulation time, dt,
// energy baseline, colours or Planet mass.
// ===========================================================================

#include "thermal.h"

#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct InitialData {
    ThreeMasses masses;
    ThreeLuminosities luminosities;
    ThreeBodyState state;
};

namespace initialdata {

inline void trim(std::string& s) {
    const std::size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) { s.clear(); return; }
    const std::size_t last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);
}

inline bool parse_token_double(const std::string& token, double& out) {
    if (token.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(value)) return false;
    out = value;
    return true;
}

// Field order: M1,M2,M3,L1,L2,L3,S1_R,S1_V,S2_R,S2_V,S3_R,S3_V,P_R,P_V.
// Returns -1 for an unknown key.
inline int field_index(std::string key) {
    for (char& ch : key) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    const char* names[14] = {
        "M1", "M2", "M3", "L1", "L2", "L3",
        "S1_R", "S1_V", "S2_R", "S2_V", "S3_R", "S3_V", "P_R", "P_V"
    };
    for (int i = 0; i < 14; ++i) {
        if (key == names[i]) return i;
    }
    return -1;
}

inline bool parse_initial_data(std::istream& input, InitialData& out, std::string& error) {
    error.clear();
    InitialData data;
    bool seen[14] = {false};
    std::string line;
    int lineNumber = 0;
    while (std::getline(input, line)) {
        ++lineNumber;
        const std::size_t comment = line.find_first_of("#;");
        if (comment != std::string::npos) line.erase(comment);
        trim(line);
        if (line.empty()) continue;
        const std::size_t equals = line.find('=');
        if (equals == std::string::npos) {
            error = "line " + std::to_string(lineNumber) + ": expected key=value";
            return false;
        }
        std::string key = line.substr(0, equals);
        std::string value = line.substr(equals + 1);
        trim(key);
        trim(value);
        const int field = field_index(key);
        if (field < 0) {
            error = "line " + std::to_string(lineNumber) + ": unknown key " + key;
            return false;
        }
        if (seen[field]) {
            error = "line " + std::to_string(lineNumber) + ": duplicate key " + key;
            return false;
        }
        for (char& ch : value) {
            if (ch == ',') ch = ' ';
        }
        std::istringstream values(value);
        std::vector<double> numbers;
        std::string token;
        while (values >> token) {
            double number = 0.0;
            if (!parse_token_double(token, number)) {
                error = "line " + std::to_string(lineNumber) + ": invalid number " + token;
                return false;
            }
            numbers.push_back(number);
        }
        const int expected = field < 6 ? 1 : 3;
        if (static_cast<int>(numbers.size()) != expected) {
            error = "line " + std::to_string(lineNumber) + ": wrong number of values for " + key;
            return false;
        }
        if (field < 3) {
            data.masses[field] = numbers[0];
        } else if (field < 6) {
            data.luminosities[field - 3] = numbers[0];
        } else {
            const int vectorIndex = field - 6;
            const int body = vectorIndex / 2;
            OrbitState& orbit = data.state.body[body];
            if (vectorIndex % 2 == 0) {
                for (int c = 0; c < 3; ++c) orbit.r[c] = numbers[c];
            } else {
                for (int c = 0; c < 3; ++c) orbit.v[c] = numbers[c];
            }
        }
        seen[field] = true;
    }
    if (input.bad()) {
        error = "input read error";
        return false;
    }
    for (int i = 0; i < 14; ++i) {
        if (!seen[i]) {
            error = "missing required field " + std::to_string(i) + " (M1..M3,L1..L3,S1_R/V..,P_R/V)";
            return false;
        }
    }
    if (!threebody::masses_valid(data.masses)) {
        error = "masses must be finite positive numbers";
        return false;
    }
    if (!thermal::luminosities_valid(data.luminosities)) {
        error = "luminosities must be finite non-negative numbers";
        return false;
    }
    if (!threebody::is_finite_state(data.state)) {
        error = "positions and velocities must be finite numbers";
        return false;
    }
    out = data;
    return true;
}

inline bool load_initial_data_file(const std::string& path, InitialData& out, std::string& error) {
    error.clear();
    std::ifstream input(path.c_str());
    if (!input.is_open()) {
        error = "cannot open " + path;
        return false;
    }
    return parse_initial_data(input, out, error);
}

} // namespace initialdata

#endif // INITIAL_DATA_H




