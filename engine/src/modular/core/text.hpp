// Small text helpers of the core sources. Not installed, not part of the contract.
#pragma once
#include <charconv>
#include <cmath>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>

namespace shuntmod::core::detail {

inline char lower_ascii(char c) noexcept { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }

inline std::string lower(std::string_view text) {
    std::string out(text);
    for (char& c : out) c = lower_ascii(c);
    return out;
}

inline bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (lower_ascii(a[i]) != lower_ascii(b[i])) return false;
    return true;
}

inline bool iends_with(std::string_view text, std::string_view tail) noexcept {
    return text.size() >= tail.size() && iequals(text.substr(text.size() - tail.size()), tail);
}

inline std::string_view trim(std::string_view text) noexcept {
    const auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!text.empty() && blank(text.front())) text.remove_prefix(1);
    while (!text.empty() && blank(text.back())) text.remove_suffix(1);
    return text;
}

// A whole decimal integer, with an optional sign. Nothing else: no blanks, no "0x".
inline bool parse_int(std::string_view text, int& out) noexcept {
    if (!text.empty() && text.front() == '+') text.remove_prefix(1);
    if (text.empty()) return false;
    int value = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size()) return false;
    out = value;
    return true;
}

// A whole decimal number such as "0.8", "-1", ".5" or "2e-1". The same on every
// system: the locale of the process does not change what a point means.
inline bool parse_number(std::string_view text, double& out) {
    std::size_t i = 0;
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) ++i;
    std::size_t digits = 0;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') ++i, ++digits;
    if (i < text.size() && text[i] == '.') {
        ++i;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') ++i, ++digits;
    }
    if (digits == 0) return false;
    if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
        ++i;
        if (i < text.size() && (text[i] == '+' || text[i] == '-')) ++i;
        std::size_t exponent = 0;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') ++i, ++exponent;
        if (exponent == 0) return false;
    }
    if (i != text.size()) return false;
    std::istringstream in{std::string(text.front() == '+' ? text.substr(1) : text)};
    in.imbue(std::locale::classic());
    double value = 0.0;
    in >> value;
    if (in.fail()) {                       // out of range: the grammar above already passed
        out = text.front() == '-' ? -HUGE_VAL : HUGE_VAL;
        return true;
    }
    out = value;
    return true;
}

// The shortest text that reads back as the same float.
inline std::string format_float(float value) {
    for (int precision = 1; precision <= 9; ++precision) {
        std::ostringstream os;
        os.imbue(std::locale::classic());
        os.precision(precision);
        os << value;
        double back = 0.0;
        if (parse_number(os.str(), back) && static_cast<float>(back) == value) return os.str();
    }
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os.precision(9);
    os << value;
    return os.str();
}

} // namespace shuntmod::core::detail
