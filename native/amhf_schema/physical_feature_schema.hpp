#pragma once

#include <cmath>
#include <span>
#include <string_view>

namespace amhf::features {

enum class Presence : unsigned char { unknown, available, structural_absent };

struct FieldDescriptor {
    std::string_view id;
    std::string_view carrier;
    std::string_view group;
    std::string_view units;
    std::string_view frame;
    std::string_view components;
    std::string_view source;
    std::string_view clock;
    std::string_view sign;
    std::string_view mask;
    double scale;
    bool operator==(const FieldDescriptor&) const = default;
};

inline bool compatible(
    std::string_view expected_digest,
    std::span<const FieldDescriptor> expected,
    std::string_view stored_digest,
    std::span<const FieldDescriptor> stored
) {
    constexpr std::string_view hexadecimal = "0123456789abcdef";
    if (expected_digest.size() != 64 || expected_digest.find_first_not_of(hexadecimal) != expected_digest.npos ||
        stored_digest != expected_digest || expected.empty() || stored.size() != expected.size()) {
        return false;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& item = stored[i];
        if (item != expected[i] || item.id.empty() || !std::isfinite(item.scale) || item.scale <= 0.) {
            return false;
        }
    }
    return true;
}

inline bool valid_payload(double value, Presence mask, bool nonnegative) {
    switch (mask) {
        case Presence::available:
            return std::isfinite(value) && (!nonnegative || value >= 0.);
        case Presence::unknown:
        case Presence::structural_absent:
            return std::isnan(value);
        default:
            return false;
    }
}

}  // namespace amhf::features
