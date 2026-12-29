#include "control.hpp"
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string_view>

namespace glimmer {
namespace {
constexpr int width = 6656, layers = 51, total_layers = 52, vocab = 262144;
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("control vector: ") + what);
}
template<typename T> T number(std::string_view text) {
    T n{};
    auto end = text.data() + text.size();
    auto r = std::from_chars(text.data(), end, n);
    check(r.ec == std::errc{} && r.ptr == end, "invalid number");
    return n;
}
struct Reader {
    std::ifstream f;
    void read(void* dst, size_t n) {
        check(bool(f.read(static_cast<char*>(dst), static_cast<std::streamsize>(n))), "truncated GGUF");
    }
    template<typename T> T get() {
        T x{};
        read(&x, sizeof x);
        return x;
    }
    std::string str() {
        auto size = get<uint64_t>();
        check(size <= 4096, "oversized string");
        std::string s(static_cast<size_t>(size), ' ');
        read(s.data(), static_cast<size_t>(size));
        return s;
    }
};
} // namespace

void Control::load(const std::string& path, const std::string& strength, const std::string& range) {
    load(path, strength, false, range, false, "1024", false, "think", "0", false, false);
}

void Control::load(const std::string& path,
                   const std::string& strength, bool scale_explicit,
                   const std::string& range, bool range_explicit,
                   const std::string& start_str, bool start_explicit,
                   const std::string& gate_str,
                   const std::string& deadline_str, bool deadline_explicit,
                   bool gate_explicit) {
    directions.clear();
    additive = false;
    t_ramp = 0;
    layer_mask = 0;
    digest = 0;
    additive_data = tundra::core::AdditiveCvecData{};

    // Validate gate/start/deadline even when path is empty so bad CLI args always fail cleanly.
    int32_t parsed_start = tundra::core::kDefaultAdditiveCvecStart;
    if (!tundra::core::parse_cvec_nonneg_int(start_str, parsed_start)) {
        throw std::runtime_error("control vector: invalid --cvec-start value '" + start_str + "'");
    }
    tundra::core::CvecGateMode parsed_gate = tundra::core::CvecGateMode::Think;
    if (!tundra::core::parse_cvec_gate(gate_str, parsed_gate)) {
        throw std::runtime_error("control vector: invalid --cvec-gate value '" + gate_str + "' (expected think or always)");
    }
    int32_t parsed_deadline = tundra::core::kDefaultAdditiveCvecDeadline;
    if (!tundra::core::parse_cvec_nonneg_int(deadline_str, parsed_deadline)) {
        throw std::runtime_error("control vector: invalid --cvec-deadline value '" + deadline_str + "'");
    }
    t_start = parsed_start;
    gate = parsed_gate;
    deadline = parsed_deadline;

    auto colon = range.find(':');
    check(colon != std::string::npos, "expected first:last");
    first = number<int>(range.substr(0, colon));
    last = number<int>(range.substr(colon + 1));
    if (!tundra::core::parse_cvec_finite_float(strength, scale)) {
        throw std::runtime_error("control vector: invalid --cvec-scale value '" + strength + "'");
    }
    check(first >= 0 && first <= last && last <= layers && std::isfinite(scale), "invalid range or scale");
    if (path.empty()) return;

    tundra::core::CvecFileKind kind = tundra::core::CvecFileKind::None;
    std::string err;
    if (!tundra::core::detect_cvec_file_kind(path, kind, err)) {
        throw std::runtime_error("control vector: " + err);
    }

    if (kind == tundra::core::CvecFileKind::AdditiveGguf) {
        const int req_first = range_explicit ? first : 0;
        const int req_last = range_explicit ? last : layers;
        if (!tundra::core::load_additive_cvec_gguf(path, width, total_layers, req_first, req_last, additive_data, err)) {
            throw std::runtime_error("control vector: " + err);
        }
        if (!tundra::core::validate_cvec_family_compat(
                additive_data, tundra::core::ReasoningDialect::MuseAtem,
                total_layers, vocab, err)) {
            throw std::runtime_error("control vector: " + err);
        }
        additive = true;
        this->scale_explicit = scale_explicit;
        target_scale = additive_data.resolve_scale(scale, scale_explicit);
        baked_scale = additive_data.baked_scale;
        if (!additive_data.compute_effective_alpha(target_scale, scale_explicit, active_alpha, err)) {
            throw std::runtime_error("control vector: " + err);
        }
        t_start = additive_data.resolve_t_start(parsed_start, start_explicit);
        t_ramp = additive_data.default_t_ramp;
        if (!gate_explicit && !additive_data.gate_hint.empty()) {
            (void)tundra::core::parse_cvec_gate(additive_data.gate_hint, gate);
        }
        deadline = additive_data.resolve_deadline(parsed_deadline, deadline_explicit);
        first = additive_data.min_layer;
        last = additive_data.max_layer;
        digest = additive_data.digest;
        layer_mask = 0;
        for (int l = 0; l < total_layers; ++l) {
            if (additive_data.has_layer[static_cast<size_t>(l)]) {
                layer_mask |= (uint64_t{1} << l);
            }
        }
        directions = additive_data.direction_f32;
        tundra::core::ReasoningGate preview;
        preview.configure(tundra::core::ReasoningDialect::MuseAtem, gate, target_scale, active_alpha, t_start, deadline, true, t_ramp);
        preview.apply_metadata_delimiters(additive_data);
        preview.log_loaded("muse-glimmer-sm86", additive_data);
        return;
    }

    if (kind != tundra::core::CvecFileKind::LegacyProjectionGguf) {
        throw std::runtime_error("control vector: unsupported format for Muse-Glimmer: " + path);
    }

    // Legacy projection path (`general.architecture == "controlvector"`): unchanged.
    check(first >= 1 && first <= last && last <= layers, "invalid range or scale");
    Reader r{std::ifstream(path, std::ios::binary)};
    check(r.f.is_open(), "cannot open GGUF");
    check(r.get<uint32_t>() == 0x46554747u && r.get<uint32_t>() == 3u, "expected GGUF v3");
    check(r.get<uint64_t>() == layers, "expected 51 tensors");
    auto count = r.get<uint64_t>();
    check(count <= 128, "too many fields");
    std::set<std::string> keys;
    for (uint64_t i = 0; i < count; i++) {
        auto key = r.str();
        check(keys.insert(key).second, "duplicate field");
        auto type = r.get<uint32_t>();
        if (key == "general.architecture") check(type == 8 && r.str() == "controlvector", "wrong architecture");
        else if (key == "controlvector.model_hint") check(type == 8 && r.str() == "muse-glimmer", "wrong model");
        else if (key == "controlvector.layer_count") check(type == 4 && r.get<uint32_t>() == layers, "wrong layer count");
        else if (key == "general.alignment") check(type == 4 && r.get<uint32_t>() == 32, "unsupported alignment");
        else if (type == 8) r.str();
        else if (type == 4) r.get<uint32_t>();
        else check(false, "unsupported metadata");
    }
    check(keys.count("general.architecture") && keys.count("controlvector.layer_count"), "missing metadata");
    std::array<int, layers> slot{};
    std::set<uint64_t> offsets;
    constexpr size_t bytes = width * sizeof(float);
    for (int i = 0; i < layers; i++) {
        auto name = r.str();
        check(name.compare(0, 10, "direction.") == 0, "expected direction.N");
        int layer = number<int>(name.substr(10));
        check(layer >= 1 && layer <= layers && name == "direction." + std::to_string(layer), "invalid layer");
        check(r.get<uint32_t>() == 1 && r.get<uint64_t>() == width && r.get<uint32_t>() == 0, "expected F32[6656]");
        auto offset = r.get<uint64_t>();
        check(offset < layers * bytes && offset % bytes == 0 && offsets.insert(offset).second, "invalid tensor offset");
        slot[offset / bytes] = layer;
    }
    auto base = (uint64_t(r.f.tellg()) + 31) & ~uint64_t(31);
    r.f.seekg(0, std::ios::end);
    check(uint64_t(r.f.tellg()) == base + layers * bytes, "wrong file length");
    r.f.seekg(static_cast<std::streamoff>(base));
    directions.resize(layers * width);
    std::set<int> seen;
    for (int layer : slot) {
        check(seen.insert(layer).second, "duplicate direction");
        float* v = directions.data() + (layer - 1) * width;
        r.read(v, bytes);
        double sum = 0;
        for (int i = 0; i < width; i++) sum += double(v[i]) * v[i];
        check(sum > 0 && std::isfinite(sum), "invalid norm");
        double inv = 1 / std::sqrt(sum);
        for (int i = 0; i < width; i++) v[i] = float(v[i] * inv);
    }
    if (scale == 0) directions.clear();
}
}
