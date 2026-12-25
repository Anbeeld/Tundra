#pragma once
#include "strata/kernels/control_bank.hpp"
#include "strata/kernels/cvec.hpp"
#include <cstdio>

namespace strata::program {
// Load once, before creating any sessions or capturing graphs. The ordinary HC
// engine has one FFN write per layer. The looped Inkling runner maps both sites.
template<class Options, class Geometry, class LegacyLoader>
bool configure_control(const Options& o, const Geometry& g, std::string& summary,
                       uint64_t& digest, LegacyLoader load_legacy) {
    using namespace strata::kernels;
    std::string err;
    try {
        if (o.control_bank.empty()) {
            if (o.cvec_files.empty()) return true;
            if (!load_legacy(o, g, summary, digest, err)) throw std::runtime_error(err);
        } else {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
            throw std::invalid_argument("control bank requires CUDA");
#else
            auto bank = ControlBank::load(o.control_bank, g.n_embd, g.n_layers, g.n_layers);
            if (!o.cvec_files.empty() || (bank.site != BankSite::stream_moe && bank.site != BankSite::writes_moe) ||
                bank.scope == BankScope::visit_both)
                throw std::invalid_argument("generate requires a shared or per-layer stream_moe or writes_moe bank alone");
            std::vector<float> dirs;
            std::vector<float> scales(g.n_layers, bank.scale);
            const size_t n = size_t(bank.k) * bank.dim;
            dirs.reserve(n * g.n_layers);
            for (int l = 0; l < g.n_layers; ++l) {
                auto start = bank.directions.begin() + n * bank.point(l, l, true);
                dirs.insert(dirs.end(), start, start + n);
            }
            if (!cvec_upload(dirs, scales, bank.post() ? 2 : 3, 0, g.n_layers-1, g.n_embd, g.hc, err))
                throw std::runtime_error(err);
            summary = "bank:" + std::to_string(bank.k);
            digest = bank.digest;
#endif
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
        cvec_bind_digest(digest);
#endif
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata generate: control vector: %s\n", e.what());
        return false;
    }
}
}
