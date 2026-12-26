// SPDX-License-Identifier: MIT
#include "strata/tp/adaptive_draft.hpp"
#include <algorithm>
#include <cmath>

namespace strata::tp {

AdaptiveDraftWidth::AdaptiveDraftWidth(double fraction, bool wide_pair)
    : wide_pair_(wide_pair), hit_rate_(std::isfinite(fraction) ? std::clamp(fraction, 0., 1.) : 0.),
      resident_(hit_rate_ == 1.) {}

void AdaptiveDraftWidth::Sample::add(double x) {
    if (!(x > 0) || !std::isfinite(x)) return;
    if (!count) value = x;
    else value += (std::clamp(x, value * .5, value * 2.) - value) / std::min(count + 1, 8);
    ++count;
}

double AdaptiveDraftWidth::price(int k) const {
    // Interpolate the cost of a missing measurement between a shared hot
    // pass and independent cold reads, scaled by this request's observations.
    const double extra = .18 * hit_rate_ + (1. - hit_rate_);
    double scale = 0., weight = 0.;
    for (int i = 1; i <= (wide_pair_ ? 5 : 3); ++i) {
        const int n = std::min(8, verify_[i].count);
        scale += n * verify_[i].value / (1. + i * extra);
        weight += n;
    }
    const double base = weight ? scale / weight : 1.;
    const auto& v = verify_[k];
    const int n = std::min(v.count, 12);
    const double cost = (base * (1. + k * extra) + n * v.value) / (n + 1);
    return (cost + (proposal_[k].count ? proposal_[k].value : base * .15)) / reach_[k];
}

int AdaptiveDraftWidth::budget(int cap, int suffix) const {
    cap = std::clamp(cap, 0, 7);
    if (suffix > 0) return std::min(cap, suffix);
    if (resident_ || cap <= 2) return cap;
    // A high-hit pair can amortize the draft model over a wider window.
    // Return to short verification as soon as CPU misses dominate.
    const int low = wide_pair_ && hit_rate_ >= .60 && cap >= 5 ? 4 : 2;
    if (rounds_ < 4) return low + (rounds_ & 1);
    const int choice = price(low) <= price(low+1) ? low : low+1;
    return rounds_ % 32 == 0 ? 2*low+1-choice : choice;
}

int AdaptiveDraftWidth::gate(int proposed, const float* margins) {
    if (!margins || proposed < 1 || proposed > 7) return 0;
    double prefix = 1.;
    for (int j = 0; j < proposed; ++j) {
        const float gap = margins[j];
        const int b = (gap >= .5f) + (gap >= 1.5f) + (gap >= 3.f);
        offered_[j] = b;
        const Bin& bin = margins_[j][b];
        constexpr double prior[3][4] = {{.60,.75,.87,.96},{.48,.67,.84,.94},{.44,.63,.80,.92}};
        prefix *= (bin.kept + 12 * prior[std::min(j, 2)][b]) / (bin.seen + 12.);
        if (!resident_ && j && prefix < (j == 1 ? .39 : .45)) return j;
    }
    return proposed;
}

void AdaptiveDraftWidth::observe(int proposed, int verified, int accepted, double proposal_ms,
                                 double verify_ms, double hits, double misses, bool copy, bool startup) {
    if (hits >= 0 && misses >= 0 && hits + misses > 0 && std::isfinite(hits + misses)) {
        hit_rate_ += .4 * (hits / (hits + misses) - hit_rate_);
        if (misses > 0) resident_ = false;
        else if (hit_rate_ > .9999) resident_ = true;
    }
    if (verified < 1 || verified > 7 || accepted < 0 || accepted > verified) return;
    if (!startup) verify_[verified].add(verify_ms);
    if (copy || proposed < verified || proposed > 7) return;
    if (!startup) proposal_[proposed].add(proposal_ms);
    for (int j = 0; j < verified && j <= accepted; ++j) {
        Bin& bin = margins_[j][offered_[j]];
        ++bin.seen;
        bin.kept += j < accepted;
    }
    if (verified <= 5) reach_[verified] += .2 * (1 + accepted - reach_[verified]);
    ++rounds_;
}

} // namespace strata::tp
