// SPDX-License-Identifier: MIT
#pragma once

namespace strata::tp {

// Request-local linear speculation. Widths count drafts, excluding the anchor.
// A suffix is only a proposal. Its rows still go through the target verifier.
class AdaptiveDraftWidth {
public:
    explicit AdaptiveDraftWidth(double resident_fraction, bool wide_pair = false);
    int budget(int cap, int exact_suffix = 0) const;
    // Pass the logit difference between the winner and runner-up at each slot.
    int gate(int proposed, const float* margins);
    void observe(int proposed, int verified, int accepted, double proposal_ms,
                 double verify_ms, double hits, double misses, bool copy, bool startup);
    double hit_rate() const { return hit_rate_; }

private:
    struct Sample {
        double value = 0;
        int count = 0;
        void add(double x);
    };
    Sample verify_[8], proposal_[8];
    struct Bin { int seen = 0, kept = 0; };
    Bin margins_[7][4];
    int offered_[7]{};
    double reach_[6]{1., 1.78, 2.37, 2.76, 3.02, 3.2};
    bool wide_pair_;
    double hit_rate_;
    bool resident_;
    int rounds_ = 0;
    double price(int k) const;
};

} // namespace strata::tp
