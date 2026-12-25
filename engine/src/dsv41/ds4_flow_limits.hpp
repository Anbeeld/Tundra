#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
namespace strata::ds4 {
inline bool explicitly_enabled(const char* value) {
    return value && value[0] == '1' && value[1] == 0;
}
inline bool flow_option(const char* key, const char* legacy) {
    const char* value = std::getenv(key);
    return explicitly_enabled(value ? value : std::getenv(legacy));
}
inline bool size_index_by_run() {
    static const bool enabled = flow_option("STRATA_DS4_AI_RUN", "DS4_AI_RUN");
    return enabled;
}
struct IndexSlab { int rows; long long stride; };
// Only iq and bm grow up to 128 rows. The score matrix has a fixed element budget.
inline IndexSlab index_slab(int rows, long long stride, long long keys, long long candidate_keys) {
    if (rows<=0 || stride<=0 || keys<=0 || candidate_keys<0 || keys>stride || candidate_keys>stride ||
        stride>INT64_MAX/128 || rows>128) return {rows,stride};
    const auto width=std::min(stride, ((std::max(keys,candidate_keys)+127)/64)*64);
    const auto fit=(rows*stride/width)/32*32;
    return {std::max(rows,int(std::min(128LL,fit))),width};
}
inline bool contiguous_copy_dma(bool pinned, bool slot_pinned, int parts, int matrices) {
    return parts==1 && matrices==1 && (pinned || slot_pinned);
}
}
