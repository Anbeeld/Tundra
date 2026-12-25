#pragma once
#include <cstdint>
namespace strata::kernels {
void route_plan16_launch(const float* logits, int32_t* ids, float* weights, int n_tok, const int32_t* res_layer,
                         const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                         long long capx, void* stream, uint32_t* plan_err);
}
