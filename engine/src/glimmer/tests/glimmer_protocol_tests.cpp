// engine/src/glimmer/tests/glimmer_protocol_tests.cpp
// Pure host unit tests for Muse-Glimmer wire protocol, BYIELD handling, multimodal prefix cache
// planning/clamping, and SWA/DFlash rollback prefix reuse (#11186, #10996).

#include "glimmer_protocol.hpp"
#include "glimmer_planner.hpp"
#include "glimmer_runtime_flags.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace strata::glimmer;

namespace {

int g_fails = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_fails;
    }
}

#define CHECK(c, m) check((c), (m), __LINE__)

void test_byield_command() {
    CHECK(is_byield_command("BYIELD"), "bare BYIELD recognized");
    CHECK(is_byield_command("BYIELD 0"), "BYIELD 0 recognized");
    CHECK(is_byield_command("BYIELD 7"), "BYIELD 7 recognized");
    CHECK(!is_byield_command("BYIELDX 0"), "BYIELDX rejected");
    CHECK(!is_byield_command("GEN 8 1,2,3"), "GEN not BYIELD");
    CHECK(!is_byield_command("STOP"), "STOP not BYIELD");
    std::printf("[PASS] test_byield_command\n");
}

void test_image_hash_and_bf16() {
    const uint8_t a[] = {0x89, 0x50, 0x4E, 0x47, 0x01, 0x02};
    const uint8_t b[] = {0x89, 0x50, 0x4E, 0x47, 0x01, 0x03};
    const uint64_t ha = hash_image_bytes(a, sizeof(a));
    const uint64_t hb = hash_image_bytes(b, sizeof(b));
    CHECK(ha != hb, "distinct bytes must hash differently");
    const uint64_t ca1 = mix_vision_config_hash(ha, 896, 14, 2, 6656);
    const uint64_t ca2 = mix_vision_config_hash(ha, 448, 14, 2, 6656);
    CHECK(ca1 != ca2, "vision geometry must affect mixed hash");

    constexpr int32_t kVocab = 200000;
    const int32_t id0 = make_vision_prefix_id(ca1, 0, kVocab);
    const int32_t id1 = make_vision_prefix_id(ca1, 1, kVocab);
    const int32_t idb0 = make_vision_prefix_id(mix_vision_config_hash(hb, 896, 14, 2, 6656), 0, kVocab);
    CHECK(id0 >= kVocab && id1 >= kVocab && idb0 >= kVocab, "vision prefix IDs must be >= vocab_size");
    CHECK(id0 != id1, "distinct token indices must yield distinct vision IDs");
    CHECK(id0 != idb0, "distinct image hashes must yield distinct vision IDs");

    const std::vector<float> src = {0.0f, 1.0f, -2.5f, 3.1415926f, 1e-4f};
    const auto bf16 = pack_f32_to_bf16_rne(src);
    const auto dst = unpack_bf16_to_f32(bf16);
    CHECK(dst.size() == src.size(), "bf16 roundtrip size");
    CHECK(dst[0] == 0.0f && dst[1] == 1.0f && dst[2] == -2.5f, "exact bf16 values");
    CHECK(std::fabs(dst[3] - src[3]) < 0.02f, "pi bf16 tolerance");
    std::printf("[PASS] test_image_hash_and_bf16\n");
}

void test_multimodal_plan_and_prefix_reuse() {
    constexpr int32_t kVocab = 201088;
    constexpr int kMaxCtx = 131072;
    const uint64_t hashA = mix_vision_config_hash(0x1111222233334444ULL, 896, 14, 2, 6656);
    const uint64_t hashB = mix_vision_config_hash(0x5555666677778888ULL, 896, 14, 2, 6656);

    // Turn 1: [10, 11, <|image_start|>, <patch>, <|image_end|>, 20, 21, 22] with image A (4 tokens)
    std::vector<int32_t> t1_ids = {10, 11, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 20, 21, 22};
    std::vector<std::string> t1_imgs = {"imgA.png"};
    PatchPlan pp1;
    std::string err;
    CHECK(plan_patch_segments(t1_ids, t1_imgs, pp1, err), "plan_patch_segments turn 1");
    MultimodalPlan mp1;
    CHECK(build_multimodal_plan(pp1, {{hashA, 4}}, kVocab, kMaxCtx, mp1, err), "build_multimodal_plan turn 1");
    CHECK(mp1.total_tokens == 11, "turn 1 expanded length = 3 + 4 + 4 = 11");
    CHECK(mp1.tail_is_text, "turn 1 tail is text");

    // Simulate Turn 1 cached_prompt = mp1.expanded_ids + [100, 101] (generated)
    std::vector<int32_t> cached = mp1.expanded_ids;
    cached.push_back(100);
    cached.push_back(101);

    // Turn 2: append-only follow-up with same image A -> must reuse ALL 13 tokens (3+4+4+2)!
    std::vector<int32_t> t2_ids = {10, 11, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 20, 21, 22, 100, 101, 102, 200, 201};
    PatchPlan pp2;
    CHECK(plan_patch_segments(t2_ids, t1_imgs, pp2, err), "plan_patch_segments turn 2");
    MultimodalPlan mp2;
    CHECK(build_multimodal_plan(pp2, {{hashA, 4}}, kVocab, kMaxCtx, mp2, err), "build_multimodal_plan turn 2");
    const int reuse2 = match_target_prefix_ids(
        cached, mp2.expanded_ids, true,
        [&](int m) { return clamp_multimodal_prefix_reuse(mp2, m); },
        2048, 4096, 0);
    CHECK(reuse2 == 13, "append-only turn 2 must reuse all 13 tokens including unchanged image A");

    // Turn 3: image replaced with B -> must clamp to 3 (text + <|image_start|> before image), never reuse image A!
    MultimodalPlan mp3;
    CHECK(build_multimodal_plan(pp2, {{hashB, 4}}, kVocab, kMaxCtx, mp3, err), "build_multimodal_plan turn 3");
    const int reuse3 = match_target_prefix_ids(
        cached, mp3.expanded_ids, true,
        [&](int m) { return clamp_multimodal_prefix_reuse(mp3, m); },
        2048, 4096, 0);
    CHECK(reuse3 == 3, "swapped image B must reuse only 3 text tokens before image");

    // Turn 4: image A unchanged + 2nd image B appended -> must reuse all 13 tokens before new text/image B!
    std::vector<int32_t> t4_ids = {10, 11, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 20, 21, 22, 100, 101, 102, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 300};
    std::vector<std::string> t4_imgs = {"imgA.png", "imgB.png"};
    PatchPlan pp4;
    CHECK(plan_patch_segments(t4_ids, t4_imgs, pp4, err), "plan_patch_segments turn 4");
    MultimodalPlan mp4;
    CHECK(build_multimodal_plan(pp4, {{hashA, 4}, {hashB, 4}}, kVocab, kMaxCtx, mp4, err), "build_multimodal_plan turn 4");
    const int reuse4 = match_target_prefix_ids(
        cached, mp4.expanded_ids, true,
        [&](int m) { return clamp_multimodal_prefix_reuse(mp4, m); },
        2048, 4096, 0);
    CHECK(reuse4 == 13, "adding 2nd image must still reuse all 13 prior tokens including image A");

    // Boundary clamp: if cached somehow matched 5 (middle of image A [3..7)), clamp down to 3.
    CHECK(clamp_multimodal_prefix_reuse(mp2, 5) == 3, "mid-image match must clamp down to image start");
    CHECK(clamp_multimodal_prefix_reuse(mp2, mp2.total_tokens) == mp2.total_tokens - 1,
          "full match must leave at least 1 tail token");

    std::printf("[PASS] test_multimodal_plan_and_prefix_reuse\n");
}

void test_dflash_rollback_and_swa_ring_policy() {
    // Reproduces Aidevthings's #11186 sequence: 18,000-token shared prefix, swa_ring=6144, draft_ring=2080.
    constexpr int kPrefix = 18000;
    constexpr int kTargetSw = 2048;
    constexpr int kTargetRing = 6144;
    constexpr int kDraftRing = 2080;

    auto make_prompt = [&](int tail_len, int32_t tail_seed) {
        std::vector<int32_t> p(static_cast<size_t>(kPrefix + tail_len));
        for (int i = 0; i < kPrefix; ++i) p[static_cast<size_t>(i)] = (i % 1000) + 1;
        for (int i = 0; i < tail_len; ++i) p[static_cast<size_t>(kPrefix + i)] = tail_seed + (i % 500);
        return p;
    };

    std::vector<int32_t> cached;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;

    auto run_turn = [&](int tail_len, int32_t seed, int gen_len, int expect_cached) {
        auto p = make_prompt(tail_len, seed);
        const int c = match_target_prefix_ids(cached, p, true, nullptr, kTargetSw, kTargetRing, target_swa_oldest);
        CHECK(c == expect_cached, "expected exact target prefix cache hit");
        if (c == 0) {
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
        } else {
            const int64_t df_resume = compute_draft_resume_floor(c, draft_kv_oldest, draft_kv_valid_from);
            CHECK(df_resume <= c, "draft resume floor must never exceed cached prefix");
            draft_kv_oldest = df_resume;
            draft_kv_valid_from = df_resume;
        }
        const int64_t end_pos = static_cast<int64_t>(p.size()) + gen_len;
        const int64_t t_evict = end_pos - kTargetRing;
        if (t_evict > target_swa_oldest) target_swa_oldest = t_evict;
        const int64_t d_evict = end_pos - kDraftRing;
        if (d_evict > draft_kv_oldest) draft_kv_oldest = d_evict;
        cached = p;
        for (int g = 0; g < gen_len - 1; ++g) cached.push_back(9000 + g);
    };

    // Exact 8-turn sequence from #11186 + an extreme 3,500-token rollback still within target SWA slack!
    run_turn(500,  2000, 8, 0);       // cold
    run_turn(500,  3000, 8, kPrefix); // 500 tok rollback -> hit
    run_turn(1000, 4000, 8, kPrefix); // 500 tok rollback -> hit
    run_turn(200,  5000, 8, kPrefix); // 1000 tok rollback -> PREVIOUSLY HARD MISS (0), NOW HIT 18,000!
    run_turn(1200, 6000, 8, kPrefix); // hit
    run_turn(200,  7000, 8, kPrefix); // 1200 tok rollback -> PREVIOUSLY HARD MISS (0), NOW HIT 18,000!
    run_turn(1500, 8000, 8, kPrefix); // hit
    run_turn(200,  8500, 8, kPrefix); // 1500 tok rollback -> PREVIOUSLY HARD MISS (0), NOW HIT 18,000!
    run_turn(3500, 8600, 8, kPrefix); // ends at 21,508 -> target_swa_oldest=15,364 <= 15,953, draft_kv_oldest=19,428 > 18,000
    run_turn(200,  8700, 8, kPrefix); // 3500 tok rollback (df_floor > cached) -> STILL HIT 18,000!

    // Target SWA actually evicted (rollback > 4096): must safely fall back to 0!
    run_turn(5000, 8800, 8, kPrefix); // ends at 23,008 -> target_swa_oldest=16,864 > earliest_target(18,000)=15,953
    run_turn(200,  8900, 8, 0);       // target SWA truly evicted -> safe miss 0

    // Continuation validation checks
    CHECK(validate_explicit_continuation(100, 120, 1000, true, 100, 2048, 4096, 0) != nullptr,
          "corrupted KV must reject pos0 > 0");
    CHECK(validate_explicit_continuation(101, 120, 1000, false, 100, 2048, 4096, 0) != nullptr,
          "pos0 > kv_valid_end must reject");
    CHECK(validate_explicit_continuation(100, 120, 1000, false, 100, 2048, 4096, 0) == nullptr,
          "valid continuation must pass");

    std::printf("[PASS] test_dflash_rollback_and_swa_ring_policy\n");
}

void test_planner_swa_env_prefill_chunk_parity() {
    // Regression test for P1-3: GLIMMER_PREFILL_CHUNK=512 via env without CLI override
    // must produce identical SWA ring rows and bytes in both plan_glimmer_placement()
    // and compute_glimmer_swa_ring_spec() for C1 and C4 (no 351 vs 624 MiB mismatch).
    const auto flags = GlimmerRuntimeFlags::from_env([](const char* name) -> const char* {
        if (std::strcmp(name, "GLIMMER_PREFILL_CHUNK") == 0) return "512";
        return nullptr;
    });
    CHECK(flags.prefill_chunk == 512, "GLIMMER_PREFILL_CHUNK=512 parsed");

    auto make_req = [&](int parallel, int chunk_override) {
        GlimmerPlacementRequest req{};
        req.vram_bytes[0] = 24ull * kGiB;
        req.n_gpus = 1;
        req.sm_major = 8;
        req.sm_minor = 6;
        req.sm_count = 82;
        req.host_ram_available_bytes = 64ull * kGiB;
        req.host_pin_ceiling_bytes = 32ull * kGiB;
        req.requested_ctx = 65536;
        req.requested_parallel = parallel;
        req.kv_override = GlimmerKvFormat::Q8_0;
        req.swa_kv_override = GlimmerKvFormat::Bf16;
        req.prefill_chunk_override = chunk_override;
        req.draft_policy = GlimmerDraftPolicy::Off;
        req.head_and_norms_bytes = 256ull * kMiB;
        for (int l = 0; l < kGlimmerLayers; ++l) {
            req.layer_non_ffn_bytes[static_cast<size_t>(l)] = 64ull * kMiB;
            req.layer_ffn_bytes[static_cast<size_t>(l)] = 160ull * kMiB;
        }
        return req;
    };

    // 1) C4, ctx=65536, SWA BF16, GLIMMER_PREFILL_CHUNK=512 (env only, no CLI override)
    {
        const auto req = make_req(/*parallel=*/4, /*chunk_override=*/flags.prefill_chunk);
        const auto plan = plan_glimmer_placement(req);
        const auto rt_spec = compute_glimmer_swa_ring_spec(
            plan.ctx, kGlimmerSwaWindow, plan.prefill_chunk, 16, plan.parallel,
            /*chunk_override=*/(req.prefill_chunk_override > 0),
            /*has_cpu_ffn=*/(plan.total_cpu_ffn_bytes > 0),
            /*paged_batch=*/(plan.parallel > 1 && req.n_gpus == 1));
        CHECK(plan.prefill_chunk == 512, "C4 env chunk must remain 512");
        CHECK(rt_spec.batch_prefill_chunk == 256, "C4 paged batch_prefill_chunk must clamp to 256");
        CHECK(plan.swa_ring_tokens == 2304, "C4 env SWA ring must be 2048+256=2304");
        CHECK(rt_spec.alloc_cap == plan.swa_ring_tokens, "C4 runtime SWA alloc_cap must equal planner");
        CHECK(plan.swa_kv_bytes == 351ull * kMiB, "C4 SWA BF16 must be exactly 351 MiB (not 624 MiB)");
    }

    // 2) C1, ctx=65536, SWA BF16, GLIMMER_PREFILL_CHUNK=512 (env only, no CLI override)
    {
        const auto req = make_req(/*parallel=*/1, /*chunk_override=*/flags.prefill_chunk);
        const auto plan = plan_glimmer_placement(req);
        const auto rt_spec = compute_glimmer_swa_ring_spec(
            plan.ctx, kGlimmerSwaWindow, plan.prefill_chunk, 16, plan.parallel,
            /*chunk_override=*/(req.prefill_chunk_override > 0),
            /*has_cpu_ffn=*/(plan.total_cpu_ffn_bytes > 0),
            /*paged_batch=*/false);
        CHECK(plan.prefill_chunk == 512, "C1 env chunk must remain 512");
        CHECK(plan.swa_ring_tokens == 2560, "C1 env SWA ring must be 2048+512=2560");
        CHECK(rt_spec.alloc_cap == plan.swa_ring_tokens, "C1 runtime SWA alloc_cap must equal planner");
        CHECK(plan.swa_kv_bytes == 39ull * 2560ull * 1024ull, "C1 SWA BF16 must be 97.5 MiB");
    }

    // 3) C64, ctx=65536, SWA BF16 (auto chunk) -> 2112 rows / 5148 MiB
    {
        const auto req = make_req(/*parallel=*/64, /*chunk_override=*/0);
        const auto plan = plan_glimmer_placement(req);
        const auto rt_spec = compute_glimmer_swa_ring_spec(
            plan.ctx, kGlimmerSwaWindow, plan.prefill_chunk, 16, plan.parallel,
            /*chunk_override=*/false, /*has_cpu_ffn=*/(plan.total_cpu_ffn_bytes > 0), /*paged_batch=*/true);
        CHECK(plan.swa_ring_tokens == 2112, "C64 auto SWA ring must be 2048+64=2112");
        CHECK(rt_spec.alloc_cap == 2112, "C64 runtime SWA alloc_cap must equal planner");
        CHECK(plan.swa_kv_bytes == 5148ull * kMiB, "C64 SWA BF16 must be exactly 5148 MiB");
    }

    // 4) C1, ctx=65536, auto chunk with ample VRAM -> dynamic chunk=4096, ring=6144
    {
        auto req = make_req(/*parallel=*/1, /*chunk_override=*/0);
        req.vram_bytes[0] = 32ull * kGiB;
        const auto plan = plan_glimmer_placement(req);
        const auto rt_spec = compute_glimmer_swa_ring_spec(
            plan.ctx, kGlimmerSwaWindow, plan.prefill_chunk, 16, plan.parallel,
            /*chunk_override=*/false, /*has_cpu_ffn=*/(plan.total_cpu_ffn_bytes > 0), /*paged_batch=*/false);
        CHECK(plan.prefill_chunk == 4096, "C1 ample VRAM dynamic chunk must scale to 4096");
        CHECK(plan.swa_ring_tokens == 6144, "C1 ample VRAM SWA ring must be 2048+4096=6144");
        CHECK(rt_spec.alloc_cap == plan.swa_ring_tokens, "C1 auto runtime SWA alloc_cap must equal planner");
    }

    std::printf("[PASS] test_planner_swa_env_prefill_chunk_parity\n");
}

} // namespace

int main() {
    test_byield_command();
    test_image_hash_and_bf16();
    test_multimodal_plan_and_prefix_reuse();
    test_dflash_rollback_and_swa_ring_policy();
    test_planner_swa_env_prefill_chunk_parity();
    if (g_fails > 0) {
        std::fprintf(stderr, "glimmer_protocol_tests FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("ALL glimmer_protocol_tests PASSED\n");
    return 0;
}
