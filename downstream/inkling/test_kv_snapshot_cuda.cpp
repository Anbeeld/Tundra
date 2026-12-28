// MIT License, Copyright (c) 2026 alesha-pro
// Negative and positive contract test for raw CUDA parked snapshots (CPK2):
// verifies equal-size KV formats (fp16 vs bf16, both 4096 B/visit) cannot alias
// through parked_from_bytes() or unpark_slot(), and that rejected unpark leaves
// the destination slot uncorrupted.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../../engine/src/inkling2/ink_backend.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace ink2;

namespace {

bool run_one_token(InkBackend& b, int slot, int pos, int tok, int vocab, std::vector<float>& logits) {
    StepBatch sb;
    sb.push(slot, pos, tok, true);
    logits.assign(static_cast<size_t>(vocab), 0.0f);
    std::string err;
    if (!b.forward_batch(sb, logits.data(), nullptr, err)) {
        std::fprintf(stderr, "forward_batch failed: %s\n", err.c_str());
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <inkling.gguf>\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    InkModelFile mf;
    std::string err;
    if (!mf.open(model_path, err)) {
        std::fprintf(stderr, "open model failed: %s\n", err.c_str());
        return 1;
    }
    const int vocab = mf.m.c.vocab_unpadded;

    auto make_backend = [&](KvDtype dt) -> std::unique_ptr<InkBackend> {
        BackendOpts opts;
        opts.max_ctx = 512;
        opts.parallel = 1;
        opts.kv_dtype = dt;
        opts.kv_dtype_auto = false;
        opts.enable_dspark = false;
        auto b = make_cuda_backend();
        assert(b != nullptr);
        std::string berr;
        if (!b->init(mf, opts, berr)) {
            std::fprintf(stderr, "init(%s) failed: %s\n", kv_dtype_name(dt), berr.c_str());
            return nullptr;
        }
        return b;
    };

    // 1. Park an FP16 conversation (4 tokens), serialize its raw CPK2 bytes, and keep one live ParkedState object.
    std::vector<uint8_t> fp16_bytes;
    std::unique_ptr<InkBackend::ParkedState> fp16_live;
    std::string fp16_id;
    std::vector<float> fp16_next_ref;
    {
        auto b_fp16 = make_backend(KvDtype::FP16);
        assert(b_fp16 && b_fp16->can_park());
        fp16_id = b_fp16->conversation_identity();
        assert(!fp16_id.empty());

        const int s = 0;
        assert(b_fp16->alloc_slot(s, 512, KvDtype::FP16, err));
        StepBatch prefill;
        const int prompt[4] = {1, 42, 128, 777};
        for (int i = 0; i < 4; ++i) prefill.push(s, i, prompt[i], i == 3);
        std::vector<float> pf_logits(static_cast<size_t>(vocab), 0.0f);
        assert(b_fp16->forward_batch(prefill, pf_logits.data(), nullptr, err));
        assert(b_fp16->save_prompt_checkpoint(s, 4));

        auto parked = b_fp16->park_slot(s, 4);
        assert(parked != nullptr);
        assert(parked->serialize(fp16_bytes));
        assert(fp16_bytes.size() > 100);
        // Header magic must be "CPK2"
        assert(std::memcmp(fp16_bytes.data(), "CPK2", 4) == 0);

        // Positive roundtrip: FP16 bytes -> FP16 backend
        auto loaded = b_fp16->parked_from_bytes(fp16_bytes.data(), fp16_bytes.size());
        assert(loaded != nullptr);
        assert(b_fp16->unpark_slot(s, 4, *loaded));
        assert(run_one_token(*b_fp16, s, 4, 55, vocab, fp16_next_ref));

        // Keep an in-memory FP16 ParkedState to test direct unpark_slot() rejection on BF16!
        fp16_live = b_fp16->parked_from_bytes(fp16_bytes.data(), fp16_bytes.size());
        assert(fp16_live != nullptr);
    }

    // 2. Initialize BF16 backend (same 4096 B/visit size as FP16!) and verify all cross-format rejections!
    std::vector<uint8_t> bf16_bytes;
    {
        auto b_bf16 = make_backend(KvDtype::BF16);
        assert(b_bf16 && b_bf16->can_park());
        const std::string bf16_id = b_bf16->conversation_identity();
        assert(!bf16_id.empty() && bf16_id != fp16_id);

        // 2a. Raw FP16 bytes MUST be rejected by BF16 parked_from_bytes()!
        assert(b_bf16->parked_from_bytes(fp16_bytes.data(), fp16_bytes.size()) == nullptr);

        // 2b. Prefill & park a valid BF16 conversation and record its reference next-token logits
        const int s = 0;
        assert(b_bf16->alloc_slot(s, 512, KvDtype::BF16, err));
        StepBatch prefill;
        const int prompt[4] = {1, 42, 128, 777};
        for (int i = 0; i < 4; ++i) prefill.push(s, i, prompt[i], i == 3);
        std::vector<float> pf_logits(static_cast<size_t>(vocab), 0.0f);
        assert(b_bf16->forward_batch(prefill, pf_logits.data(), nullptr, err));
        assert(b_bf16->save_prompt_checkpoint(s, 4));

        auto bf16_parked = b_bf16->park_slot(s, 4);
        assert(bf16_parked != nullptr);
        assert(bf16_parked->serialize(bf16_bytes));
        assert(bf16_bytes.size() == fp16_bytes.size());  // Equal-size formats!

        // Positive roundtrip: BF16 bytes -> BF16 backend
        auto bf16_loaded = b_bf16->parked_from_bytes(bf16_bytes.data(), bf16_bytes.size());
        assert(bf16_loaded != nullptr);
        assert(b_bf16->unpark_slot(s, 4, *bf16_loaded));
        std::vector<float> bf16_next_ref;
        assert(run_one_token(*b_bf16, s, 4, 55, vocab, bf16_next_ref));

        // 2c. Restore BF16 slot to pos 4, then attempt direct in-memory FP16 ParkedState -> BF16 unpark_slot!
        auto bf16_ok2 = b_bf16->parked_from_bytes(bf16_bytes.data(), bf16_bytes.size());
        assert(bf16_ok2 && b_bf16->unpark_slot(s, 4, *bf16_ok2));
        assert(!b_bf16->unpark_slot(s, 4, *fp16_live));
        // Verify slot 0 on BF16 was NOT corrupted by the rejected unpark attempt!
        std::vector<float> bf16_after;
        assert(run_one_token(*b_bf16, s, 4, 55, vocab, bf16_after));
        assert(std::memcmp(bf16_next_ref.data(), bf16_after.data(), bf16_next_ref.size() * sizeof(float)) == 0);

        // 2d. Tampered header checks (legacy CPK1 magic, tampered kv_dtype, tampered layout_hash)
        {
            std::vector<uint8_t> bad_magic = bf16_bytes;
            bad_magic[3] = '1';  // "CPK1"
            assert(b_bf16->parked_from_bytes(bad_magic.data(), bad_magic.size()) == nullptr);

            std::vector<uint8_t> bad_dtype = bf16_bytes;
            const int32_t wrong_dt = static_cast<int32_t>(KvDtype::FP16);
            std::memcpy(bad_dtype.data() + 4 + 4 * 4, &wrong_dt, sizeof(wrong_dt));
            assert(b_bf16->parked_from_bytes(bad_dtype.data(), bad_dtype.size()) == nullptr);

            std::vector<uint8_t> bad_hash = bf16_bytes;
            bad_hash[4 + 5 * 4] ^= 0xFFu;
            assert(b_bf16->parked_from_bytes(bad_hash.data(), bad_hash.size()) == nullptr);
        }
    }

    // 3. Reverse direction: BF16 raw bytes -> FP16 backend must also be rejected!
    {
        auto b_fp16_rev = make_backend(KvDtype::FP16);
        assert(b_fp16_rev != nullptr);
        assert(b_fp16_rev->parked_from_bytes(bf16_bytes.data(), bf16_bytes.size()) == nullptr);
    }

    std::printf("test_kv_snapshot_cuda OK (fp16=%zu B, bf16=%zu B, cross-format rejected, slot intact)\n",
                fp16_bytes.size(), fp16_bytes.size());
    return 0;
}
