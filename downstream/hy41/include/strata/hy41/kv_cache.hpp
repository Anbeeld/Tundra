#pragma once
#include "strata/hy41/kv_format.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::hy41_flash {

struct Geometry;

/// Per-block storage mode in KvCache.
enum class KvBlockKind : uint8_t {
    LinearVram = 0,   ///< Full [max_tokens] in VRAM (legacy default & multi-GPU DSA).
    SwaRingVram = 1,  ///< Circular power-of-2 ring [ring_cap] in VRAM for sliding-window blocks.
    DsaTiered = 2,    ///< Pinned 8-ch DDR4 backing [max_tokens] + VRAM prefix/recent hot cache + gather staging.
};

/// Store one compressed latent and rotary key per token and layer.
struct KvCache {
    int n_blocks = 0, kv_lora = 0, n_rot = 0, max_tokens = 0;
    int len = 0;                      ///< tokens appended so far
    int format = kKvF16;              ///< One physical format for every copy of a row.
    bool tensor_core() const { return format != kKvF32; }
    bool legacy_q8() const { return format == kKvQ8; }
    std::vector<void*> kv_cmpr;       ///< Device latent rows, including any scales
    std::vector<void*> k_pe;          ///< Device rotary rows

    /// Per-block physical capacity and storage kind (empty/LinearVram for legacy init).
    std::vector<int> block_cap;       ///< physical slots allocated in VRAM for each block
    std::vector<uint8_t> block_kind;  ///< KvBlockKind per block
    std::vector<uint8_t> peer_owner;  ///< DSA layer owner, empty on a single device
    int swa_window = 0;               ///< sliding window size W (e.g. 512)
    int swa_ring_cap = 0;             ///< power-of-2 ring capacity for SWA blocks (0 if disabled)

    /// Tiered paged DSA backing (allocated only for DsaTiered blocks).
    static constexpr int kDsaPageTokens = 64;
    int dsa_prefix_slots = 0;         ///< pinned early tokens [0, dsa_prefix_slots) kept hot in VRAM
    int dsa_recent_slots = 0;         ///< power-of-2 circular ring of most recent tokens in VRAM (kv_cmpr/k_pe)
    int dsa_gather_max_rows = 0;      ///< capacity of shared contiguous gather staging buffer
    std::vector<void*> dsa_prefix_cmpr;    ///< per block, device [dsa_prefix_slots]
    std::vector<void*> dsa_prefix_pe;      ///< per block, device [dsa_prefix_slots]
    std::vector<void*> host_kv_cmpr;       ///< per block, pinned mapped host [max_tokens]
    std::vector<void*> host_k_pe;          ///< per block, pinned mapped host [max_tokens]
    std::vector<void*> dev_host_kv_cmpr;   ///< device alias of host_kv_cmpr (zero-copy PCIe)
    std::vector<void*> dev_host_k_pe;      ///< device alias of host_k_pe (zero-copy PCIe)
    void* dsa_gather_cmpr = nullptr;       ///< shared VRAM staging [dsa_gather_max_rows]
    void* dsa_gather_pe = nullptr;         ///< shared VRAM staging [dsa_gather_max_rows]
    int32_t* dsa_gather_sel = nullptr;     ///< shared device remapped slot indices [dsa_gather_max_rows]

    /// True if block `b` uses a circular SWA ring buffer.
    bool is_swa_ring(int b) const {
        return b >= 0 && b < (int) block_kind.size() && block_kind[(std::size_t) b] == (uint8_t) KvBlockKind::SwaRingVram;
    }
    /// True if block `b` uses tiered host-DDR4 + VRAM hot cache.
    bool is_dsa_tiered(int b) const {
        return b >= 0 && b < (int) block_kind.size() && block_kind[(std::size_t) b] == (uint8_t) KvBlockKind::DsaTiered;
    }
    /// Physical VRAM slot capacity of block `b`.
    int cap_of(int b) const {
        return (b >= 0 && b < (int) block_cap.size() && block_cap[(std::size_t) b] > 0)
                   ? block_cap[(std::size_t) b]
                   : max_tokens;
    }
    /// Power-of-2 ring mask (`cap - 1`) for an SWA ring block, or 0 for linear blocks.
    int ring_mask_of(int b) const { return is_swa_ring(b) ? (cap_of(b) - 1) : 0; }

    ~KvCache();
    KvCache() = default;
    KvCache(const KvCache&) = delete;
    KvCache& operator=(const KvCache&) = delete;
};

inline int kv_format(const KvCache& c) { return c.format; }

/// Allocate for `n_blocks` blocks and `max_tokens` positions (all linear in VRAM).
/// The first form resolves the selected type or legacy preset; the second names the physical layout.
bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, std::string& err);
bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format, std::string& err);

/// Geometry-aware allocation: SWA blocks get an O(W) circular ring buffer (STRATA_HY4_FLASH_SWA_RING, default 1),
/// and DSA blocks optionally use tiered pinned-DDR4 + VRAM hot cache (STRATA_HY4_FLASH_DSA_TIERED=1).
bool kv_cache_init_hybrid(KvCache& c, const std::vector<bool>& is_sliding, int sliding_window,
                          int kv_lora, int n_rot, int max_tokens, int prefill_chunk, int format,
                          std::string& err, int force_swa_ring = -1, int force_dsa_tiered = -1,
                          int dsa_vram_pages_override = 0);
bool kv_cache_init(KvCache& c, const Geometry& g, int max_tokens, int prefill_chunk, std::string& err);

/// Compute the power-of-2 ring capacity for an SWA block given window W and max single-call chunk.
int kv_cache_swa_ring_cap(int sliding_window, int prefill_chunk, int max_tokens);

/// Resolve per session, not once per process: an adapter can be reopened.
int kv_cache_format_default();

/// STRATA_HY4_FLASH_SWA_RING=1|0 (default 1 for hybrid init).
bool kv_cache_swa_ring_default();

/// STRATA_HY4_FLASH_DSA_TIERED=1|0 (default 0; 1 enables 1x 3090 tiered pinned-DDR4 DSA KV).
bool kv_cache_dsa_tiered_default();

/// Append `n_tok` tokens' rows for one block at offset `at`, from the tensors `mla_project` produced.
/// `at + n_tok` must be within `max_tokens`.
bool kv_cache_append(KvCache& c, int block, int at, const float* kv_cmpr, const float* k_pe, int n_tok,
                     std::string& err, void* stream);

/// The same, with the position read from the DEVICE - what a captured graph needs, since the offset grows
/// by one every token and a graph bakes its node parameters.
bool kv_cache_append_dev(KvCache& c, int block, const int32_t* d_at, const float* kv_cmpr,
                         const float* k_pe, int n_tok, std::string& err, void* stream);

/// Prepare attention pointers for a DsaTiered block:
/// - If dense and n_kv <= dsa_recent_slots: returns VRAM hot buffer directly (zero gather).
/// - If sparse (sel != nullptr) and n_tok * n_sel <= dsa_gather_max_rows: gathers selected slots from VRAM
///   prefix/recent hot caches (HBM) and pinned DDR4 cold backing (zero-copy PCIe) into contiguous VRAM staging,
///   and emits remapped slot indices in `out_sel`.
/// - Otherwise (large prefill chunks with sparse selection): exposes zero-copy pinned DDR4 device pointers.
struct KvAttnView {
    const void* kv_cmpr = nullptr;
    const void* k_pe = nullptr;
    const int32_t* sel = nullptr;
    int kv_stride = 0;
    int n_kv = 0;
    const int32_t* d_n_kv = nullptr;
    bool gathered = false;
    bool kv_pos_linear = false;
    int ring_mask = 0;
};

bool kv_cache_prepare_attn(const KvCache& c, int block, int n_tok, int n_kv, const int32_t* d_n_kv,
                           const int32_t* sel, int n_sel, KvAttnView& view, std::string& err, void* stream,
                           const uint8_t* tree_mask = nullptr, const int32_t* tree_pos = nullptr);

/// Bytes a linear cache of this shape occupies, for a budget line.
std::size_t kv_cache_bytes(int n_blocks, int kv_lora, int n_rot, int max_tokens, int format);

/// Actual VRAM and pinned host bytes occupied by an initialized KvCache.
std::size_t kv_cache_vram_bytes(const KvCache& c);
std::size_t kv_cache_host_bytes(const KvCache& c);

}  // namespace strata::hy41_flash
