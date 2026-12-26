// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Alexey Fateev (alesha-pro)
#pragma once
// shuntmod plugin API: the host side of external trained modules.
//
// A model runner never learns what an ExpertNet, a control vector or a drafter
// is. It calls a handful of hooks on a HookChain (hook_chain.hpp); the modules
// behind them are chosen on the command line and attach to any model family:
//
//   --expert-predictor <file.gguf>   IExpertPredictorPlugin
//   --cvec <file.gguf[:scale]>       IControlVectorPlugin (ControlBank)
//   --specdec <kind>                 ISpecDrafterPlugin
//   --router-plugin <name[:arg]>     IRouterPlugin
//   --looped-adapter <file.gguf>     ILoopedAdapterPlugin
//
// Rules every implementation follows:
//   * Hook calls sit in the per-layer hot loop. They do not allocate, do not
//     block on the device and enqueue their work on the stream they are given.
//   * Device pointers are borrowed for the duration of the call.
//   * Loading, validation and attachment are cold-path work and may allocate.
//
// This header holds no CUDA types. A stream is passed as void* (a cudaStream_t
// on NVIDIA builds) so that host code, tests and other backends share it.

#include "shuntmod/plugins/gguf_module_manifest.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace shuntmod::plugins {

class HookChain;

// ---------------------------------------------------------------------------
// Kinds, mask bits, shared value types
// ---------------------------------------------------------------------------

enum class PluginKind : std::uint8_t {
    ExpertPredictor = 0,
    ControlVector = 1,
    SpecDrafter = 2,
    Router = 3,
    LoopedAdapter = 4,
};
inline constexpr int kPluginKindCount = 5;

[[nodiscard]] constexpr std::uint32_t hook_bit(PluginKind kind) noexcept {
    return std::uint32_t{1} << static_cast<unsigned>(kind);
}
inline constexpr std::uint32_t kHookPredictor = hook_bit(PluginKind::ExpertPredictor);
inline constexpr std::uint32_t kHookControlVector = hook_bit(PluginKind::ControlVector);
inline constexpr std::uint32_t kHookSpecDrafter = hook_bit(PluginKind::SpecDrafter);
inline constexpr std::uint32_t kHookRouter = hook_bit(PluginKind::Router);
inline constexpr std::uint32_t kHookLoopedAdapter = hook_bit(PluginKind::LoopedAdapter);

// "expert_predictor", "control_vector", "spec_drafter", "router", "looped_adapter".
[[nodiscard]] const char* plugin_kind_name(PluginKind kind) noexcept;
// The ModuleKind a file must have to back a plugin of this kind.
[[nodiscard]] ModuleKind module_kind_of(PluginKind kind) noexcept;

// Element type of a residual stream or a router score row. The values are the
// GGUF tensor type ids, so a manifest and a hook speak the same numbers.
enum HiddenDtype : int {
    kHiddenF32 = 0,
    kHiddenF16 = 1,
    kHiddenBF16 = 30,
};

// A set of layer indices, 0..255. Hooks that only act on some layers publish
// one, and the chain skips the virtual call for every other layer.
inline constexpr int kMaxHookLayers = 256;

struct LayerSet {
    std::uint64_t words[kMaxHookLayers / 64] = {};

    [[nodiscard]] constexpr bool test(int layer) const noexcept {
        const auto index = static_cast<unsigned>(layer);
        return index < static_cast<unsigned>(kMaxHookLayers) && ((words[index >> 6] >> (index & 63u)) & 1u) != 0;
    }
    constexpr void set(int layer) noexcept {
        const auto index = static_cast<unsigned>(layer);
        if (index < static_cast<unsigned>(kMaxHookLayers)) words[index >> 6] |= std::uint64_t{1} << (index & 63u);
    }
    [[nodiscard]] constexpr bool any() const noexcept {
        std::uint64_t merged = 0;
        for (std::uint64_t word : words) merged |= word;
        return merged != 0;
    }
    [[nodiscard]] constexpr int count() const noexcept {
        int total = 0;
        for (std::uint64_t word : words)
            for (; word != 0; word &= word - 1) ++total;
        return total;
    }
    constexpr void merge(const LayerSet& other) noexcept {
        for (int i = 0; i < kMaxHookLayers / 64; ++i) words[i] |= other.words[i];
    }
    // Layers [begin, end), clipped to 0..kMaxHookLayers.
    [[nodiscard]] static constexpr LayerSet range(int begin, int end) noexcept {
        LayerSet set{};
        if (begin < 0) begin = 0;
        if (end > kMaxHookLayers) end = kMaxHookLayers;
        for (int layer = begin; layer < end; ++layer) set.set(layer);
        return set;
    }
    [[nodiscard]] static constexpr LayerSet all() noexcept { return range(0, kMaxHookLayers); }
    [[nodiscard]] constexpr bool operator==(const LayerSet& other) const noexcept {
        for (int i = 0; i < kMaxHookLayers / 64; ++i)
            if (words[i] != other.words[i]) return false;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Plugin interfaces
// ---------------------------------------------------------------------------

class IPlugin {
public:
    virtual ~IPlugin() = default;
    IPlugin(const IPlugin&) = delete;
    IPlugin& operator=(const IPlugin&) = delete;

    [[nodiscard]] virtual PluginKind kind() const noexcept = 0;
    // A short stable name for logs, for example "expertnet" or "controlbank".
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    // A new request starts, or the KV cache was rewound to `keep_prefix`
    // tokens. Per-sequence state (routing history, drafter cache) is dropped
    // past that point. Cold path.
    virtual void on_reset(std::size_t keep_prefix) { (void)keep_prefix; }

protected:
    IPlugin() = default;
};

// --- Expert predictor (--expert-predictor) ---------------------------------

// What a predictor answers for one lookahead call.
struct ExpertPrediction {
    const std::int32_t* expert_ids = nullptr;  // borrowed, valid until the next call on the same plugin
    int count = 0;                             // 0 when the ids stay on the device
    int target_layer = -1;                     // layer_idx + lookahead()
    bool prefetch_submitted = false;           // the plugin queued the prefetch itself
};

// Where predicted experts go. The tiered expert store implements it and makes
// the named experts resident before the target layer runs.
class IExpertPrefetchSink {
public:
    // Must not block and must not allocate: called from the layer loop.
    virtual void request_prefetch(int target_layer, const std::int32_t* expert_ids, int count) noexcept = 0;

protected:
    ~IExpertPrefetchSink() = default;
};

class IExpertPredictorPlugin : public IPlugin {
public:
    [[nodiscard]] PluginKind kind() const noexcept final { return PluginKind::ExpertPredictor; }

    // How many layers ahead of the tapped layer this predictor looks.
    [[nodiscard]] virtual int lookahead() const noexcept = 0;
    // Layers whose hidden state the predictor wants to see. The default is all.
    [[nodiscard]] virtual LayerSet trigger_layers() const noexcept { return LayerSet::all(); }
    // The sink for predictors that prefetch on their own (GPU mailbox, worker
    // thread). May be null; set before the first hook call.
    virtual void set_prefetch_sink(IExpertPrefetchSink* sink) noexcept { (void)sink; }

    // Called once per triggering layer with the normalized hidden state that
    // feeds its router: `num_tokens` rows on the device. Predict the hot
    // experts of layer `layer_idx + lookahead()`. Either return their ids (the
    // chain forwards them to the sink) or submit the prefetch asynchronously
    // and set `prefetch_submitted`. Never synchronise the stream here.
    virtual ExpertPrediction on_layer_lookahead(int layer_idx, const void* hidden_device_ptr, int num_tokens,
                                                void* cuda_stream) = 0;
};

// --- Control vectors (--cvec) -----------------------------------------------

class IControlVectorPlugin : public IPlugin {
public:
    [[nodiscard]] PluginKind kind() const noexcept final { return PluginKind::ControlVector; }

    // Layers this plugin steers. Other layers never reach on_layer_residual.
    [[nodiscard]] virtual LayerSet layers() const noexcept = 0;

    // Steer the residual stream of `layer_idx` in place: `num_tokens` rows of
    // `hidden_dim` elements of type `dtype` (HiddenDtype) on the device. The
    // work is enqueued on `cuda_stream`.
    virtual void on_layer_residual(int layer_idx, void* hidden_device_ptr, int num_tokens, int hidden_dim,
                                   int dtype, void* cuda_stream) = 0;
};

// --- Speculative drafters (--specdec) ----------------------------------------

// The numbers match shuntmod::core::SpecDecKind (core_bridge.hpp asserts it).
enum class DrafterKind : std::uint8_t {
    None = 0,
    DFlash2 = 2,
    DFly = 3,
    DSpark = 4,
    MTP = 5,
};
// "dflash2", "dfly", "dspark", "mtp", "none".
[[nodiscard]] const char* drafter_kind_name(DrafterKind kind) noexcept;
// Accepts the names above and "off" (None). False for anything else, "auto" included.
[[nodiscard]] bool drafter_kind_from_string(std::string_view text, DrafterKind& out) noexcept;

// One proposed token. Nodes are stored parent first.
struct DraftNode {
    std::int32_t token = -1;
    std::int32_t parent = -1;     // node index; -1 for a child of the last committed token
    float log_prob = 0.0f;        // the drafter's own estimate, 0 when it has none
    std::uint16_t depth = 0;      // 1 for a child of the last committed token
    std::uint16_t reserved = 0;
};
static_assert(sizeof(DraftNode) == 16, "DraftNode is shared with device code and stays 16 bytes");

// A draft tree in caller-owned storage: no allocation per round.
struct DraftTree {
    DraftNode* nodes = nullptr;
    int capacity = 0;
    int count = 0;
};

struct DraftRequest {
    const std::int32_t* history = nullptr;    // committed tokens; the last one is the root of the tree
    std::size_t history_len = 0;
    const void* hidden_device_ptr = nullptr;  // target features at the last committed position, or null
    int hidden_dim = 0;
    int dtype = kHiddenF32;
    int max_nodes = 0;                        // budget of this round, at most traits().max_nodes
    int max_depth = 0;                        // at most traits().max_depth
    void* cuda_stream = nullptr;
};

struct DrafterTraits {
    DrafterKind kind = DrafterKind::None;
    int max_nodes = 0;                 // most nodes one round can propose
    int max_depth = 0;                 // longest accepted run per round
    bool is_tree = false;              // false: every round is a single chain
    bool needs_target_hidden = false;  // reads DraftRequest::hidden_device_ptr
};

// Words per row of an ancestry mask over `nodes` nodes.
[[nodiscard]] constexpr int ancestry_words(int nodes) noexcept { return nodes <= 0 ? 0 : (nodes + 63) / 64; }

// Structural check of a tree: count within capacity, parents before children,
// depths consistent, tokens inside [0, vocab_size) when vocab_size > 0.
[[nodiscard]] bool validate_draft_tree(const DraftTree& tree, int vocab_size, std::string* error = nullptr);

// Row i gets one bit per node that node i may attend to during verification:
// itself and its ancestors. Rows are `words_per_row` 64-bit words, bit j of a
// row is node j. False when the tree is malformed or the rows are too narrow.
[[nodiscard]] bool build_ancestry_mask(const DraftTree& tree, std::uint64_t* mask_rows, int words_per_row) noexcept;

// Greedy acceptance walk. `target_tokens[0]` is the token the target model
// chose after the last committed token; `target_tokens[i + 1]` is its choice
// after node i. Writes the accepted node indices, root to leaf, into
// `accepted_nodes` (capacity entries), sets `next_token` to the target's
// choice after the accepted run, and returns the number of accepted nodes.
[[nodiscard]] int select_accepted_path(const DraftTree& tree, const std::int32_t* target_tokens,
                                       std::int32_t* accepted_nodes, int capacity, std::int32_t* next_token) noexcept;

class ISpecDrafterPlugin : public IPlugin {
public:
    [[nodiscard]] PluginKind kind() const noexcept final { return PluginKind::SpecDrafter; }

    [[nodiscard]] virtual DrafterTraits traits() const noexcept = 0;

    // Propose continuations of request.history into tree->nodes[0, count),
    // parents first. Returns the node count, 0 for "no draft this round"
    // (the engine decodes one token the plain way), or a negative value on error.
    virtual int propose_tree(const DraftRequest& request, DraftTree* tree) = 0;

    // The verification attention mask of a tree this drafter proposed. The
    // default derives it from the parent links; a drafter with a fixed tree
    // shape may return a cached mask instead.
    virtual bool build_ancestry_mask(const DraftTree& tree, std::uint64_t* mask_rows, int words_per_row) const {
        return ::shuntmod::plugins::build_ancestry_mask(tree, mask_rows, words_per_row);
    }

    // The target verified the tree. `accepted_nodes` is the accepted path,
    // root to leaf (possibly empty); `next_token` is the target's token after
    // it. The drafter advances its own state and drops the rejected branches.
    virtual void commit_accepted(const DraftTree& tree, const std::int32_t* accepted_nodes, int accepted_count,
                                 std::int32_t next_token) = 0;
};

// --- Router override (--router-plugin) ---------------------------------------

struct RouterRequest {
    int layer_idx = 0;
    void* scores_device_ptr = nullptr;  // [num_tokens x expert_count] router scores before top-k, editable in place
    int num_tokens = 0;
    int expert_count = 0;
    int top_k = 0;
    int dtype = kHiddenF32;
    void* cuda_stream = nullptr;
};

// Optional outputs for a plugin that selects the experts itself.
struct RouterSelection {
    std::int32_t* expert_ids_device_ptr = nullptr;  // [num_tokens x top_k]
    void* weights_device_ptr = nullptr;             // [num_tokens x top_k], same dtype as the scores
};

enum class RouterAction : std::uint8_t {
    Unchanged = 0,  // nothing was done; the engine routes as usual
    Biased = 1,     // the scores were edited in place; the engine runs its own top-k on them
    Selected = 2,   // the plugin filled RouterSelection; the engine skips its top-k
};

class IRouterPlugin : public IPlugin {
public:
    [[nodiscard]] PluginKind kind() const noexcept final { return PluginKind::Router; }

    [[nodiscard]] virtual LayerSet layers() const noexcept { return LayerSet::all(); }

    // Called after the model's router produced its scores and before expert
    // selection. Returning Selected is only valid when both selection pointers
    // are non-null.
    virtual RouterAction on_router_scores(const RouterRequest& request, const RouterSelection& selection) = 0;
};

// --- Looped depth adapter (--looped-adapter) ---------------------------------

// Blocks [core_begin, core_end) run `passes` times; passes == 1 is the stock model.
struct LoopPlan {
    int core_begin = 0;
    int core_end = 0;
    int passes = 1;
    [[nodiscard]] constexpr bool loops() const noexcept { return passes > 1 && core_end > core_begin; }
    // How many times `block_idx` runs under this plan.
    [[nodiscard]] constexpr int visits(int block_idx) const noexcept {
        return loops() && block_idx >= core_begin && block_idx < core_end ? passes : 1;
    }
};

struct LoopStep {
    int block_idx = 0;
    int pass_idx = 0;    // 0 .. pass_count - 1
    int pass_count = 1;
    void* hidden_device_ptr = nullptr;
    int num_tokens = 0;
    int hidden_dim = 0;
    int dtype = kHiddenF32;
    void* cuda_stream = nullptr;
};

class ILoopedAdapterPlugin : public IPlugin {
public:
    [[nodiscard]] PluginKind kind() const noexcept final { return PluginKind::LoopedAdapter; }

    // The loop to run for one forward pass. `requested_passes` is the
    // per-request override; 0 asks for the adapter's default. Called once per
    // prefill chunk or decode step, not per layer.
    [[nodiscard]] virtual LoopPlan plan_loop(int requested_passes) const noexcept = 0;

    // The adapter's residual step for one visit of one core block, applied in
    // place on the device.
    virtual void on_block_residual(const LoopStep& step) = 0;
};

// ---------------------------------------------------------------------------
// ControlBank: host-side composition of several --cvec files
// ---------------------------------------------------------------------------

enum class ControlMode : std::uint8_t {
    Add = 0,     // h += scale * v
    Ablate = 1,  // h -= scale * (h . d) * d, the backend orthonormalises d
};

// One control vector file in host memory.
struct ControlVector {
    std::string name;                  // for messages; usually the file name
    ControlMode mode = ControlMode::Add;
    int hidden_dim = 0;
    std::vector<std::int32_t> layers;  // one entry per row, ascending; a layer may repeat
    std::vector<float> rows;           // layers.size() * hidden_dim values, row major
};

// Read the "direction.<layer>" F32 tensors of a control vector GGUF whose
// header was already inspected. Bounds checked against the real file.
[[nodiscard]] bool load_control_vector(const std::string& path, const ModuleManifest& manifest, ControlVector& out,
                                       std::string* error);

// Holds every attached control vector with its scale and layer range and keeps
// the per-layer result ready for a backend:
//   * additive vectors are folded into one row per layer, sum(scale_i * v_i),
//     so N files cost one add per layer on the device;
//   * ablation directions are listed per layer with their scales.
// All methods are cold path. Readers and writers must not run concurrently.
class ControlBank {
public:
    struct Projection {
        const float* direction = nullptr;  // hidden_dim values
        float scale = 0.0f;
    };

    ControlBank() = default;
    ControlBank(int layer_count, int hidden_dim);

    // Add one vector, active on layers [layer_begin, layer_end]; layer_end < 0
    // means "through the last layer". Rejects a wrong width, a layer outside
    // the model, non-finite values and an empty selection.
    [[nodiscard]] bool add(ControlVector vector, float scale, int layer_begin, int layer_end, std::string* error);

    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] float scale(std::size_t index) const noexcept;
    [[nodiscard]] std::string_view name(std::size_t index) const noexcept;
    // Change one vector's strength at run time and recompose.
    [[nodiscard]] bool set_scale(std::size_t index, float scale, std::string* error = nullptr);
    void clear() noexcept;

    [[nodiscard]] int layer_count() const noexcept { return layer_count_; }
    [[nodiscard]] int hidden_dim() const noexcept { return hidden_dim_; }

    // Layers with any steering at the current scales.
    [[nodiscard]] LayerSet layers() const noexcept { return active_layers_; }
    // The folded additive row of a layer, or null when the layer has none.
    [[nodiscard]] const float* additive_row(int layer) const noexcept;
    [[nodiscard]] int projection_count(int layer) const noexcept;
    [[nodiscard]] Projection projection(int layer, int index) const noexcept;

    // Changes whenever the composed result changes. A backend compares it with
    // the epoch of its device copy to know when to upload again.
    [[nodiscard]] std::uint64_t epoch() const noexcept { return epoch_; }

private:
    struct Entry {
        ControlVector vector;
        float scale = 1.0f;
        int layer_begin = 0;
        int layer_end = 0;  // inclusive
    };
    struct ProjectionRef {
        std::uint32_t entry = 0;
        std::uint32_t row = 0;
    };

    [[nodiscard]] bool compose();

    int layer_count_ = 0;
    int hidden_dim_ = 0;
    std::uint64_t epoch_ = 0;
    LayerSet active_layers_{};
    std::vector<Entry> entries_;
    std::vector<float> additive_;                         // layer_count * hidden_dim
    std::vector<std::uint8_t> has_additive_;              // layer_count
    std::vector<std::vector<ProjectionRef>> projections_; // layer_count
};

// ---------------------------------------------------------------------------
// Requests: what the command line asked for
// ---------------------------------------------------------------------------

struct ControlVectorRequest {
    std::string path;
    float scale = 1.0f;
    int layer_begin = 0;
    int layer_end = -1;  // -1: through the last layer
};

// Split "--cvec" text of the form path[:scale]. The scale is the text after
// the last ':' when all of it parses as a finite number; otherwise the whole
// text is the path, so "C:\vectors\calm.gguf" keeps its drive letter.
[[nodiscard]] bool parse_control_vector_spec(std::string_view spec, ControlVectorRequest& out, std::string* error);

// Split "--router-plugin" text of the form name[:arg] at the first ':'.
[[nodiscard]] bool parse_router_plugin_spec(std::string_view spec, std::string& plugin_name, std::string& arg,
                                            std::string* error);

struct ModuleRequests {
    std::string expert_predictor_path;
    std::vector<ControlVectorRequest> control_vectors;
    DrafterKind drafter = DrafterKind::None;  // already resolved: "auto" became the model's native kind
    std::string drafter_path;                 // external drafter GGUF; empty when the drafter lives in the base model
    std::string router_plugin_spec;           // name[:arg]
    std::string looped_adapter_path;

    [[nodiscard]] bool empty() const noexcept {
        return expert_predictor_path.empty() && control_vectors.empty() && drafter == DrafterKind::None &&
               router_plugin_spec.empty() && looped_adapter_path.empty();
    }
};

// ---------------------------------------------------------------------------
// Registry: who can build a plugin
// ---------------------------------------------------------------------------

struct PluginCreateInfo {
    PluginKind kind = PluginKind::ExpertPredictor;
    std::string_view impl;                      // implementation id, for example "expertnet"
    std::string_view path;                      // module file; empty for plugins without one
    std::string_view arg;                       // free-form argument (--router-plugin name:arg)
    const ModuleManifest* manifest = nullptr;   // inspected header of `path`; null when path is empty
    const ModelGeometry* model = nullptr;
    const ControlBank* control_bank = nullptr;  // ControlVector only; outlives the plugin
    DrafterKind drafter = DrafterKind::None;    // SpecDrafter only
    const int* device_ids = nullptr;
    int device_count = 0;
    void* backend_context = nullptr;            // opaque; whatever the backend and the adapter agreed on
};

// Builds one plugin or returns null with a reason in `error`.
using PluginFactory = std::function<std::unique_ptr<IPlugin>(const PluginCreateInfo& info, std::string& error)>;

// Maps (kind, implementation id) to a factory. Backends register at start-up,
// before the first model loads; registration is not thread safe, lookups of a
// registry that no longer changes are.
class PluginRegistry {
public:
    PluginRegistry() = default;

    // False when the pair is already taken or the factory is empty.
    bool add(PluginKind kind, std::string_view impl, PluginFactory factory, std::string* error = nullptr);
    [[nodiscard]] bool contains(PluginKind kind, std::string_view impl) const noexcept;
    // Implementation ids of one kind, sorted.
    [[nodiscard]] std::vector<std::string> list(PluginKind kind) const;
    [[nodiscard]] std::unique_ptr<IPlugin> create(const PluginCreateInfo& info, std::string* error) const;

    // The process-wide registry that backends register into.
    [[nodiscard]] static PluginRegistry& global();

private:
    struct Entry {
        PluginKind kind;
        std::string impl;
        PluginFactory factory;
    };
    std::vector<Entry> entries_;
};

// The implementation id a module resolves to when the user did not name one:
// the manifest's shuntmod.module_impl when present, otherwise "expertnet",
// "controlbank", the drafter kind name, or "looped".
[[nodiscard]] std::string default_plugin_impl(PluginKind kind, const ModuleManifest* manifest, DrafterKind drafter);

// ---------------------------------------------------------------------------
// PluginHost: from requests to an attached HookChain
// ---------------------------------------------------------------------------

// One module the host decided to load.
struct PlannedModule {
    PluginKind kind = PluginKind::ExpertPredictor;
    std::string flag;          // the command line flag, for messages
    std::string impl;
    std::string path;
    std::string arg;
    bool has_manifest = false;
    ModuleManifest manifest;
};

// Owns the plugins of one model session, their ControlBank and the HookChain
// the runner calls. Two steps keep bad input away from the GPU:
//   plan()        reads headers, checks every module against the model and
//                 resolves its factory. No plugin exists yet, nothing is allocated
//                 on a device.
//   instantiate() builds the plugins and attaches them.
class PluginHost {
public:
    explicit PluginHost(const PluginRegistry& registry = PluginRegistry::global());
    ~PluginHost();
    PluginHost(const PluginHost&) = delete;
    PluginHost& operator=(const PluginHost&) = delete;

    [[nodiscard]] bool plan(const ModuleRequests& requests, const ModelGeometry& model, std::string* error);
    [[nodiscard]] bool instantiate(const int* device_ids, int device_count, void* backend_context,
                                   std::string* error);
    // plan() followed by instantiate().
    [[nodiscard]] bool load(const ModuleRequests& requests, const ModelGeometry& model, const int* device_ids,
                            int device_count, void* backend_context, std::string* error);
    // Detach and destroy every plugin. The chain is empty afterwards.
    void unload() noexcept;

    // Forward a reset to every plugin (new request, KV rewind).
    void reset(std::size_t keep_prefix);

    [[nodiscard]] HookChain& hooks() noexcept { return *hooks_; }
    [[nodiscard]] const HookChain& hooks() const noexcept { return *hooks_; }
    [[nodiscard]] ControlBank& control_bank() noexcept { return control_bank_; }
    [[nodiscard]] const ControlBank& control_bank() const noexcept { return control_bank_; }
    [[nodiscard]] const std::vector<PlannedModule>& planned() const noexcept { return planned_; }
    [[nodiscard]] std::size_t plugin_count() const noexcept { return plugins_.size(); }
    // Remarks of the last plan() that did not stop it: fields that could not
    // be checked, a drafter left to the model adapter. For the start-up log.
    [[nodiscard]] const std::vector<std::string>& notes() const noexcept { return notes_; }

private:
    bool plan_requests(const ModuleRequests& requests, std::string* error);
    bool plan_file(PluginKind kind, const char* flag, const std::string& path, DrafterKind drafter,
                   std::string* error);

    const PluginRegistry* registry_;
    ModelGeometry model_{};
    ControlBank control_bank_{};
    DrafterKind drafter_ = DrafterKind::None;
    std::vector<std::string> notes_;
    std::vector<PlannedModule> planned_;
    std::vector<std::unique_ptr<IPlugin>> plugins_;
    std::unique_ptr<HookChain> hooks_;
};

}  // namespace shuntmod::plugins
