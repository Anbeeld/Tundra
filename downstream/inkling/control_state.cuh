// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
// Per-runner ControlBank state. The runner still owns allocation lifetime
// and supplies the stream used by slot updates.
struct InkControlState {
    strata::kernels::ControlBank control;
    float* bank_dirs=nullptr;
    int* bank_on=nullptr;
    // Single-slot launches must retain the original fused residual arithmetic
    // when disabled. Mixed batches always consult the stream-ordered device mask.
    std::vector<int> bank_enabled;
    uint64_t slot_bank_key(int slot) const {
        return control.key(bank_dirs && bank_enabled.at(slot));
    }
    void set_bank_slot(int slot, bool enabled, cudaStream_t st) {
        if (!bank_dirs || bank_enabled.at(slot)==enabled) return;
        static constexpr int flags[] = {0, 1};
        INK_CK(cudaMemcpyAsync(bank_on+slot, flags+int(enabled), sizeof(int), cudaMemcpyHostToDevice, st));
        bank_enabled[slot]=enabled;
    }
    template<class Model>
    bool load_resident_bank(const std::string& path, const Model& model, int slots, std::string& err) {
        if (path.empty()) return true;
        if (model.ls_active || model.ep2_active || model.n_host_experts) {
            err="control bank requires one GPU and resident experts";
            return false;
        }
        try { load_bank(path, slots); }
        catch(const std::exception& e) { err=e.what(); return false; }
        return true;
    }
    void load_bank(const std::string& path, int max_slots) {
        bank_enabled.assign(max_slots,1);
        control=strata::kernels::ControlBank::load(path,kInkHidden,kInkPhysLayers,kInkVisits);
        size_t bytes=control.directions.size()*sizeof(float);
        INK_CK(cudaMalloc(&bank_dirs,bytes));
        INK_CK(cudaMalloc(&bank_on,max_slots*sizeof(int)));
        INK_CK(cudaMemcpy(bank_dirs,control.directions.data(),bytes,cudaMemcpyHostToDevice));
        INK_CK(cudaMemcpy(bank_on,bank_enabled.data(),max_slots*sizeof(int),cudaMemcpyHostToDevice));
    }
};
