// SPDX-License-Identifier: MIT
// Included inside Group. Shared placement, affinity and scheduling live
// in strata::tp. Here the row callbacks consume the model's native planes.
strata::tp::HybridSplit split_plan{};
Inputs<3> recipients{};

struct ColdWindow {
    strata::tp::ColdLane lane;
    const Block* block{};
    alignas(64) uint8_t input[window][cpu::kNativeActBytes];
    alignas(64) uint8_t hidden[window*picks][cpu::kNativeHBytesMax];
    float parts[window*picks*dim];

    explicit ColdWindow(int workers) : lane(workers,experts,picks,window) {
        std::fprintf(stderr,"HY41_TP_CPU tier=%s %s\n",cpu::own_rows::best().name,lane.placement().c_str());
    }

    template<bool Gate>
    static void rows(void* data, const strata::tp::ColdGroup& group, int first, int end) noexcept {
        auto& w = *static_cast<ColdWindow*>(data);
        const auto& l = w.block->layer;
        auto fmt = w.block->fmt;
        fmt.gate_data = l.data[0]+group.expert*l.stride[0];
        fmt.up_data = l.data[1]+group.expert*l.stride[1];
        fmt.down_data = l.data[2]+group.expert*l.stride[2];
        const void* x[window];
        uint8_t* h[window];
        float* out[window];
        for (int i=0; i<group.count; ++i) {
            const int p = group.entries[i];
            x[i] = Gate ? w.input[p/picks] : w.hidden[p];
            if constexpr (Gate) h[i] = w.hidden[p];
            else out[i] = w.parts+p*dim;
        }
        if constexpr (Gate) cpu::native_gu_quant_rows(fmt,fmt.gate_data,x,group.count,h,first,end);
        else cpu::native_down_rows(fmt,fmt.gate_data,x,group.count,out,first,end);
    }
};
std::unique_ptr<ColdWindow> cold_window;

Layer local_layer(const Block& b, int g) const {
    Layer l = b.layer;
    if (b.cache) for (auto& n : l.stride) n = n/dim*split_plan.width(g);
    return l;
}

void plan_partial(Block& b, const Heat& heat) {
    const int hot = split_plan.hot, cold = experts-hot;
    b.cache = std::make_unique<strata::tp::HybridCache>(heat.data(),experts,hot,std::min(live_slots,cold));
    std::copy_n(b.cache->slots().data(),experts,b.plan.slot.data());
    // The default zero owner selects rank zero's mirror for CPU decisions.
    for (int g=0; g<2; ++g) {
        b.plan.resident[g] = hot;
        b.plan.staged[g] = cold;
    }
}

bool run_cold(Block& b, int m) {
    auto& w = *cold_window;
    const int misses = w.lane.route(ids_host,m,b.plan.slot.data(),b.local[0].host);
    stats.cpu_picks += misses;
    stats.gpu_picks += m*picks-misses;
    if (b.local[0].host) {
        for (int i=0; i<m*picks; ++i) {
            const int e = ids_host[i];
            if (b.plan.slot[e]<0 && b.local[0].host[e]>=0) {
                ++live_hits;
                if (e == b.predicted) ++stats.forecast_picks;
            }
        }
    }
    b.predicted = -1;
    if (!misses) return false;
    w.block = &b;
    const auto* masks = w.lane.masks();
    for (int t=0; t<m; ++t) if (masks[t]) {
        for (int i=0; i<dim; ++i)
            if (!std::isfinite(input_host[t*dim+i])) throw std::runtime_error("nonfinite TP input");
        cpu::native_quant_act(b.fmt,input_host+t*dim,w.input[t]);
    }
    w.lane.compute(dim,dim,32,ColdWindow::template rows<true>,ColdWindow::template rows<false>,&w);
    // The input packet is dead after quantization. Its next writer is on
    // the main stream, after the upload and the merge below.
    w.lane.reduce(dim,w.parts,weights_host,input_host);
    for (int i=0; i<m*dim; ++i)
        if (!std::isfinite(input_host[i])) throw std::runtime_error("nonfinite TP cold sum");
    return true;
}

// A single eviction decision controls both shards. The graph reads a
// stable device map. Forecasts publish before the target graph launches,
// demand replacements after it has consumed the old map.
bool promote_pair(Block& b, cudaStream_t main, int prediction = -1) {
    auto pick = b.cache->choose(b.local[0].host,prediction);
    if (pick.expert < 0) return false;
    const int src = -1-b.plan.slot[pick.expert];
    const int hot = split_plan.hot;
    for (int g=0; g<2; ++g) {
        auto& v = b.local[g];
        auto& r = a[g];
        select(g);
        if (prediction < 0) {
            check(cudaEventRecord(r.consumed,g ? r.stream : main),"TP last slot read");
            check(cudaStreamWaitEvent(r.copy,r.consumed,0),"TP slot reuse");
        }
        size_t off = 0;
        const auto shard = local_layer(b,g);
        for (size_t n : shard.stride) {
            auto* dst = v.planes + off*(hot+v.extra) + pick.slot*n;
            const auto* from = v.cold + off*(experts-hot) + src*n;
            check(cudaMemcpyAsync(dst,from,n,cudaMemcpyHostToDevice,r.copy),"TP live shard");
            off += n;
        }
        if (pick.evicted >= 0) v.host[pick.evicted] = -1;
        v.host[pick.expert] = pick.slot;
        // A demand replacement may follow a forecast before DMA completes.
        // Do not mutate a pinned source still owned by the copy stream.
        if (prediction >= 0) std::copy_n(v.host,experts,v.forecast_map);
        check(cudaMemcpyAsync(v.live,prediction >= 0 ? v.forecast_map : v.host,
                              sizeof(Map),cudaMemcpyHostToDevice,r.copy),"TP live map");
        if (prediction >= 0) {
            check(cudaEventRecord(v.published,r.copy),"TP prediction ready");
            stats.forecast_bytes += off;
        } else stats.live_bytes += off;
    }
    select(0);
    if (prediction >= 0) {
        b.predicted = prediction;
        ++stats.forecast_uploads;
    } else ++stats.promotions;
    return true;
}

void predict_pair(int dst, cudaStream_t main) {
    auto it = blocks.find(dst);
    if (it == blocks.end()) return;
    auto& b = it->second;
    if (b.live_pending || b.predicted >= 0) return;
    int count, ids[strata::moe::kExpertNetMaxTopK];
    float prob[strata::moe::kExpertNetMaxTopK];
    uint32_t epoch;
    if (!predictor->poll_prediction(dst,b.forecast.epoch,epoch,count,ids,prob)) return;
    b.forecast.epoch = epoch;
    for (int i=0; i<count; ++i)
        if (unsigned(ids[i]) < experts && prob[i] >= predictor->config().prob_threshold &&
            promote_pair(b,main,ids[i])) break;
}
