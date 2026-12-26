// SPDX-License-Identifier: MIT
// Member functions of Group<R>. The six 256-element superblocks do not
// divide evenly over four ranks. Dither the cuts across expert IDs, so the
// rank totals are exact even for asymmetric dense/attention reservations.
void init_tensor(const std::vector<Layer>& layers, const std::array<int,4>& caps,
                 const std::array<size_t,4>& dense, size_t budget, size_t stride) {
    using namespace strata::tp;
    if (std::accumulate(caps.begin(),caps.end(),0LL)!=experts ||
        *std::min_element(caps.begin(),caps.begin()+R)<=0)
        throw std::invalid_argument("resident TP needs 512 total expert equivalents");
    if (budget && caps[0]*stride>budget)
        throw std::invalid_argument("TP primary shard exceeds --expert-vram");
    // Whole experts are an alternative ownership map for the same TP
    // operator. Keep the column/row cuts as the normal resident layout.
    const bool whole=(attention_mode() & 8192)!=0;
    tensor = root = graph_return = true;
    ordered_window = compact_fold = false;
    live_slots = 0;
    const auto* tc = std::getenv("STRATA_HY41_MOE_TC");
    tp_packed = tc && std::strcmp(tc,"int8")==0;
    if (tp_packed) std::fprintf(stderr,"HY41_TP packed_row_bytes=%d\n",sm86::tp_input_bytes);
    for (const auto& l : layers) {
        for (int i=0;i<3;++i) {
            if ((l.type[i]!=8 && !sm86::bytes(l.type[i])) ||
                row_bytes(l.type[i],dim)*dim!=l.stride[i])
                throw std::invalid_argument("unsupported or malformed TP expert plane");
        }
        blocks[l.block].layer=l;
    }
    std::future<void> uploads[R];
    for (int g=0;g<R;++g) {
        init_rank(g,0,false);
        sequence_reserve[g]=(size_t(384)<<20)+dense[g];
        uploads[g]=std::async(std::launch::async,[&,g] {
            select(g);
            constexpr int units=dim/256;
            const int prefix=std::accumulate(caps.begin(),caps.begin()+g,0);
            std::array<Slice,experts> range{};
            Map slots{};
            int offset=0;
            for (int e=0;e<experts;++e) {
                const Slice weight{size_t(prefix),size_t(caps[g])};
                if (whole) {
                    const bool mine=e>=prefix && e<prefix+caps[g];
                    range[e]={0,mine ? size_t(dim) : size_t(0)};
                } else range[e]=weighted_split(dim,256,weight,experts,(e*173)%experts);
                const int n=int(range[e].count/256);
                slots[e]=n ? (offset<<3)|n : -1;
                offset+=n;
                shard_width[g]=std::max(shard_width[g],n*256);
                tp_holes[g]|=!n;
            }
            if (offset!=units*caps[g]) throw std::logic_error("TP block accounting");
            auto& rank=a[g];
            auto* map=rank.template alloc<int>(experts);
            check(cudaMemcpy(map,slots.data(),sizeof(slots),cudaMemcpyHostToDevice),"TP map");
            // Reuse one host plane per worker. A full model is never duplicated
            // on the host or loaded onto one device before redistribution.
            std::vector<uint8_t> staging;
            for (auto& entry : blocks) {
                auto& b=entry.second;
                const Layer& l=b.layer;
                Local& v=b.local[g];
                v.slots=map;
                Layer part=l;
                for (auto& bytes : part.stride) bytes/=units;
                const auto bytes=caps[g]*(l.stride[0]+l.stride[1]+l.stride[2]);
                uint8_t* dst=v.planes=rank.template alloc<uint8_t>(bytes);
                v.hot=group(part,dst,offset);
                for (int i=0;i<3;++i) {
                    size_t size=caps[g]*l.stride[i], at=0;
                    staging.resize(size);
                    for (int e=0;e<experts;++e) if (range[e].count)
                        at+=copy_shard(staging.data()+at,size-at,l.data[i]+e*l.stride[i],l.type[i],
                                       dim,dim,i==2?Axis::RowParallel:Axis::ColumnParallel,range[e]);
                    if (at!=size) throw std::logic_error("TP plane accounting");
                    check(cudaMemcpy(dst,staging.data(),size,cudaMemcpyHostToDevice),"TP shard upload");
                    dst+=size;
                }
            }
            check(cudaDeviceSynchronize(),"TP rank ready");
        });
    }
    for (auto& upload:uploads) upload.get();
    select(0);
    status_host=a[0].template alloc<unsigned>(R,true,true);
    check(cudaHostGetDevicePointer(&status_dev,status_host,0),"TP replay status");
    stats.slots=layers.size()*experts;
    stats.bytes=experts*stride;
    for (int g=0; g<R; ++g)
        std::fprintf(stderr,"HY41_TP rank=%d/%d blocks=%zu bytes=%zu max_width=%d tile=%d compact=%d whole=%d\n",
                     g,R,layers.size(),caps[g]*stride,shard_width[g],tile,int(compact_tp),int(whole));
}
