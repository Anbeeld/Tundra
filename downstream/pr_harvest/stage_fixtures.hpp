#pragma once

// same() plus the later stage images, compared stage by stage
bool same_full(const SavedConversation& a, const SavedConversation& b) {
    if (!same(a, b)) return false;
    if (a.stage_images.size() != b.stage_images.size()) return false;
    for (size_t i = 0; i < a.stage_images.size(); ++i)
        if (!same(a.stage_images[i], b.stage_images[i])) return false;
    return true;
}

uint32_t file_version(const std::vector<char>& d) {
    uint32_t v = 0; std::memcpy(&v, d.data() + 8, 4); return v;
}

// a two-stage image: stage 0 is sample() (layers [0,48)), one later stage owns [48,96) with its own checkpoints/K/V
SavedConversation two_stage() {
    SavedConversation s = sample();
    SavedConversation st;
    for (size_t i = 0; i < st.geometry.size(); ++i) st.geometry[i] = int64_t(100 + i);   // same model geometry
    st.layer_lo = 48; st.layer_hi = 96;
    st.cvec = false;
    st.live = checkpoint(20, 7);
    st.checkpoints.push_back(checkpoint(5, 8));
    for (int layer = 0; layer < 2; ++layer) {
        ConversationKv kv;
        kv.format = 2 + layer; kv.cells = 512; kv.heads = 2; kv.head_dim = 256;
        kv.page_size = 64; kv.pooled_rows = 0; kv.idx_dim = 128;
        kv.k = pattern(1024, uint8_t(50 + layer));
        kv.v = pattern(1024 + layer, uint8_t(60 + layer));
        kv.k_scale = pattern(256, uint8_t(70 + layer));
        kv.v_scale = pattern(256, uint8_t(80 + layer));
        kv.pooled = pattern(0, 0);
        st.kv.push_back(std::move(kv));
    }
    s.stage_images.push_back(std::move(st));
    return s;
}
