// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
// Each query sees the same logical row of keys as in a one-token step.
// A node from the current tree is addressed by ancestry, not by slot or depth.
struct TreeCells {
    const InkKvVisitDesc& prefix;
    const float *k, *v;
    const uint8_t* path;
    int root, count, cap_pos;
};

__device__ __forceinline__ CellPtr cell_of(const TreeCells& tree, int sl, int key, int kh) {
    if (key < tree.root) return cell_of(tree.prefix, sl, key, kh);
    const int node = tree.path[key - tree.root];
    const int head = node * kInkKVHeads + kh;
    const int scale = tree.count * (kInkKVDim / 4) + head;
    return {reinterpret_cast<const uint8_t*>(tree.k) + head * kInkHeadDim,
            reinterpret_cast<const uint8_t*>(tree.v) + head * kInkHeadDim,
            tree.k + scale, tree.v + scale};
}

template<bool Exact>
__device__ __forceinline__ decltype(auto) tc_cells(
        const InkKvVisitDesc& desc, const float* k, const float* v, const uint8_t* anc,
        int stride, const int32_t* pos, int row, int count) {
    if constexpr (Exact) return TreeCells{desc,k,v,anc+row*stride,pos[0],count,desc.cap_pos};
    else return (desc);
}
