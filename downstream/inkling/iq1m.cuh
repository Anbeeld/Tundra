// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
// Accumulate one 8-element stripe per lane, as for IQ1_S, but extract
// the FP16 scale from the high nibbles of four little-endian words.
template<int MAX_M>
__device__ __forceinline__ void ink_iq1m_dot(
    const uint8_t* row, const InkQ8_1_G32* const (&xq_ptrs)[MAX_M],
    int n_e, int K, int lane, float (&acc)[MAX_M]) {
    const int sub = lane >> 2, l4 = lane & 3, in32 = l4 * 8;
    for (int b = 0; b < (K >> 8); ++b) {
        const uint8_t* blk = row + (size_t)b * 56u;
        uint16_t bits = 0;
#pragma unroll
        for (int i=0; i<4; ++i) bits |= (ld16_u(blk+48+2*i)>>12) << (4*i);
        const unsigned qh = blk[32+sub*2+l4/2] >> (4*(l4&1));
        const unsigned sc = ld16_u(blk+48+2*(sub/2)) >> (6*(sub&1)+3*(l4/2));
        const float dl = f16_to_f32(bits) * (float)(2*(sc&7u)+1);
        const float delta = (qh & 8) ? -0.125f : 0.125f;
        const uint64_t g = kInkIq1SGrid[blk[sub*4+l4] | ((qh&7u)<<8)];
        const uint32_t w0 = (uint32_t)g, w1 = (uint32_t)(g >> 32);   // one signed byte per value, -1 / 0 / +1
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                const int32_t xsum = dp4a_i8(0x01010101u, x2.y, dp4a_i8(0x01010101u, x2.x, 0));   // sum of this lane's 8 activation codes
                acc[m] = fmaf(dl * xb.d, fmaf(delta, (float)xsum, (float)isum), acc[m]);
            }
        }
    }
}
