// MIT License, Copyright (c) 2026 alesha-pro
// E4M3 and half differ by eight bias bits. Shift the magnitudes into
// half's exponent and mantissa fields, including subnormals, then undo
// the bias in half2. Map the two reserved NaNs to zero as in e4m3_to_f32.
const uint32_t pair = __byte_perm(raw2, 0u, 0x4140);
const uint32_t mag = (pair & 0x007f007fu) << 7;
const uint32_t bits = mag | ((pair & 0x00800080u) << 8);
const uint32_t mask = ((mag & 0xffff) == 0x3f80 ? 0u : 0xffffu) |
                      ((mag >> 16) == 0x3f80 ? 0u : 0xffff0000u);
const uint32_t finite = bits & mask;
const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&finite), __float2half2_rn(256.f));
return __hmul2(v, sc2);
