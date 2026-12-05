// 8-bit activation tiles: the C=32 kernels hold an activation as one e4m3 code byte per element,
// and these helpers read and write that storage. Include after e4m3_emul.glsl; no binding is
// declared here, the caller declares its own uint8_t array (a uint8_t SSBO needs
// storageBuffer8BitAccess, which this tree already requires of the device).
//
// The layouts are the ones the kernels use for their f16 operands and accumulators, so a tile can
// be switched between the FP16 staging and the code bytes without changing any index:
//   A and B operands  [row][k] and [n][k], 16 codes per lane, contiguous;
//   accumulator       column-major tile, 8 components per lane, addressed off + col*stride + row.
#ifndef NR_ACT8_GLSL
#define NR_ACT8_GLSL
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

// One element of either kind: a code byte in, the f16 with the same value out (and back).
#define NR_A8_GET(arr, i)     nr_e4m3_decode(uint((arr)[(i)]))
#define NR_A8_SET(arr, i, v)  ((arr)[(i)] = uint8_t(nr_e4m3_encode(float16_t(v))))

// A or B operand tile: lane l holds the sixteen contiguous codes of its row starting at
// (off) + (l & 15) * 16 - the same sixteen values the driver gives that lane from the FP16 tile,
// in the same component order (NR_LOAD_A / NR_LOAD_B row-major over 16 elements).
#define NR_A8_LOAD16(frag, arr, off) { \
    const uint nr_a8b = (off) + (gl_SubgroupInvocationID & 15u) * 16u; \
    for (int nr_a8c = 0; nr_a8c < 16; ++nr_a8c) (frag)[nr_a8c] = NR_A8_GET(arr, nr_a8b + uint(nr_a8c)); }

// Accumulator tile, column-major: component c of lane l is the element at row (2c + l/16),
// column (l & 15), stored at (off) + column * (stride) + row.
#define NR_A8_STORE_ACC_COL(frag, arr, off, stride) { \
    const uint nr_a8r = gl_SubgroupInvocationID & 15u; \
    const uint nr_a8h = gl_SubgroupInvocationID >> 4; \
    for (int nr_a8c = 0; nr_a8c < 8; ++nr_a8c) \
        NR_A8_SET(arr, (off) + nr_a8r * uint(stride) + nr_a8h + 2u * uint(nr_a8c), (frag)[nr_a8c]); }

#define NR_A8_LOAD_ACC_COL(frag, arr, off, stride) { \
    const uint nr_a8r = gl_SubgroupInvocationID & 15u; \
    const uint nr_a8h = gl_SubgroupInvocationID >> 4; \
    for (int nr_a8c = 0; nr_a8c < 8; ++nr_a8c) \
        (frag)[nr_a8c] = NR_A8_GET(arr, (off) + nr_a8r * uint(stride) + nr_a8h + 2u * uint(nr_a8c)); }

// The f16 accumulator (NR_FRAG_ACC16) keeps its own pair: its component-to-coordinate map is a
// property of the hardware's fragment layout for that type, and is not assumed to match the f32
// one (act8_tile_test checks both).
#define NR_A8_STORE_ACC16_COL(frag, arr, off, stride) { \
    const uint nr_a8r = gl_SubgroupInvocationID & 15u; \
    const uint nr_a8h = gl_SubgroupInvocationID >> 4; \
    for (int nr_a8c = 0; nr_a8c < 8; ++nr_a8c) \
        NR_A8_SET(arr, (off) + nr_a8r * uint(stride) + nr_a8h + 2u * uint(nr_a8c), (frag)[nr_a8c]); }

#define NR_A8_LOAD_ACC16_COL(frag, arr, off, stride) { \
    const uint nr_a8r = gl_SubgroupInvocationID & 15u; \
    const uint nr_a8h = gl_SubgroupInvocationID >> 4; \
    for (int nr_a8c = 0; nr_a8c < 8; ++nr_a8c) \
        (frag)[nr_a8c] = NR_A8_GET(arr, (off) + nr_a8r * uint(stride) + nr_a8h + 2u * uint(nr_a8c)); }

// Four consecutive code bytes as the f16vec4 the fe4m3vec4 views carry (the byte form of
// `blend_e4m3x4[i]`).
#define NR_A8_GET4(arr, off) f16vec4(NR_A8_GET(arr, (off)), NR_A8_GET(arr, (off) + 1u), \
                                     NR_A8_GET(arr, (off) + 2u), NR_A8_GET(arr, (off) + 3u))

// Vectorized uint32-backed helpers (every C=32 tile offset is 256-byte aligned and every row/quad
// is 4-byte aligned, so uint[] turns 16 byte loads into 1x b128 and 8 byte stores into 1x b64).
f16vec4 nr_e4m3_decode4_u32(uint w) {
    return f16vec4(nr_e4m3_decode2_fast(w), nr_e4m3_decode2_fast(w >> 16u));
}
#define NR_A8_GET4_U32(arr, off) nr_e4m3_decode4_u32((arr)[(off) >> 2u])

#define NR_A8_LOAD16_U32(frag, arr, off) { \
    const uint nr_a8w = ((off) + (gl_SubgroupInvocationID & 15u) * 16u) >> 2u; \
    const uvec4 nr_a8v = uvec4((arr)[nr_a8w], (arr)[nr_a8w + 1u], (arr)[nr_a8w + 2u], (arr)[nr_a8w + 3u]); \
    f16vec2 nr_a8p; \
    nr_a8p = nr_e4m3_decode2_fast(nr_a8v.x);        (frag)[0]  = nr_a8p.x; (frag)[1]  = nr_a8p.y; \
    nr_a8p = nr_e4m3_decode2_fast(nr_a8v.x >> 16u); (frag)[2]  = nr_a8p.x; (frag)[3]  = nr_a8p.y; \
    nr_a8p = nr_e4m3_decode2_fast(nr_a8v.y);        (frag)[4]  = nr_a8p.x; (frag)[5]  = nr_a8p.y; \
    nr_a8p = nr_e4m3_decode2_fast(nr_a8v.y >> 16u); (frag)[6]  = nr_a8p.x; (frag)[7]  = nr_a8p.y; \
    nr_a8p = nr_e4m3_decode2_fast(nr_a8v.z);        (frag)[8]  = nr_a8p.x; (frag)[9]  = nr_a8p.y; \
    nr_a8p = nr_e4m3_decode2_fast(nr_a8v.z >> 16u); (frag)[10] = nr_a8p.x; (frag)[11] = nr_a8p.y; \
    nr_a8p = nr_e4m3_decode2_fast(nr_a8v.w);        (frag)[12] = nr_a8p.x; (frag)[13] = nr_a8p.y; \
    nr_a8p = nr_e4m3_decode2_fast(nr_a8v.w >> 16u); (frag)[14] = nr_a8p.x; (frag)[15] = nr_a8p.y; }

// Column-major 16x16 accumulator store (stride=16): lane l has r=l&15, h=l>>4, holding 8 values
// at rows 2*c + h. Exchange with lane^16 so h=0 writes bytes 0..7 and h=1 writes bytes 8..15
// as two contiguous uints (one buffer_store_b64 per lane).
#define NR_A8_STORE_ACC16_COL_U32(frag, arr, off, stride) { \
    const uint nr_a8r = gl_SubgroupInvocationID & 15u; \
    const uint nr_a8h = gl_SubgroupInvocationID >> 4; \
    const uint nr_a8e0 = nr_e4m3_encode2_fast(f16vec2((frag)[0], (frag)[1])) | \
                        (nr_e4m3_encode2_fast(f16vec2((frag)[2], (frag)[3])) << 16u); \
    const uint nr_a8e1 = nr_e4m3_encode2_fast(f16vec2((frag)[4], (frag)[5])) | \
                        (nr_e4m3_encode2_fast(f16vec2((frag)[6], (frag)[7])) << 16u); \
    const uint nr_a8p0 = subgroupShuffleXor(nr_a8e0, 16u); \
    const uint nr_a8p1 = subgroupShuffleXor(nr_a8e1, 16u); \
    const uint nr_a8a  = (nr_a8h == 0u) ? nr_a8e0 : nr_a8p1; \
    const uint nr_a8b  = (nr_a8h == 0u) ? nr_a8p0 : nr_a8e1; \
    const uint nr_a8w0 = (nr_a8a & 0xFFu) | ((nr_a8b & 0xFFu) << 8u) | \
                        ((nr_a8a & 0xFF00u) << 8u) | ((nr_a8b & 0xFF00u) << 16u); \
    const uint nr_a8w1 = ((nr_a8a >> 16u) & 0xFFu) | (((nr_a8b >> 16u) & 0xFFu) << 8u) | \
                        ((nr_a8a >> 8u) & 0xFF0000u) | (nr_a8b & 0xFF000000u); \
    const uint nr_a8dst = ((off) + nr_a8r * uint(stride) + nr_a8h * 8u) >> 2u; \
    (arr)[nr_a8dst]      = nr_a8w0; \
    (arr)[nr_a8dst + 1u] = nr_a8w1; }
#endif
