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
#endif
