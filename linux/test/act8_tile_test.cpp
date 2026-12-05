// act8_tile_test <act8_tile_test.spv>
// The 8-bit tile helpers (linux/shaders/rdna3/include/act8.glsl) against the FP16 staging they
// replace: one 16x16 tile of e4m3 codes, the same values as f16 (and as f32 for the accumulator),
// and four comparisons that must all be exact - A and B operands read per lane, the accumulator
// written as bytes, and the accumulator read back from those bytes.
#include "vkrun.hpp"
#include <cmath>
#include <cstdint>

// The value of an e4m3 code (every one is a normal f16: 2^-9 is the smallest).
static double e4m3_to_d(uint32_t code) {
    const uint32_t e = (code >> 3) & 0xFu, m = code & 0x7u;
    const double v = e ? std::ldexp(1.0 + m / 8.0, int(e) - 7) : std::ldexp(double(m), -9);
    return (code & 0x80u) ? -v : v;
}

// The f16 bits of that value; the exponent rebias of nr_e4m3_decode, done once on the host.
static uint16_t e4m3_to_f16(uint32_t code) {
    const double value = std::fabs(e4m3_to_d(code));
    const uint16_t sign = uint16_t((code & 0x80u) << 8);
    if (value == 0.0) return sign;
    int ex; const double frac = std::frexp(value, &ex);   // value = frac * 2^ex, 0.5 <= frac < 1
    const uint16_t exponent = uint16_t(ex - 1 + 15);
    const uint16_t mantissa = uint16_t(std::lround((frac * 2.0 - 1.0) * 1024.0));
    return uint16_t(sign | (exponent << 10) | mantissa);
}

static double f16_to_d(uint16_t h) {
    const int e = (h >> 10) & 0x1F, m = h & 0x3FF;
    const double v = e == 0 ? std::ldexp(double(m), -24) : std::ldexp(1.0 + m / 1024.0, e - 15);
    return (h & 0x8000u) ? -v : v;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    Ctx ctx = mk();
    std::vector<Buf> buffers = {mkbuf(ctx, 256),      // 0 codes
                                mkbuf(ctx, 256 * 2),  // 1 vals
                                mkbuf(ctx, 256 * 4),  // 2 acc_ref
                                mkbuf(ctx, 256),      // 3 acc_u8
                                mkbuf(ctx, 32 * 16 * 2), mkbuf(ctx, 32 * 16 * 2),  // 4,5 A
                                mkbuf(ctx, 32 * 16 * 2), mkbuf(ctx, 32 * 16 * 2),  // 6,7 B
                                mkbuf(ctx, 256 * 4),  // 8 acc_rt
                                mkbuf(ctx, 256 * 4),  // 9 vals32
                                mkbuf(ctx, 256 * 2),  // 10 acc16_ref
                                mkbuf(ctx, 256),      // 11 acc16_u8
                                mkbuf(ctx, 256 * 2)};  // 12 acc16_rt
    uint8_t* codes = static_cast<uint8_t*>(buffers[0].p);
    uint16_t* vals = static_cast<uint16_t*>(buffers[1].p);
    for (int i = 0; i < 256; ++i) {
        const uint32_t code = uint32_t(i % 127) | (i >= 127 ? 0x80u : 0u);  // every finite magnitude
        codes[i] = uint8_t(code);
        vals[i] = e4m3_to_f16(code);
        reinterpret_cast<float*>(buffers[9].p)[i] = float(e4m3_to_d(code));
    }
    std::memset(buffers[2].p, 0, buffers[2].n);
    std::memset(buffers[3].p, 0, buffers[3].n);
    std::memset(buffers[8].p, 0, buffers[8].n);
    std::memset(buffers[10].p, 0, buffers[10].n);
    std::memset(buffers[11].p, 0, buffers[11].n);
    std::memset(buffers[12].p, 0, buffers[12].n);
    run(ctx, argv[1], buffers, 1);

    const uint16_t* a_ref = static_cast<const uint16_t*>(buffers[4].p);
    const uint16_t* a_cand = static_cast<const uint16_t*>(buffers[5].p);
    const uint16_t* b_ref = static_cast<const uint16_t*>(buffers[6].p);
    const uint16_t* b_cand = static_cast<const uint16_t*>(buffers[7].p);
    const float* acc_ref = static_cast<const float*>(buffers[2].p);
    const uint8_t* acc_u8 = static_cast<const uint8_t*>(buffers[3].p);
    const float* acc_rt = static_cast<const float*>(buffers[8].p);

    const uint16_t* a16_ref = static_cast<const uint16_t*>(buffers[10].p);
    const uint8_t* a16_u8 = static_cast<const uint8_t*>(buffers[11].p);
    const uint16_t* a16_rt = static_cast<const uint16_t*>(buffers[12].p);

    long a_diff = 0, b_diff = 0, store_diff = 0, rt_diff = 0, s16_diff = 0, r16_diff = 0;
    for (int i = 0; i < 32 * 16; ++i) {
        a_diff += a_ref[i] != a_cand[i];
        b_diff += b_ref[i] != b_cand[i];
    }
    for (int i = 0; i < 256; ++i) {
        store_diff += acc_ref[i] != e4m3_to_d(acc_u8[i]);
        rt_diff += acc_ref[i] != acc_rt[i];
    }
    long nonzero = 0;
    for (int i = 0; i < 256; ++i) nonzero += acc_ref[i] != 0.0f;
    for (int i = 0; i < 256; ++i) {
        s16_diff += a16_ref[i] != e4m3_to_f16(a16_u8[i]);
        r16_diff += a16_ref[i] != a16_rt[i];
    }
    std::printf("act8 tile f16 acc: stored %ld of 256 differ; round trip %ld of 256 differ\n",
                s16_diff, r16_diff);
    std::printf("act8 tile: A %ld of 512 differ; B %ld of 512 differ; "
                "acc stored %ld of 256 differ; acc round trip %ld of 256 differ\n",
                a_diff, b_diff, store_diff, rt_diff);
    std::printf("act8 tile: %ld of 256 accumulator values nonzero (a run on an empty tile would "
                "compare zeros to zeros)\n", nonzero);
    return (a_diff || b_diff || store_diff || rt_diff || s16_diff || r16_diff || nonzero < 128) != 0;
}
