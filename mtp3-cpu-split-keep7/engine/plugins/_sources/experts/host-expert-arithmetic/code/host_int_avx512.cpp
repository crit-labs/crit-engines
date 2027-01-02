// Integer block rows on AVX-512 with VNNI (vpdpbusd): compiled with -mavx512f -mavx512bw -mavx512vnni and chosen at
// run time (host_int::int_supported). Weight codes decode to unsigned bytes (value + bias) by a byte shuffle, so a token's
// activations multiply as they are and the bias comes off each block's sum once; the exact sums of 16 blocks at a time go
// through the declared FP32 step: lane b % 16 = fma(sum, wscale * ascale, lane). Integer sums are exact in any order, and
// the FP32 operations are the oracle's, so the bits are the oracle's. E4M3 weight scales are moved into place as FP32 bits
// (a gather of 16 took most of a row's time), and a row's lanes reduce by the halving tree in registers: the same pairs
// added in the same order as the oracle's loop.
//
// The declared quantizer and the SwiGLU run here too, 16 values at a time: every FP32 operation is the scalar
// function's (IEEE multiply, divide, add, FMA, round to nearest even), so each lane holds the scalar result.
#include "host_int.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>
#include <vector>

namespace crit::techniques::host_int::detail {
namespace {

constexpr int kGroup = 16;           // blocks per FP32 step: one lane each

// A byte table read without a gather. Where the table is E4M3's (every NVFP4 checkpoint's), a byte b < 127 moved to an
// FP32's exponent and top mantissa bits is its value x 2^-120, zero and subnormals included: times 2^120, or in a product
// with a scale x 2^120, it is the declared value, rounded as declared. Any other table or byte is looked up.
struct ScaleTable {
    const float* table;
    bool e4m3;
    explicit ScaleTable(const float* t) : table(t), e4m3(t != nullptr) {
        for(std::uint32_t b = 0; e4m3 && b < 127; ++b) {
            const std::uint32_t bits = b << 20;
            float value;
            std::memcpy(&value, &bits, 4);
            e4m3 = value * 0x1p120f == t[b];
        }
    }
    bool moved(__m512i bytes) const { return e4m3 && !_mm512_cmpge_epu8_mask(bytes, _mm512_set1_epi8(127)); }
    // Byte 4i + k of 64, for lane i.
    template <int k> static __m512 value(__m512i bytes) {
        constexpr int up = 20 - 8 * k;
        const __m512i at = up > 0 ? _mm512_slli_epi32(bytes, unsigned(up > 0 ? up : 0)) : _mm512_srli_epi32(bytes, unsigned(up < 0 ? -up : 0));
        return _mm512_castsi512_ps(_mm512_and_si512(at, _mm512_set1_epi32(0x07f00000)));
    }
    __m512 look(__m512i bytes, int k) const {
        const __m512i index = _mm512_and_si512(_mm512_srl_epi32(bytes, _mm_cvtsi32_si128(8 * k)), _mm512_set1_epi32(255));
        return _mm512_i32gather_ps(index, table, 4);
    }
};

// The weight scales of the `live` blocks of a group: the byte table's values of the group's scale bytes (a masked
// load: nothing past the row's bytes is read) or the decoded scales themselves; the other lanes are zero or unused.
inline __m512 block_scales(const ScaleTable& table, const std::uint8_t* bytes, const float* decoded, __mmask16 live) {
    if(!table.table) return _mm512_maskz_loadu_ps(live, decoded);
    const __m512i index = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(_mm512_maskz_loadu_epi8(__mmask64(live), bytes)));
    if(table.moved(index)) [[likely]] return _mm512_mul_ps(ScaleTable::value<0>(index), _mm512_set1_ps(0x1p120f));
    return _mm512_mask_i32gather_ps(_mm512_setzero_ps(), live, index, table.table, 4);
}

// A row's lanes to its value: host_nvfp4's halving tree (lanes[i] + lanes[i + w] for w = L/2 .. 1, the same pairs in
// the same order in registers) or the sequential sum.
inline float reduce_lanes(__m512 a0, __m512 a1, const IntOrder& order) {
    const int L = order.lanes;
    if(order.reduce == host_nvfp4::Reduce::halving) {
        const __m512 v = L == 32 ? _mm512_add_ps(a0, a1) : a0;
        const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(v),
                                       _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1)));
        __m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        q = _mm_add_ps(q, _mm_movehl_ps(q, q));
        return _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1)));
    }
    alignas(64) float lanes[32];
    _mm512_store_ps(lanes, a0);
    _mm512_store_ps(lanes + 16, a1);
    float sum = lanes[0];
    for(int i = 1; i < L; ++i) sum = sum + lanes[i];
    return sum;
}

// exp_declared on 16 values: the scalar function's operations in its order.
inline __m512 exp_declared_16(__m512 x) {
    x = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, _mm512_set1_ps(88.0f), _CMP_GT_OQ), x, _mm512_set1_ps(88.0f));
    x = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.0f), _CMP_LT_OQ), x, _mm512_set1_ps(-87.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fmadd_ps(n, _mm512_set1_ps(-0.693145752f), x);
    r = _mm512_fmadd_ps(n, _mm512_set1_ps(-1.42860677e-06f), r);
    __m512 p = _mm512_set1_ps(1.98412698e-04f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.38888889e-03f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.33333333e-03f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.16666667e-02f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.66666667e-01f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512i bits = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(bits));
}

// The activations of `tokens` tokens in the interleaved layout, offset by 128 to unsigned bytes for vpdpbusd: per group
// of 16 blocks, chunk c's lane i holds elements 4c..4c+3 of block i.
const std::uint8_t* offset_activations(const IntActs& a, std::size_t cols, int tokens, std::uint32_t mask) {
    thread_local std::vector<std::uint8_t> buffer;
    const std::size_t padded = (cols + 255) / 256 * 256;
    buffer.assign(std::size_t(tokens) * padded, 128u);
    for(int t = 0; t < tokens; ++t) {
        if(!(mask & (1u << t))) continue;
        const std::int8_t* x = a.values + std::size_t(t) * a.ld;
        std::uint8_t* o = buffer.data() + std::size_t(t) * padded;
        // Four bytes at a time: block i's elements 4c..4c+3 to chunk c's lane i; x + 128 is x ^ 0x80 in two's complement.
        for(std::size_t k = 0; k < cols; k += 4) {
            const std::size_t group = k / 256, block = (k % 256) / 16, chunk = (k % 16) / 4;
            std::uint32_t word;
            std::memcpy(&word, x + k, 4);
            word ^= 0x80808080u;
            std::memcpy(o + group * 256 + chunk * 64 + 4 * block, &word, 4);
        }
    }
    return buffer.data();
}

// Interleaved weights (host_int.h Layout::interleaved): one vector lane per block, so four vpdpbusd per token give the
// group's 16 exact block sums (offset activations, minus 128 x the block's weight sum computed once per row).
void interleaved_avx512(const IntOrder& order, const IntMatrix& m, const float* scales, const float* table,
                        const IntActs& a, int tokens, std::uint32_t mask, std::size_t row0, std::size_t row1, float post,
                        float* out, std::size_t ldo) {
    const std::int8_t* values = weight_values(m.weights);
    alignas(16) std::int8_t lut16[16];
    std::memcpy(lut16, values, 16);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(lut16)));
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i pairs = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const std::size_t blocks = m.cols / kWeightBlock, ratio = std::size_t(a.block) / kWeightBlock;
    const std::size_t cstride = m.code_stride ? m.code_stride : row_bytes(Layout::interleaved, m.cols);
    const std::size_t sstride = m.scale_stride ? m.scale_stride : blocks;
    const std::size_t padded = (m.cols + 255) / 256 * 256;
    const std::uint8_t* acts = offset_activations(a, m.cols, tokens, mask);
    const int L = order.lanes;
    const ScaleTable scale_of(table);
    for(std::size_t r = row0; r < row1; ++r) {
        const std::uint8_t* codes = m.codes + r * cstride;
        const std::uint8_t* sb = m.scales ? m.scales + r * sstride : nullptr;
        const float* ws = table ? nullptr : scales + (r - row0) * blocks;
        __m512 acc[kMaxTokens][2];
        for(int t = 0; t < tokens; ++t) acc[t][0] = acc[t][1] = _mm512_setzero_ps();
        for(std::size_t b0 = 0, g = 0; b0 < blocks; b0 += kGroup, ++g) {
            const int count = int(blocks - b0 < kGroup ? blocks - b0 : kGroup);
            __m512i w[4];
            __m512i weight_sum = _mm512_setzero_si512();
            for(int c = 0; c < 4; ++c) {
                const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + g * 128 + std::size_t(c) * 32));
                const __m256i lo = _mm256_and_si256(q, _mm256_set1_epi8(15));
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), _mm256_set1_epi8(15));
                w[c] = _mm512_shuffle_epi8(lut, _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1));
                weight_sum = _mm512_dpbusd_epi32(weight_sum, ones, w[c]);
            }
            const __m512i correction = _mm512_slli_epi32(weight_sum, 7);
            const __mmask16 live = count == kGroup ? __mmask16(0xffff) : __mmask16((1u << count) - 1u);
            const __m512 wv = block_scales(scale_of, sb ? sb + b0 : nullptr, ws ? ws + b0 : nullptr, live);
            for(int t = 0; t < tokens; ++t) {
                if(!(mask & (1u << t))) continue;
                const std::uint8_t* x = acts + std::size_t(t) * padded + g * 256;
                // Four independent vpdpbusd (no chain through the accumulator), then integer adds: exact in any order.
                const __m512i zero = _mm512_setzero_si512();
                const __m512i s0 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(x), w[0]);
                const __m512i s1 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(x + 64), w[1]);
                const __m512i s2 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(x + 128), w[2]);
                const __m512i s3 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(x + 192), w[3]);
                const __m512i sum = _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3));
                const __m512 s = _mm512_cvtepi32_ps(_mm512_sub_epi32(sum, correction));
                const float* xs = a.scales + std::size_t(t) * a.lds;
                const __m512 as = ratio == 1 ? _mm512_maskz_loadu_ps(live, xs + b0)
                                             : _mm512_permutexvar_ps(pairs, _mm512_maskz_loadu_ps(
                                                   __mmask16((1u << (count / 2)) - 1u), xs + b0 / 2));
                __m512& lane = acc[t][L == 32 ? g % 2 : 0];
                // A full group stores the whole vector: a masked store would not forward to the next group's load.
                lane = count == kGroup ? _mm512_fmadd_ps(s, _mm512_mul_ps(wv, as), lane)
                                       : _mm512_mask3_fmadd_ps(s, _mm512_mul_ps(wv, as), lane, live);
            }
        }
        for(int t = 0; t < tokens; ++t)
            if(mask & (1u << t)) out[std::size_t(t) * ldo + r] = reduce_lanes(acc[t][0], acc[t][1], order) * post;
    }
}

// The columns layout (host_int.h), 128 rows at a time: one cache line a column. Two live columns of a block at a time,
// their codes of row 4m + k side by side in the bytes of word m of vector k, decoded to unsigned bytes (value + bias) and
// multiplied by the two activations (vpmaddubsw); a block's sum fits 16 bits (16 x 12 x 127), so the sums wrap through
// the bias and come out exact. Then a block's 128 sums go through the declared step beside each other, a vector a lane.
constexpr std::size_t kVectors = kColumnRows / 16;   // FP32 vectors of a piece of 128 rows

// What a block's pieces share: its live columns' first bytes, the pairs of activations and the bias's part of the sums.
struct BlockColumns {
    const std::uint8_t* codes[kWeightBlock + 1];   // one more: an odd column's partner
    int pairs;
    __m512i pair[kMaxTokens][8], start[kMaxTokens];
};

// One piece (128 rows) of one block for N tokens: lanes[t] are the token's eight vectors of the block's lane. ws and as
// make the scale product; `moved` scales are E4M3 bytes moved into place (ScaleTable).
template <int N>
inline void column_piece(const BlockColumns& c, std::size_t at, __m512i lut, const ScaleTable& scale_of,
                         const std::uint8_t* bytes_at, const float* as, bool small, __m512* const* lanes) {
    const __m512i low = _mm512_set1_epi16(0x00ff), nib = _mm512_set1_epi8(15);
    __m512i s0[N], s1[N], s2[N], s3[N];
#pragma GCC unroll 8
    for(int u = 0; u < N; ++u) s0[u] = s1[u] = s2[u] = s3[u] = c.start[u];
    for(int q = 0; q < c.pairs; ++q) {
        const __m512i f = _mm512_loadu_si512(c.codes[2 * q] + at), g = _mm512_loadu_si512(c.codes[2 * q + 1] + at);
        // low ? the first column's nibble : the second's, for rows 4m, 4m + 1, 4m + 2, 4m + 3 of word m
        const auto both = [&](__m512i x, __m512i y) {
            return _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_ternarylogic_epi64(low, x, y, 0xca), nib));
        };
        const __m512i w0 = both(f, _mm512_slli_epi16(g, 8)), w1 = both(_mm512_srli_epi16(f, 4), _mm512_slli_epi16(g, 4));
        const __m512i w2 = both(_mm512_srli_epi16(f, 8), g), w3 = both(_mm512_srli_epi16(f, 12), _mm512_srli_epi16(g, 4));
#pragma GCC unroll 8
        for(int u = 0; u < N; ++u) {
            const __m512i x = c.pair[u][q];
            s0[u] = _mm512_add_epi16(s0[u], _mm512_maddubs_epi16(w0, x));
            s1[u] = _mm512_add_epi16(s1[u], _mm512_maddubs_epi16(w1, x));
            s2[u] = _mm512_add_epi16(s2[u], _mm512_maddubs_epi16(w2, x));
            s3[u] = _mm512_add_epi16(s3[u], _mm512_maddubs_epi16(w3, x));
        }
    }
    const auto add = [](__m512& lane, __m256i sums, __m512 ws, __m512 scale) {
        lane = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(sums)), _mm512_mul_ps(ws, scale), lane);
    };
    const auto half = [&]<int h>() {
        const __m512i bytes = _mm512_loadu_si512(bytes_at + 64 * h);
        const bool moved = small && scale_of.moved(bytes);
        __m512 w0, w1, w2, w3;
        if(moved) [[likely]] {
            w0 = ScaleTable::value<0>(bytes), w1 = ScaleTable::value<1>(bytes);
            w2 = ScaleTable::value<2>(bytes), w3 = ScaleTable::value<3>(bytes);
        } else {
            w0 = scale_of.look(bytes, 0), w1 = scale_of.look(bytes, 1), w2 = scale_of.look(bytes, 2), w3 = scale_of.look(bytes, 3);
        }
#pragma GCC unroll 8
        for(int u = 0; u < N; ++u) {
            const __m512 scale = _mm512_set1_ps(moved ? as[u] * 0x1p120f : as[u]);
            __m512* lane = lanes[u] + 4 * h;
            add(lane[0], _mm512_extracti64x4_epi64(s0[u], h), w0, scale);
            add(lane[1], _mm512_extracti64x4_epi64(s1[u], h), w1, scale);
            add(lane[2], _mm512_extracti64x4_epi64(s2[u], h), w2, scale);
            add(lane[3], _mm512_extracti64x4_epi64(s3[u], h), w3, scale);
        }
    };
    half.template operator()<0>();
    half.template operator()<1>();
}

template <int N>
void columns_avx512(const IntOrder& order, const IntMatrix& m, const float* table, const IntActs& a, const int* used,
                    std::uint32_t mask, int tokens, std::size_t row0, std::size_t row1, float post, float* out,
                    std::size_t ldo) {
    constexpr std::size_t kAhead = 24;   // columns prefetched ahead
    const std::int8_t* values = weight_values(m.weights);
    const int bias = m.weights == Weights::int4 ? 8 : 12;
    alignas(16) std::uint8_t lut16[16];
    for(int i = 0; i < 16; ++i) lut16[i] = std::uint8_t(values[i] + bias);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(lut16)));
    const std::size_t cs = m.code_stride ? m.code_stride : m.rows / 2, ss = m.scale_stride ? m.scale_stride : m.rows;
    const std::size_t ratio = std::size_t(a.block) / kWeightBlock, L = std::size_t(order.lanes);
    const std::size_t pieces = (row1 - row0) / kColumnRows;
    const ScaleTable scale_of(table);
    thread_local std::vector<std::uint32_t> live;
    live.resize(m.cols);
    const std::size_t n = live_columns(a, m.cols, tokens, mask, live.data());
    // Lanes [token][piece][lane][vector]: 8 KiB a token and piece of 16 lanes.
    thread_local std::vector<float> store;
    const std::size_t floats = std::size_t(N) * pieces * L * kVectors * 16;
    store.assign(floats + 16, 0.0f);
    __m512* lanes = reinterpret_cast<__m512*>((reinterpret_cast<std::uintptr_t>(store.data()) + 63) / 64 * 64);
    const auto lane_at = [&](int u, std::size_t p, std::size_t l) { return lanes + ((std::size_t(u) * pieces + p) * L + l) * kVectors; };
    thread_local std::vector<std::uint8_t> zeros;   // an odd column's partner
    if(zeros.size() < pieces * 64) zeros.assign(pieces * 64, 0);
    BlockColumns c;
    std::size_t ahead = 0;
    for(std::size_t i = 0; i < n;) {
        const std::size_t b = live[i] / kWeightBlock;
        std::size_t end = i;
        for(; end < n && live[end] / kWeightBlock == b; ++end) c.codes[end - i] = m.codes + live[end] * cs + row0 / 2;
        const std::size_t count = end - i;
        for(; ahead < n && ahead < end + kAhead; ++ahead) {
            const std::uint8_t* next = m.codes + live[ahead] * cs + row0 / 2;
            for(std::size_t p = 0; p < pieces; ++p) _mm_prefetch(reinterpret_cast<const char*>(next + 64 * p), _MM_HINT_T0);
            if(ahead == 0 || live[ahead] / kWeightBlock != live[ahead - 1] / kWeightBlock) {
                const std::uint8_t* s = m.scales + live[ahead] / kWeightBlock * ss + row0;
                for(std::size_t p = 0; p < 2 * pieces; ++p) _mm_prefetch(reinterpret_cast<const char*>(s + 64 * p), _MM_HINT_T0);
            }
        }
        c.pairs = int((count + 1) / 2);
        float as[N];
        bool small = true;   // a scale x 2^120 stays finite
        for(int u = 0; u < N; ++u) {
            const std::int8_t* x = a.values + std::size_t(used[u]) * a.ld;
            int sum = 0;
            for(std::size_t j = 0; j < count; j += 2) {
                const int first = x[live[i + j]], second = j + 1 < count ? x[live[i + j + 1]] : 0;
                c.pair[u][j / 2] = _mm512_set1_epi16(std::int16_t((first & 255) | (second & 255) << 8));
                sum += first + second;
            }
            c.start[u] = _mm512_set1_epi16(std::int16_t(-bias * sum));
            as[u] = a.scales[std::size_t(used[u]) * a.lds + b / ratio];
            small = small && as[u] < 128.0f;
        }
        if(count % 2) c.codes[count] = zeros.data();
        for(std::size_t p = 0; p < pieces; ++p) {
            __m512* to[N];
            for(int u = 0; u < N; ++u) to[u] = lane_at(u, p, b % L);
            column_piece<N>(c, p * 64, lut, scale_of, m.scales + b * ss + row0 + p * kColumnRows, as, small, to);
        }
        i = end;
    }
    const __m512 times = _mm512_set1_ps(post);
    for(int u = 0; u < N; ++u)
        for(std::size_t p = 0; p < pieces; ++p) {
            __m512* acc = lane_at(u, p, 0);
            if(order.reduce == host_nvfp4::Reduce::halving) {
                for(std::size_t w = L / 2; w >= 1; w /= 2)
                    for(std::size_t j = 0; j < w * kVectors; ++j) acc[j] = _mm512_add_ps(acc[j], acc[j + w * kVectors]);
            } else {
                for(std::size_t l = 1; l < L; ++l)
                    for(std::size_t j = 0; j < kVectors; ++j) acc[j] = _mm512_add_ps(acc[j], acc[l * kVectors + j]);
            }
            float* o = out + std::size_t(used[u]) * ldo + row0 + p * kColumnRows;
            for(std::size_t h = 0; h < 2; ++h) {   // rows 4i + k from vector k's lane i
                __m512 v[4];
                for(std::size_t k = 0; k < 4; ++k) v[k] = _mm512_mul_ps(acc[4 * h + k], times);
                const __m512d u0 = _mm512_castps_pd(_mm512_unpacklo_ps(v[0], v[1])), u1 = _mm512_castps_pd(_mm512_unpackhi_ps(v[0], v[1]));
                const __m512d u2 = _mm512_castps_pd(_mm512_unpacklo_ps(v[2], v[3])), u3 = _mm512_castps_pd(_mm512_unpackhi_ps(v[2], v[3]));
                const __m512 r0 = _mm512_castpd_ps(_mm512_unpacklo_pd(u0, u2)), r1 = _mm512_castpd_ps(_mm512_unpackhi_pd(u0, u2));
                const __m512 r2 = _mm512_castpd_ps(_mm512_unpacklo_pd(u1, u3)), r3 = _mm512_castpd_ps(_mm512_unpackhi_pd(u1, u3));
                const __m512 s0 = _mm512_shuffle_f32x4(r0, r1, 0x88), s1 = _mm512_shuffle_f32x4(r2, r3, 0x88);
                const __m512 s2 = _mm512_shuffle_f32x4(r0, r1, 0xdd), s3 = _mm512_shuffle_f32x4(r2, r3, 0xdd);
                _mm512_storeu_ps(o + 64 * h, _mm512_shuffle_f32x4(s0, s1, 0x88));
                _mm512_storeu_ps(o + 64 * h + 16, _mm512_shuffle_f32x4(s2, s3, 0x88));
                _mm512_storeu_ps(o + 64 * h + 32, _mm512_shuffle_f32x4(s0, s1, 0xdd));
                _mm512_storeu_ps(o + 64 * h + 48, _mm512_shuffle_f32x4(s2, s3, 0xdd));
            }
        }
}

// The activations of N tokens as the rows layout reads them: for the 64 bytes of codes from byte 64g on, whose low
// nibbles are the even elements and high nibbles the odd ones, even[g] and odd[g], padded with zeros to groups of 256; and
// each block's bias x the sum of its activations, which the unsigned weights (value + bias) add to its sum.
struct RowActs {
    const __m512i *even, *odd, *bias;   // [token][groups][2], [token][groups][2] and, of 16 blocks, [token][groups]
    std::size_t groups;
};
// A group's 16 block sums from the partial sums of its two halves, two a block.
inline __m512i paired(__m512i p0, __m512i p1) {
    const __m512i first = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i second = _mm512_add_epi32(first, _mm512_set1_epi32(1));
    return _mm512_add_epi32(_mm512_permutex2var_epi32(p0, first, p1), _mm512_permutex2var_epi32(p0, second, p1));
}
RowActs row_activations(const IntActs& a, std::size_t cols, const int* used, int count, int bias) {
    thread_local std::vector<std::int8_t> buffer;
    const std::size_t groups = (cols + 255) / 256, each = std::size_t(count) * groups;
    if(buffer.size() < each * 320 + 64) buffer.resize(each * 320 + 64);
    __m512i* even = reinterpret_cast<__m512i*>((reinterpret_cast<std::uintptr_t>(buffer.data()) + 63) / 64 * 64);
    __m512i *odd = even + 2 * each, *sums = odd + 2 * each;
    const __m512i weight = _mm512_set1_epi8(std::int8_t(bias)), zero = _mm512_setzero_si512();
    for(int u = 0; u < count; ++u) {
        const std::int8_t* x = a.values + std::size_t(used[u]) * a.ld;
        for(std::size_t g = 0; g < groups; ++g) {
            __m512i partial[2];
            for(std::size_t h = 0; h < 2; ++h) {   // 128 activations, whole vectors of 64 up to cols
                const std::size_t at = 256 * g + 128 * h, to = (std::size_t(u) * groups + g) * 2 + h;
                const __m512i v0 = at < cols ? _mm512_loadu_si512(x + at) : zero;
                const __m512i v1 = at + 64 < cols ? _mm512_loadu_si512(x + at + 64) : zero;
                const auto join = [](__m256i lo, __m256i hi) { return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1); };
                even[to] = join(_mm512_cvtepi16_epi8(v0), _mm512_cvtepi16_epi8(v1));
                odd[to] = join(_mm512_cvtepi16_epi8(_mm512_srli_epi16(v0, 8)), _mm512_cvtepi16_epi8(_mm512_srli_epi16(v1, 8)));
                partial[h] = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, weight, even[to]), weight, odd[to]);
            }
            sums[std::size_t(u) * groups + g] = paired(partial[0], partial[1]);
        }
    }
    return {even, odd, sums, groups};
}

// The rows layout for N tokens: 64 bytes of codes hold 8 blocks, block i in quadword i. Their low and high nibbles decode
// to unsigned weights, two vpdpbusd a token leave two partial sums a block, and a group of 16 blocks takes the declared
// step in one vector.
template <int N>
void rows_avx512(const IntOrder& order, const IntMatrix& m, const float* scales, const float* table, const IntActs& a,
                 const int* used, std::size_t row0, std::size_t row1, float post, float* out, std::size_t ldo) {
    const std::int8_t* values = weight_values(m.weights);
    const int bias = m.weights == Weights::int4 ? 8 : 12;
    alignas(16) std::uint8_t lut16[16];
    for(int i = 0; i < 16; ++i) lut16[i] = std::uint8_t(values[i] + bias);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(lut16)));
    const __m512i nib = _mm512_set1_epi8(15), zero = _mm512_setzero_si512();
    const __m512i twice = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);   // a 32-block scale twice
    const std::size_t blocks = m.cols / kWeightBlock, ratio = std::size_t(a.block) / kWeightBlock;
    const std::size_t cstride = m.code_stride ? m.code_stride : m.cols / 2;
    const std::size_t sstride = m.scale_stride ? m.scale_stride : blocks;
    const RowActs acts = row_activations(a, m.cols, used, N, bias);
    const ScaleTable scale_of(table);
    const bool wide = order.lanes == 32;
    for(std::size_t r = row0; r < row1; ++r) {
        const std::uint8_t* codes = m.codes + r * cstride;
        const std::uint8_t* sb = m.scales ? m.scales + r * sstride : nullptr;
        const float* ws = table ? nullptr : scales + (r - row0) * blocks;
        __m512 acc[2][N];
#pragma GCC unroll 8
        for(int u = 0; u < N; ++u) acc[0][u] = acc[1][u] = _mm512_setzero_ps();
        for(std::size_t g = 0; g < acts.groups; ++g) {
            const std::size_t b0 = g * kGroup, left = blocks - b0;   // left: a multiple of 4
            const bool full = left >= kGroup;
            const __mmask16 live = full ? __mmask16(0xffff) : __mmask16((1u << left) - 1u);
            __m512i q0, q1;
            if(full) [[likely]] {
                q0 = _mm512_loadu_si512(codes + 128 * g);
                q1 = _mm512_loadu_si512(codes + 128 * g + 64);
            } else {   // nothing past the row's codes is read
                q0 = _mm512_maskz_loadu_epi64(__mmask8(live), codes + 128 * g);
                q1 = left > 8 ? _mm512_maskz_loadu_epi64(__mmask8(live >> 8), codes + 128 * g + 64) : zero;
            }
            const __m512i e0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(q0, nib)), o0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(q0, 4), nib));
            const __m512i e1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(q1, nib)), o1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(q1, 4), nib));
            const __m512 wv = block_scales(scale_of, sb ? sb + b0 : nullptr, ws ? ws + b0 : nullptr, live);
#pragma GCC unroll 8
            for(int u = 0; u < N; ++u) {
                const __m512i *even = acts.even + (std::size_t(u) * acts.groups + g) * 2, *odd = acts.odd + (std::size_t(u) * acts.groups + g) * 2;
                const __m512i p0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, e0, even[0]), o0, odd[0]);
                const __m512i p1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, e1, even[1]), o1, odd[1]);
                const __m512 s = _mm512_cvtepi32_ps(_mm512_sub_epi32(paired(p0, p1), acts.bias[std::size_t(u) * acts.groups + g]));
                // The activation scale of each block, then the product rounded as the oracle rounds it.
                const float* xs = a.scales + std::size_t(used[u]) * a.lds;
                const __m512 as = ratio == 1 ? _mm512_maskz_loadu_ps(live, xs + b0)
                                             : _mm512_permutexvar_ps(twice, _mm512_maskz_loadu_ps(
                                                   __mmask16((1u << ((full ? std::size_t(kGroup) : left) / 2)) - 1u), xs + b0 / 2));
                __m512& lane = acc[wide ? g % 2 : 0][u];
                lane = full ? _mm512_fmadd_ps(s, _mm512_mul_ps(wv, as), lane)
                            : _mm512_mask3_fmadd_ps(s, _mm512_mul_ps(wv, as), lane, live);   // off lanes keep theirs
            }
        }
        for(int u = 0; u < N; ++u) out[std::size_t(used[u]) * ldo + r] = reduce_lanes(acc[0][u], acc[1][u], order) * post;
    }
}

// run<N>() for the tokens of a call, so each count's loops unroll.
template <class Run>
void by_count(int count, Run&& run) {
    switch(count) {
        case 1: return run.template operator()<1>();
        case 2: return run.template operator()<2>();
        case 3: return run.template operator()<3>();
        case 4: return run.template operator()<4>();
        case 5: return run.template operator()<5>();
        case 6: return run.template operator()<6>();
        case 7: return run.template operator()<7>();
        case 8: return run.template operator()<8>();
        default: return;
    }
}

}  // namespace

void int_columns_avx512(const IntOrder& order, const IntMatrix& m, const float* table, const IntActs& a, int tokens,
                        std::uint32_t mask, std::size_t row0, std::size_t row1, float post, float* out, std::size_t ldo) {
    int used[kMaxTokens], count = 0;
    for(int t = 0; t < tokens; ++t)
        if(mask & (1u << t)) used[count++] = t;
    by_count(count, [&]<int N>() { columns_avx512<N>(order, m, table, a, used, mask, tokens, row0, row1, post, out, ldo); });
}

void quantize_e2m1x2_avx512(const float* x, std::size_t n, float global, std::int8_t* values, float* scales,
                            std::uint8_t* scale_bytes) {
    const __m512 g = _mm512_set1_ps(global), six = _mm512_set1_ps(6.0f), zero = _mm512_setzero_ps();
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i value_of = _mm512_setr_epi32(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    for(std::size_t b = 0; b < n / 16; ++b) {
        const __m512 v = _mm512_loadu_ps(x + 16 * b);
        // amax = fmax over |v|, from 0: a NaN is passed over.
        const __mmask16 numbers = _mm512_cmp_ps_mask(v, v, _CMP_ORD_Q);
        const float amax = _mm512_reduce_max_ps(_mm512_maskz_mov_ps(numbers, _mm512_abs_ps(v)));
        const float wanted = (amax * global) / 6.0f;
        float decoded;
        const std::uint8_t byte = e4m3_code(std::isfinite(wanted) ? wanted : 448.0f, &decoded);
        if(decoded > 0.0f) {
            const __m512 q = _mm512_div_ps(_mm512_mul_ps(v, g), _mm512_set1_ps(decoded));
            const __m512 m = _mm512_min_ps(_mm512_abs_ps(q), six);
            // The code is how many of the E2M1 magnitudes' midpoints the value is past: a tie goes to the even code,
            // so the odd midpoints (0.75, 1.75, 3.5: the next code is even) count at equality.
            __m512i code = _mm512_setzero_si512();
            const auto past = [&](__mmask16 k) { code = _mm512_mask_add_epi32(code, k, code, one); };
            past(_mm512_cmp_ps_mask(m, _mm512_set1_ps(0.25f), _CMP_GT_OQ));
            past(_mm512_cmp_ps_mask(m, _mm512_set1_ps(0.75f), _CMP_GE_OQ));
            past(_mm512_cmp_ps_mask(m, _mm512_set1_ps(1.25f), _CMP_GT_OQ));
            past(_mm512_cmp_ps_mask(m, _mm512_set1_ps(1.75f), _CMP_GE_OQ));
            past(_mm512_cmp_ps_mask(m, _mm512_set1_ps(2.5f), _CMP_GT_OQ));
            past(_mm512_cmp_ps_mask(m, _mm512_set1_ps(3.5f), _CMP_GE_OQ));
            past(_mm512_cmp_ps_mask(m, _mm512_set1_ps(5.0f), _CMP_GT_OQ));
            const __mmask16 negative = _mm512_cmp_ps_mask(q, zero, _CMP_LT_OQ) & _mm512_test_epi32_mask(code, code);
            code = _mm512_mask_or_epi32(code, negative, code, _mm512_set1_epi32(8));
            code = _mm512_maskz_mov_epi32(_mm512_cmp_ps_mask(q, q, _CMP_ORD_Q), code);   // a NaN quantizes to 0
            _mm_storeu_si128(reinterpret_cast<__m128i*>(values + 16 * b),
                             _mm512_cvtepi32_epi8(_mm512_permutexvar_epi32(code, value_of)));
        } else {
            std::memset(values + 16 * b, 0, 16);
        }
        scales[b] = decoded / global;
        if(scale_bytes) scale_bytes[b] = byte;
    }
}

void swiglu_rows_avx512(const float* gate, const float* up, std::size_t n, float* out) {
    const __m512i sign = _mm512_set1_epi32(int(0x80000000u));
    const __m512 one = _mm512_set1_ps(1.0f);
    for(std::size_t k = 0; k + 16 <= n; k += 16) {
        const __m512 x = _mm512_loadu_ps(gate + k);
        const __m512 minus = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(x), sign));
        const __m512 silu = _mm512_div_ps(x, _mm512_add_ps(one, exp_declared_16(minus)));
        _mm512_storeu_ps(out + k, _mm512_mul_ps(silu, _mm512_loadu_ps(up + k)));
    }
}

void int_rows_avx512(const IntOrder& order, const IntMatrix& m, const float* scales, const float* table, const IntActs& a,
                     int tokens, std::uint32_t mask, std::size_t row0, std::size_t row1, float post, float* out,
                     std::size_t ldo) {
    if(m.layout == Layout::interleaved) {
        interleaved_avx512(order, m, scales, table, a, tokens, mask, row0, row1, post, out, ldo);
        return;
    }
    int used[kMaxTokens], count = 0;
    for(int t = 0; t < tokens; ++t)
        if(mask & (1u << t)) used[count++] = t;
    by_count(count, [&]<int N>() { rows_avx512<N>(order, m, scales, table, a, used, row0, row1, post, out, ldo); });
}

}  // namespace crit::techniques::host_int::detail
