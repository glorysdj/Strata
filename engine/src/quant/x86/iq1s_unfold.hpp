// src/quant/x86/iq1s_unfold.hpp - IQ1_S rows unfolded at load time to a lookup-free layout, and the AVX-512 VNNI dot of it.
// Phase 1 (offline micro-benchmark, tests/quant/iq1s_unfold_bench.cpp): not wired into the dispatcher.
//
// IQ1_S stores 11-bit indices into a 2048-entry grid of 8 values in {-1, 0, +1}.  Unfolded, a superblock (256 values) keeps
// the values themselves as two bit masks (non-zero, negative; bit v of value v) so the dot needs no index arithmetic and no
// gather: the masks go straight into k-registers.  The sub-block scales are kept signed (bit 15 of qh: the shift-sign), as
// int8 (|ls| = 2 * s3 + 1 <= 15).  The integer sums are the AVX2 dot's lane sums and the float steps keep its order, so the
// result is bit-identical to Arith::Avx2 (dot_iq1_s_q8_K).  Include after tier_common.hpp (inside namespace strata::quant).
#pragma once

struct block_iq1_s_u {      // 80 bytes per 256 values (2.5 bits per value; block_iq1_s: 50 bytes, 1.5625)
    uint64_t nz[4];         // value v of the superblock is non-zero: bit v % 64 of nz[v / 64]
    uint64_t neg[4];        // ... and negative
    int8_t sls[8];          // per 32-value sub-block: +-(2 * s3 + 1), the sign from the shift-sign bit
    uint16_t d;             // fp16 super-scale
    uint8_t pad[6];
};
static_assert(sizeof(block_iq1_s_u) == 80, "block_iq1_s_u");

static inline void iq1s_unfold_block_ref(const block_iq1_s& x, block_iq1_s_u& o) {
    std::memset(&o, 0, sizeof o);
    for (int g = 0; g < 32; ++g) {   // entry g: 8 values 8g..8g+7 of sub-block g / 4
        const uint32_t idx = (uint32_t) x.qs[g] | ((((uint32_t) x.qh[g / 4] >> (3 * (g % 4))) & 7u) << 8);
        const uint64_t row = iq1s_grid[idx];
        for (int j = 0; j < 8; ++j) {
            const int8_t v = (int8_t) (row >> (8 * j));
            const int pos = 8 * g + j;
            if (v != 0) o.nz[pos / 64] |= 1ull << (pos % 64);
            if (v < 0) o.neg[pos / 64] |= 1ull << (pos % 64);
        }
    }
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = 2 * ((x.qh[ib] >> 12) & 7) + 1;
        o.sls[ib] = (int8_t) ((x.qh[ib] & 0x8000) ? -ls : ls);
    }
    o.d = x.d;
}

// the same bytes, vectorised (the zmm dot's index build, four gathers, the sign and non-zero masks of the grid bytes):
// a few hundred cycles a superblock instead of a few thousand
static inline void iq1s_unfold_block(const block_iq1_s& x, block_iq1_s_u& o) {
    alignas(64) static const uint16_t kQhWord[32] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
    alignas(64) static const uint16_t kQhShift[32] = {0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9};
    const __m128i qh = _mm_loadu_si128((const __m128i*) x.qh);
    const __m512i hi3 = _mm512_and_si512(_mm512_srlv_epi16(_mm512_permutexvar_epi16(_mm512_load_si512(kQhWord), _mm512_castsi128_si512(qh)),
                                                         _mm512_load_si512(kQhShift)), _mm512_set1_epi16(7));
    const __m512i idx = _mm512_or_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) x.qs)), _mm512_slli_epi16(hi3, 8));
    for (int p = 0; p < 4; ++p) {
        const __m256i i16 = p < 2 ? _mm512_castsi512_si256(idx) : _mm512_extracti64x4_epi64(idx, 1);
        const __m256i i32 = _mm256_cvtepu16_epi32((p & 1) ? _mm256_extracti128_si256(i16, 1) : _mm256_castsi256_si128(i16));
        const __m512i g = _mm512_i32gather_epi64(i32, (const void*) iq1s_grid, 8);
        o.nz[p] = (uint64_t) _mm512_test_epi8_mask(g, g);
        o.neg[p] = (uint64_t) _mm512_movepi8_mask(g);
    }
    const __m128i ls = _mm_add_epi16(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 12), _mm_set1_epi16(7)), 1), _mm_set1_epi16(1));
    const __m128i sls16 = _mm_sign_epi16(ls, _mm_or_si128(qh, _mm_set1_epi16(1)));   // bit 15 of qh: -ls
    _mm_storel_epi64((__m128i*) o.sls, _mm_packs_epi16(sls16, sls16));
    o.d = x.d;
    std::memset(o.pad, 0, sizeof o.pad);
}

static inline void iq1s_unfold_row(const block_iq1_s* x, block_iq1_s_u* o, int nb) {
    for (int i = 0; i < nb; ++i) iq1s_unfold_block(x[i], o[i]);
}

#ifndef IQ1S_UNFOLD_PF
#define IQ1S_UNFOLD_PF 2048   // software prefetch distance in bytes ahead of the block being summed (0: none); 2048 measured best (see the note)
#endif

// dot of an unfolded row with a Q8_K activation row
static inline void dot_iq1_s_u_q8_K(int n, float* STRATA_RESTRICT s, const block_iq1_s_u* STRATA_RESTRICT x, const block_q8_K* STRATA_RESTRICT y) {
    const int nb = n / QK_K;
    __m256 accum = _mm256_setzero_ps();
    float accum1 = 0;
    __m512i lsel[4];   // pair p: its low 32 bytes take scale byte 2p, its high 32 bytes byte 2p + 1
    for (int p = 0; p < 4; ++p)
        lsel[p] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8((char) (2 * p))), _mm256_set1_epi8((char) (2 * p + 1)), 1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int i = 0; i < nb; ++i) {
        if (IQ1S_UNFOLD_PF) { _mm_prefetch((const char*) (x + i) + IQ1S_UNFOLD_PF, _MM_HINT_T0); _mm_prefetch((const char*) (x + i) + IQ1S_UNFOLD_PF + 64, _MM_HINT_T0); }
        const int8_t* q8 = y[i].qs;
        const __m128i sls = _mm_loadl_epi64((const __m128i*) x[i].sls);
        const __m256i bs = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*) y[i].bsums), ones16);
        const int sumi1 = _mm512_reduce_add_epi32(_mm512_zextsi256_si512(_mm256_mullo_epi32(bs, _mm256_cvtepi8_epi32(sls))));
        const __m512i lsb = _mm512_broadcast_i32x4(_mm_abs_epi8(sls));
        __m512i acc = _mm512_setzero_si512();
        for (int p = 0; p < 4; ++p) {
            const __mmask64 nz = (__mmask64) x[i].nz[p], neg = (__mmask64) x[i].neg[p];
            const __m512i q = _mm512_loadu_si512((const void*) (q8 + 64 * p));
            const __m512i sq = _mm512_mask_sub_epi8(q, neg, _mm512_setzero_si512(), q);   // 0 - q in 8 bits: -128 stays -128
            acc = _mm512_dpbusd_epi32(acc, _mm512_maskz_shuffle_epi8(nz, lsb, lsel[p]), sq);
        }
        const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
        const float d = y[i].d * h2f(x[i].d);
        accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accum);
        accum1 = __builtin_fmaf(d, (float) sumi1, accum1);
    }
    *s = hsum_float_8(accum) + IQ1S_DELTA * accum1;
}
