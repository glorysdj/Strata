// strata/quant/iq1s_unfold.hpp - IQ1_S rows unfolded at load time to a lookup-free layout (80 bytes a 256 values, two bit
// masks and the signed sub-block scales), and their dot with a Q8_K activation row: the bits of the Arith::Avx2 contract
// (dot_iq1_s_q8_K), 1.7-1.9 x faster on a core than the AVX-512 gather dot.  Opt-in (the caller decides); offered only
// where the gather dot is (caps().gather_fast) and the CPU runs Isa::Avx512 - elsewhere iq1s_unfold_ok() is false.
#pragma once
#include <cstddef>

namespace strata::quant {

constexpr size_t kIq1sUnfoldBlockBytes = 80;   // per QK_K (256) values; block_iq1_s: 50

/// This CPU can run the unfolded dot and the gather dot is offered here (the same gate).
bool iq1s_unfold_ok() noexcept;
/// Bytes of an unfolded row of k values (k % 256 == 0).
inline size_t iq1s_unfold_row_bytes(int k) noexcept { return (size_t) (k / 256) * kIq1sUnfoldBlockBytes; }
/// `nrows` rows of k values, block_iq1_s -> unfolded (src: nrows * row_bytes(IQ1_S, k) bytes, dst: nrows * iq1s_unfold_row_bytes).
void iq1s_unfold_rows(const void* src, void* dst, size_t nrows, int k) noexcept;
/// out[t][r] = (unfolded row r of w, rows `ub` bytes apart) . act[t] (Q8_K, k values) for r0 <= r < r1, t < nt.
void iq1s_unfold_dot_rows(int k, const void* w, size_t ub, const void* const* act, int nt, float* const* out, int r0, int r1) noexcept;

}  // namespace strata::quant
