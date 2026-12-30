// Offline micro-benchmark and bit-exactness check of the unfolded IQ1_S dot (src/quant/x86/iq1s_unfold.hpp) against
//   ref  = the Arith::Avx2 dot (dot_iq1_s_q8_K), the contract;
//   base = the library's best dot on this CPU (the AVX-512 gather dot of d9c908d47 where caps().gather_fast).
// usage: iq1s_unfold_bench [MB_per_thread=512] [reps=3] [threads=16]
// Build: tools/build_iq1s_unfold_bench.sh
#include "tier_common.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <pthread.h>
#include <random>
#include <sched.h>
#include <thread>
#include <vector>

namespace strata::quant::cand {
#include "x86_helpers.inc"
#include "iq1s_unfold.hpp"
}  // namespace strata::quant::cand

namespace sq = strata::quant;
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void fill_weights(std::vector<uint8_t>& w, std::mt19937& rng) {
    for (auto& b : w) b = (uint8_t) rng();
    for (size_t p = 0; p + sizeof(block_iq1_s) <= w.size(); p += sizeof(block_iq1_s)) { w[p] = 0x00; w[p + 1] = 0x20; }   // finite fp16 d
}

struct Res { double sec; };
// run fn(thread t) on T threads pinned to cores 0..T-1 (cores 16.. are the SMT siblings here), best of reps; barrier-aligned
template <class F> static double run_threads(int T, int reps, F&& fn) {
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        std::atomic<int> ready{0}; std::atomic<bool> go{false};
        std::vector<double> t1(T);
        std::vector<std::thread> th;
        for (int t = 0; t < T; ++t) th.emplace_back([&, t] {
            cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(t, &cs); sched_setaffinity(0, sizeof cs, &cs);
            ready++; while (!go.load()) {}
            const double a = now_s(); fn(t); t1[t] = now_s() - a;
        });
        while (ready.load() < T) {}
        go = true;
        for (auto& x : th) x.join();
        double m = 0; for (double v : t1) m = std::max(m, v);
        best = std::min(best, m);
    }
    return best;
}

int main(int argc, char** argv) {
    const size_t MB = argc > 1 ? std::atoi(argv[1]) : 512;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 3;
    const int T = argc > 3 ? std::atoi(argv[3]) : 16;
    const sq::DotKernel* ref = sq::dot_kernel(sq::Type::IQ1_S, sq::Arith::Avx2, sq::Isa::Avx2);
    const sq::DotKernel* base = sq::dot_kernel(sq::Type::IQ1_S, sq::default_arith());
    const sq::ActKernel* ak = sq::act_kernel(sq::Type::Q8_K, sq::default_arith());
    std::printf("ref: %s  base: %s  act: %s\n", ref->name, base->name, ak->name);
    std::mt19937 rng(17);
    // --- exactness: random blocks (random qs/qh/d), activations with -128 and large dynamic range
    long bad_unfold = 0; long bad_by[2] = {0, 0}; long bad_base = 0, bad_new = 0, total = 0;
    const int ntrial = argc > 4 ? std::atoi(argv[4]) : 9000;
    for (int k : {5120, 2304, 7168}) {
        const int nb = k / 256;
        for (int trial = 0; trial < ntrial; ++trial) {
            std::vector<block_iq1_s> w(nb);
            for (auto& b : w) {
                uint8_t* p = (uint8_t*) &b;
                for (size_t j = 0; j < sizeof b; ++j) p[j] = (uint8_t) rng();
                b.d = (uint16_t) (0x1000 + rng() % 0x2000);
            }
            std::vector<sq::cand::block_iq1_s_u> u(nb);
            sq::cand::iq1s_unfold_row(w.data(), u.data(), nb);
            {   // the vectorised unfold = the scalar one, byte for byte
                std::vector<sq::cand::block_iq1_s_u> ur(nb);
                for (int i = 0; i < nb; ++i) sq::cand::iq1s_unfold_block_ref(w[i], ur[i]);
                if (std::memcmp(ur.data(), u.data(), nb * sizeof(sq::cand::block_iq1_s_u)) != 0) ++bad_unfold;
            }
            std::vector<float> xf(k);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto& v : xf) v = nd(rng) * (trial % 3 == 0 ? 50.f : 1.f);
            if (trial % 2) xf[rng() % k] = -1e4f;   // dominant negative value -> -128 in its block
            std::vector<block_q8_K> a(nb);
            ak->fn(xf.data(), a.data(), k);
            if (trial % 2) {   // the quantizer never emits -128 (it clamps at -127..127); inject it, as a Q8_K producer other than ggml's may: about 1 value in 8, bsums kept consistent
                for (auto& b : a) {
                    for (int j = 0; j < 256; ++j) if (rng() % 8 == 0) b.qs[j] = -128;
                    for (int j = 0; j < 16; ++j) { int t = 0; for (int e = 0; e < 16; ++e) t += b.qs[16 * j + e]; b.bsums[j] = (int16_t) t; }
                }
            }
            float r, b, c;
            ref->fn(k, &r, w.data(), a.data());
            base->fn(k, &b, w.data(), a.data());
            sq::cand::dot_iq1_s_u_q8_K(k, &c, u.data(), a.data());
            bad_base += std::memcmp(&r, &b, 4) != 0;
            bad_new += std::memcmp(&r, &c, 4) != 0; if (std::memcmp(&r, &c, 4) != 0) { bad_by[trial % 2]++; if (getenv("DBG") && bad_new < 8) std::printf("k %d trial %d ref %.9g new %.9g base %.9g\n", k, trial, r, c, b); }
            ++total;
        }
    }
    std::printf("unfold(vector) != unfold(scalar) in %ld rows\n", bad_unfold);
    std::printf("bit check, %ld rows (k 5120/2304/7168, half with -128 injected): mismatches vs Avx2 reference: base %ld, unfolded %ld (plain-activation trials %ld, -128 trials %ld)\n", total, bad_base, bad_new, bad_by[0], bad_by[1]);

    // --- timing: single thread, then T threads, rows streamed from per-thread buffers far larger than the caches
    for (int k : {5120, 2304}) {
        const int nb = k / 256;
        const size_t rb = (size_t) nb * sizeof(block_iq1_s), rbu = (size_t) nb * sizeof(sq::cand::block_iq1_s_u);
        const size_t nrows = (MB << 20) / rb;
        const int passes = MB >= 128 ? 1 : (int) (256 / MB);   // small buffers (cache-resident compute test): repeat
        const double scale = passes;
        std::vector<float> xf(k);
        for (auto& v : xf) v = std::uniform_real_distribution<float>(-1, 1)(rng);
        std::vector<block_q8_K> a(nb);
        ak->fn(xf.data(), a.data(), k);
        // per-thread buffers, first-touched by their own thread
        std::vector<uint8_t*> W(T), U(T);
        for (int t = 0; t < T; ++t) { W[t] = (uint8_t*) aligned_alloc(64, nrows * rb + 64); U[t] = (uint8_t*) aligned_alloc(64, nrows * rbu + 64); }
        run_threads(T, 1, [&](int t) {
            std::mt19937 r2(100 + t);
            std::vector<uint8_t> tmp(nrows * rb); fill_weights(tmp, r2);
            std::memcpy(W[t], tmp.data(), tmp.size());
            sq::cand::iq1s_unfold_row((const block_iq1_s*) W[t], (sq::cand::block_iq1_s_u*) U[t], (int) (nrows * nb));
        });
        std::vector<float> sinks(T * 16);
        auto rows_base = [&](int t) { float sk = 0; for (int ps = 0; ps < passes; ++ps) for (size_t i = 0; i < nrows; ++i) { float o; base->fn(k, &o, W[t] + i * rb, a.data()); sk += o; } sinks[t * 16] = sk; };
        auto rows_ref = [&](int t) { float sk = 0; for (int ps = 0; ps < passes; ++ps) for (size_t i = 0; i < nrows; ++i) { float o; ref->fn(k, &o, W[t] + i * rb, a.data()); sk += o; } sinks[t * 16] = sk; };
        auto rows_new = [&](int t) { float sk = 0; for (int ps = 0; ps < passes; ++ps) for (size_t i = 0; i < nrows; ++i) { float o; sq::cand::dot_iq1_s_u_q8_K(k, &o, (const sq::cand::block_iq1_s_u*) (U[t] + i * rbu), a.data()); sk += o; } sinks[t * 16] = sk; };
        // DRAM read ceiling on the same buffers: sum 64 B lines with plain loads (T threads)
        auto rows_read = [&](int t) { __m512i s = _mm512_setzero_si512(); for (int ps = 0; ps < passes; ++ps) for (size_t p = 0; p + 64 <= nrows * rbu; p += 64) s = _mm512_add_epi64(s, _mm512_load_si512(U[t] + p)); sinks[t * 16] = (float) _mm512_reduce_add_epi64(s); };
        for (int TT : {1, T}) {
            const double tb = run_threads(TT, reps, rows_base), tr = run_threads(TT, reps, rows_ref), tn = run_threads(TT, reps, rows_new);
            const double tR = run_threads(TT, reps, rows_read);
            const double rows = (double) nrows * TT * scale;
            std::printf("k %5d T %2d | ref(avx2) %6.2f GB/s | base %6.2f GB/s %8.3f Mrow/s | unfolded %6.2f GB/s (unfolded bytes) %6.2f GB/s (orig bytes) %8.3f Mrow/s | x%.3f vs base, x%.3f vs avx2 | DRAM-read of unfolded buffer %6.1f GB/s | unfolded dot reads %5.1f%% of it\n",
                        k, TT, rows * rb / tr / 1e9, rows * rb / tb / 1e9, rows / tb / 1e6, rows * rbu / tn / 1e9, rows * rb / tn / 1e9, rows / tn / 1e6,
                        tb / tn, tr / tn, rows * rbu / tR / 1e9, 100.0 * (rows * rbu / tn) / (rows * rbu / tR));
        }
        for (int t = 0; t < T; ++t) { free(W[t]); free(U[t]); }
    }
    return 0;
}
