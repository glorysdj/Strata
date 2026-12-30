#!/bin/bash
# build_iq1s_unfold_bench.sh OUT_DIR [BENCH_FLAGS in the environment, e.g. -DIQ1S_UNFOLD_PF=2048] : strata_quant's sources (no CMake) + the unfolded-IQ1_S bench, with quant.cmake's flags
set -e
R=$(cd "$(dirname "$0")/.." && pwd); O=${1:?out dir}; mkdir -p "$O"; S=$R/engine/src/quant
INC="-I$R/engine/include -I$S -I$S/x86"
C="g++ -O3 -DNDEBUG -std=c++20 $INC -DSTRATA_QUANT_X86_TIERS=1 -DSTRATA_SK_X86_TIERS=1"
A512="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx2 -mfma -mf16c -ffp-contract=fast"
A2="-mavx2 -mfma -mf16c -ffp-contract=fast"
for f in types isa dispatch selfcheck act_ref dot_generic dequant sk_dispatch sk_codecs_base; do
  fl=""; case $f in dot_generic|act_ref) fl="-ffp-contract=off";; sk_codecs_base) fl="-ffp-contract=off -mno-avx -mno-avx2 -mno-fma -mno-f16c";; esac
  $C $fl -c $S/$f.cpp -o $O/$f.o & done
for f in dot_avx2 act_avx2; do $C $A2 -c $S/x86/$f.cpp -o $O/$f.o & done
$C -mavx -mno-avx2 -mno-fma -mno-f16c -ffp-contract=fast -c $S/x86/dot_avx.cpp -o $O/dot_avx.o &
$C -mavx -mno-avx2 -mno-fma -mno-f16c -ffp-contract=fast -c $S/x86/act_avx.cpp -o $O/act_avx.o &
$C $A512 -c $S/x86/dot_avx512.cpp -o $O/dot_avx512.o &
$C $A512 -c $S/x86/act_avx512.cpp -o $O/act_avx512.o &
$C -mavx2 -mfma -mf16c -ffp-contract=off -c $S/x86/sk_codecs_avx2.cpp -o $O/sk_avx2.o &
$C -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx2 -mfma -mf16c -ffp-contract=off -c $S/x86/sk_codecs_avx512.cpp -o $O/sk_avx512.o &
$C $A512 $BENCH_FLAGS -c $R/engine/tests/quant/iq1s_unfold_bench.cpp -o $O/bench.o &
wait
g++ -O3 $O/*.o -o $O/iq1s_unfold_bench -lpthread
echo built $O/iq1s_unfold_bench
