#!/bin/sh
# enc-profile.sh <report-dir>: where the encoder spends its time and how many trials each block
# gets (enc-profile.yml). For the speeds default and fast: the wall time of `hevc-encx bench` (2
# synthetic 1080p pictures, 1 thread), then callgrind (instructions, not time) on 1 picture, with
# the 40 functions of the highest self and inclusive cost. Then the trial counts of the search at
# every speed: the ignored unit test `trial_counts` of the release test binary hevc-lib-tests.
# Writes <report-dir>/summary.md and <report-dir>/status and exits 0. Information only, no gate:
# the status is 0 unless a step fails; a failed step does not stop the ones after it.
set -u
export LC_ALL=C
REP=$1 bad=0
mkdir -p "$REP"
# callgrind cannot run AVX-512 code: on x86_64 the callgrind runs force the AVX2 tier.
TIER=default SIMD=
[ "$(uname -m)" = x86_64 ] && TIER=avx2 SIMD=HEVC_SIMD=avx2
{
  echo "## hevc-rs encoder profile: 1920x1080 8-bit synthetic pictures, QP 26, 1 thread"; echo
  cpu=$(lscpu 2> /dev/null | sed -n 's/^Model name: *//p' | head -n1)
  echo "CPU: ${cpu:-unknown}, $(nproc) CPUs. SIMD tier of the callgrind runs: $TIER."; echo
  for s in default fast; do
    st=$(date +%s%N)
    r=$(hevc-encx bench --threads 1 --pictures 2 --speed $s) || { bad=1; r=failed; }
    t=$(( ($(date +%s%N) - st) / 1000000 ))
    echo "### $s: $t ms wall for 2 pictures (seconds per picture, bytes: $r)"; echo
    out=$REP/callgrind.$s.out
    env $SIMD valgrind --tool=callgrind --callgrind-out-file="$out" \
      hevc-encx bench --threads 1 --pictures 1 --speed $s > /dev/null 2>&1 || bad=1
    # The total line (PROGRAM TOTALS), then the 40 functions of the highest cost.
    for inc in no yes; do
      [ $inc = no ] && k=self || k=inclusive
      echo "#### $s: callgrind, $k cost, 1 picture"; echo
      echo '```'
      callgrind_annotate --inclusive=$inc "$out" 2> /dev/null | grep -E '^ *[0-9][0-9,]* ' \
        | head -n 41 | cut -c1-200
      echo '```'; echo
    done
  done
  echo "### Trial counts of the search, picture 0, every speed"; echo
  if hevc-lib-tests --exact enc::pic::tests::trial_counts --ignored --nocapture --test-threads 1 \
    > /tmp/counts.txt 2>&1 && grep -q '^test result: ok\. 1 passed' /tmp/counts.txt; then
    # libtest may print the first row on the line of the test's name.
    grep -o '|.*|$' /tmp/counts.txt
  else
    bad=1
    echo '```'; tail -n 40 /tmp/counts.txt | cut -c1-200; echo '```'
  fi
} > "$REP/summary.md"
echo $bad > "$REP/status"
