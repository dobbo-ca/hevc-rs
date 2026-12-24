#!/bin/sh
# enc-profile.sh <report-dir>: where the encoder spends its time and how many trials each block
# gets (enc-profile.yml). For the speeds default and fast: the wall time of `hevc-encx bench` (2
# synthetic 1080p pictures, 1 thread), then callgrind (instructions, not time) on 1 picture, with
# the 40 functions of the highest self and inclusive cost and the callers of memset and memcpy.
# Then the photographs (/photos/yuv/*.yuv, tests/parity/enc-photos.txt): the time of each, then
# one callgrind run over all of them (every picture is an IDR, so the run of the concatenated
# pictures is the sum of the runs of each), with the same 40 functions. Then the trial counts of
# the search at every speed, on the 8 synthetic pictures of the bench and on the photographs
# (HEVC_TALLY_YUV): the ignored unit test `trial_counts` of the release test binary
# hevc-lib-tests; a failed test-build check (the cached intra reference samples, the reused
# blocks of the RDOQ pass) sets the status.
# Writes <report-dir>/summary.md and <report-dir>/status and exits 0. The numbers are
# information only; the status is 0 unless a step fails; a failed step does not stop the ones
# after it, and a status other than 0 fails the job (enc-profile.yml).
set -u
export LC_ALL=C
REP=$1 bad=0
mkdir -p "$REP"
# callgrind cannot run AVX-512 code: on x86_64 the callgrind runs force the AVX2 tier; on aarch64
# they force NEON.
ARCH=$(uname -m) TIER=default SIMD=
case $ARCH in
  x86_64) TIER=avx2 SIMD=HEVC_SIMD=avx2 ;;
  aarch64) TIER=neon SIMD=HEVC_SIMD=neon ;;
esac
# top <out> <speed> <what>: the total line (PROGRAM TOTALS), then the 40 functions of the highest
# self and inclusive cost.
top() {
  for inc in no yes; do
    [ $inc = no ] && k=self || k=inclusive
    echo "#### $2: callgrind, $k cost, $3"; echo
    # callgrind on aarch64 loses track of calls and returns, so inclusive costs (and recursion
    # cycles, the '2 names) are wrong there; self costs hold.
    [ $inc = yes ] && [ $ARCH = aarch64 ] && echo 'Not reliable on aarch64: use self cost.' && echo
    echo '```'
    callgrind_annotate --inclusive=$inc "$1" 2> /dev/null | grep -E '^ *[0-9][0-9,]* ' \
      | head -n 41 | cut -c1-200
    echo '```'; echo
  done
}
# counts <what> [<VAR=value>]: the tables of the ignored unit test trial_counts, every speed, with
# the variable set where given.
counts() {
  echo "### Trial counts of the search, $1, every speed"; echo
  if env ${2:-} hevc-lib-tests --exact enc::pic::tests::trial_counts --ignored --nocapture \
    --test-threads 1 > /tmp/counts.txt 2>&1 && grep -q '^test result: ok\. 1 passed' /tmp/counts.txt
  then
    # The rows of the tables (libtest may print the first on the line of the test's name) and
    # the blank lines that part them.
    sed -n -e 's/^[^|]*\(|.*|\)$/\1/p' -e '/^$/p' /tmp/counts.txt
  else
    bad=1
    echo '```'; tail -n 40 /tmp/counts.txt | cut -c1-200; echo '```'
  fi
  echo
}
# The photographs, concatenated: one picture each.
P=/tmp/photos.yuv np=0
: > $P
for f in /photos/yuv/*.yuv; do
  [ -f "$f" ] || continue
  cat "$f" >> $P || bad=1
  np=$((np + 1))
done
[ $np -gt 0 ] || bad=1
{
  echo "## hevc-rs encoder profile, $ARCH: 1920x1080 8-bit synthetic pictures and photographs, QP 19 (trial counts: QP 26), 1 thread"; echo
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
    top "$out" $s "1 picture"
    # The callers of memset and of memcpy (glibc's memcpy runs as a __memmove_* variant): the
    # first 10 lines of the callgrind_annotate --tree=caller entry of the costliest such function.
    for fn in memset 'mem(cpy|move)'; do
      echo "#### $s: callers of $fn, 1 picture"; echo
      echo '```'
      callgrind_annotate --tree=caller "$out" 2> /dev/null \
        | awk -v RS= -F '\n' -v f="$fn" '$NF ~ f' | head -n 10 | cut -c1-200
      echo '```'; echo
    done
    echo "### $s: photographs, 1 picture each"; echo
    for f in /photos/yuv/*.yuv; do
      [ -f "$f" ] || continue
      r=$(hevc-encx bench --threads 1 --pictures 1 --speed $s --yuv "$f") || { bad=1; r=failed; }
      echo "- $(basename "$f" .yuv): $r (seconds per picture, bytes)"
    done
    echo
    out=$REP/callgrind.$s.photos.out
    env $SIMD valgrind --tool=callgrind --callgrind-out-file="$out" \
      hevc-encx bench --threads 1 --pictures $np --speed $s --yuv $P > /dev/null 2>&1 || bad=1
    top "$out" $s "$np photographs"
  done
  counts "8 synthetic pictures"
  [ $np -gt 0 ] && counts "$np photographs" HEVC_TALLY_YUV=$P
} > "$REP/summary.md"
echo $bad > "$REP/status"
