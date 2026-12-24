#!/bin/sh
# bench.sh <report-dir>: decode time of hevc-rs against libde265 (dec265) and ffmpeg on the intra
# prefix of every corpus stream, and against libheif (heic-oracle) on the HEIC corpus. Best of
# REPS runs (default 3) per tool and stream. Information only, no gate: the status is 0 unless a
# tool fails to run or no stream was timed.
#
# Columns: 1 thread (dec265 -t1, ffmpeg -threads 1, hevc-bench --threads 1) and default threads
# (dec265 -t$(nproc), ffmpeg with no -threads, hevc-bench with no --threads), for the default build
# of hevc-rs (runtime SIMD dispatch: the best tier of the host) and the x86-64-v4 build
# (hevc-bench-v4, docs/benchmarks.md). The 1-thread hevc-rs time is also given for the forced
# tiers HEVC_SIMD=scalar and avx2, so a kernel's gain is visible.
#
# Classes (from `hevc-oracle probe`): main (8-bit 4:2:0), main10 (10-bit 4:2:0), rext (the rest:
# 12-bit, 4:0:0), heic (the HEIC corpus; examples/heic and heic-oracle, HEIC_THREADS=1 for the
# 1-thread columns).
# `bench.sh enc <report-dir>`: the encoder (see below).
set -u
export LC_ALL=C
# bench.sh enc <report-dir>: encoder speed, bytes and quality (enc-bench.yml). Inputs: mix (8
# synthetic 1080p pictures) and every /photos/yuv/*.yuv (tests/parity/enc-photos.txt, one 1080p
# picture repeated 8 times). Per input, hevc-encx bench (BENCH_THREADS threads, speed BENCH_SPEED)
# REPS times (default 3); in A/B mode hevc-encx-base too, the two in alternating order (this build
# first in odd runs). Seconds per picture: median of the runs; ratio: median of the per-run ratios
# this / base. Bytes, PSNR and J: hevc-encx rd at QP 19 (picture 0, one encode per build), with
# J = SSE * 256 + lambda_q8 * 8 * bytes (SSE of Y, Cb and Cr). BD-rate (Bjontegaard, A/B mode):
# bytes of this vs base at equal PSNR-YUV, from hevc-encx rd at QP 22, 27, 32 and 37 (cubic fit of
# log10 bytes over PSNR-YUV, integrated over the PSNR range of both builds). Row "all": per run
# the sum over the inputs; for BD-rate the mean of the per-input values. No gate. With
# BENCH_DEPTH=10 (default 8) encx expands the 8-bit inputs to 10 bit and encodes Main 10.
if [ "${1:-}" = enc ]; then
  REP=$2 reps=${REPS:-3} TH=${BENCH_THREADS:-1} SP=${BENCH_SPEED:-default} T=/tmp/enc.tsv R=/tmp/enc-rd.tsv
  Q=/tmp/enc-qp.tsv D=${BENCH_DEPTH:-8} bad=0 AB=0 ins=
  command -v hevc-encx-base > /dev/null 2>&1 && AB=1
  mkdir -p "$REP"; : > $T; : > $R; : > $Q
  for f in mix /photos/yuv/*.yuv; do
    [ "$f" = mix ] || [ -f "$f" ] || continue
    n=$(basename "$f" .yuv) y="--depth $D"; [ "$f" = mix ] || y="$y --yuv $f"
    ins="$ins $n" i=1
    while [ $i -le "$reps" ]; do
      o="this base"; [ $((i & 1)) = 0 ] && o="base this"; [ $AB = 1 ] || o=this
      for b in $o; do
        x=hevc-encx; [ $b = base ] && x=hevc-encx-base
        r=$($x bench --threads "$TH" --pictures 8 --speed "$SP" $y) && echo "$n $i $b $r" >> $T || bad=1
      done
      i=$((i + 1))
    done
    o=this; [ $AB = 1 ] && o="this base"
    for b in $o; do
      x=hevc-encx; [ $b = base ] && x=hevc-encx-base
      r=$($x rd --threads "$TH" --speed "$SP" $y) && echo "$n $b $r" >> $R || bad=1
      for qp in 22 27 32 37; do
        r=$($x rd --threads "$TH" --speed "$SP" --qp $qp $y) && echo "$n $b $qp $r" >> $Q || bad=1
      done
    done
  done
  # streams.sha256: per photo and speed, the sha256 of the stream of `hevc-encx rd` (this build,
  # picture 0, QP 19, TH threads). enc-bench.yml (photo-streams) fails on any difference between
  # x86_64 and arm64.
  : > "$REP/streams.sha256"
  for f in /photos/yuv/*.yuv; do
    [ -f "$f" ] || continue
    for s in slow default fast; do
      rm -f /tmp/rd.265
      ENCX_OUT=/tmp/rd.265 hevc-encx rd --threads "$TH" --speed $s --depth "$D" --yuv "$f" > /dev/null \
        && echo "$(basename "$f" .yuv) $s t$TH $(sha256sum < /tmp/rd.265 | cut -d" " -f1)" >> "$REP/streams.sha256" \
        || bad=1
    done
  done
  med() { sort -g | awk '{ a[NR] = $1 } END { if (NR) print (NR % 2) ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
  # sp <input|all> <build>: s/picture; ratio <input|all>; rd <input|all> <build> <column of encx rd>.
  sp() { awk -v n=$1 -v b=$2 '$3 == b && (n == "all" || $1 == n) { t[$2] += $4 } END { for (k in t) print t[k] }' $T | med; }
  ratio() { awk -v n=$1 'n == "all" || $1 == n { t[$2, $3] += $4 } END { for (k = 1; t[k, "this"] != ""; k++) if (t[k, "base"] > 0) print t[k, "this"] / t[k, "base"] }' $T | med; }
  rd() { awk -v n=$1 -v b=$2 -v c=$3 '$2 == b && (n == "all" || $1 == n) { s += $c; v = $c; k++ } END { if (k > 1) print s; else if (k) print v }' $R; }
  pct() { awk -v t="$1" -v b="$2" 'BEGIN { if (b > 0) printf "%+.2f%%", (t - b) * 100 / b }'; }
  # bd <input|all>: BD-rate this vs base from $Q (n b qp bytes psnr_y psnr_yuv j); empty when a
  # point is missing or the PSNR ranges do not overlap. Row all: the mean over the inputs.
  bd() {
    awk -v n=$1 '
      n == "all" || $1 == n { k = $1 SUBSEP $2; c[k]++; x[k, c[k]] = $6; y[k, c[k]] = log($4) / log(10); seen[$1] }
      # f(k, t): the cubic through the 4 points of k (Lagrange) at PSNR t.
      function f(k, t,  i, j, p, s) {
        for (i = 1; i <= 4; i++) {
          p = y[k, i]
          for (j = 1; j <= 4; j++) if (j != i) p *= (t - x[k, j]) / (x[k, i] - x[k, j])
          s += p
        }
        return s
      }
      # fit(k): 1 when the 4 PSNRs of k are distinct; sets L and H to their min and max.
      function fit(k,  i, j) {
        L = H = x[k, 1]
        for (i = 1; i <= 4; i++) {
          if (x[k, i] < L) L = x[k, i]
          if (x[k, i] > H) H = x[k, i]
          for (j = 1; j < i; j++) if (x[k, i] == x[k, j]) return 0
        }
        return 1
      }
      # rate(i): Simpson over [lo, hi] (exact for a cubic); d = mean log10 bytes this - base.
      function rate(i,  a, b, lo, hi, m, d) {
        a = i SUBSEP "this"; b = i SUBSEP "base"
        if (c[a] != 4 || c[b] != 4 || !fit(a)) return ""
        lo = L; hi = H
        if (!fit(b)) return ""
        if (L > lo) lo = L
        if (H < hi) hi = H
        if (hi <= lo) return ""
        m = (lo + hi) / 2
        d = (f(a, lo) + 4 * f(a, m) + f(a, hi) - f(b, lo) - 4 * f(b, m) - f(b, hi)) / 6
        return (exp(d * log(10)) - 1) * 100
      }
      END {
        for (i in seen) if ((v = rate(i)) != "") { s += v; m++ }
        if (m) printf "%+.2f%%", s / m
      }
    ' $Q
  }
  {
    echo "## hevc-rs encoder: seconds per 1080p picture (lower is better), bytes and PSNR"; echo
    cpu=$(lscpu 2> /dev/null | sed -n 's/^Model name: *//p' | head -n1)
    echo "CPU: ${cpu:-unknown}."; echo
    echo "$(nproc) CPUs, $TH thread(s), speed $SP, QP 19. s/picture: 8 $D-bit 1920x1080 pictures per input, median of $reps runs; ratio this / base: median of the per-run ratios. Bytes and PSNR (dB, YUV weighted 6:1:1): picture 0, \`encx rd\`. J change: this vs base at QP 19, J = SSE * 256 + lambda_q8 * 8 * bytes (SSE of Y, Cb and Cr). BD-rate: bytes of this vs base at equal PSNR-YUV over QP 22, 27, 32 and 37 (Bjontegaard, cubic fit). Row all: sum over the inputs; BD-rate: mean over the inputs. No gate."; echo
    echo "| input | s/picture base | s/picture this | ratio | bytes base | bytes this | bytes change | PSNR-Y base | PSNR-Y this | PSNR-YUV base | PSNR-YUV this | J change | BD-rate |"
    echo "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    for n in $ins all; do
      bb=$(rd $n base 3) bt=$(rd $n this 3) q=
      [ $n = all ] || q="$(rd $n base 4) | $(rd $n this 4) | $(rd $n base 5) | $(rd $n this 5)"
      [ $n = all ] && q=" | | |"
      j=$(pct "$(rd $n this 6)" "$(rd $n base 6)")
      echo "| $n | $(sp $n base) | $(sp $n this) | $(ratio $n) | $bb | $bt | $(pct "$bt" "$bb") | $q | $j | $(bd $n) |"
    done
  } > "$REP/summary.md"
  cp $T "$REP/enc.tsv"; cp $R "$REP/enc-rd.tsv"; cp $Q "$REP/enc-qp.tsv"; [ -s $T ] || bad=1
  exit $bad
fi
REP=$1 reps=${REPS:-3} W=/work NP=$(nproc) TH=${BENCH_THREADS:-1}
rm -rf $W; mkdir -p "$REP" $W/in $W/prefix $W/probe
find /data/x -type f \( -iname '*.bit' -o -iname '*.bin' -o -iname '*.hevc' -o -iname '*.265' \) | sort |
while IFS= read -r f; do
  rel=$(printf '%s' "${f#/data/x/}" | sed 's#/#__#g')
  e=$(printf '%s' "${rel##*.}" | tr 'A-Z' 'a-z')
  cp "$f" "$W/in/${rel%.*}.$e"
done
bad=0
hevc-oracle prefix $W/in $W/prefix || bad=1
hevc-oracle probe $W/prefix $W/probe || bad=1

# The v4 binaries need AVX-512 (some hosted runners are AMD EPYC without it): without it they are
# not run and their columns are 0.
V4=0
grep -q avx512bw /proc/cpuinfo && V4=1
bestv4() { if [ "$V4" = 1 ]; then best "$@"; else echo 0; fi; }

# A/B mode (bench.yml input `base`): hevc-bench-base and hevc-heic-base, the default build of the
# base source, are timed at BENCH_THREADS threads (default 1) right after the same build of this source, so both run on
# the same host and the same warm files; their column is 0 otherwise. The head runs first, which
# gives a small bias against it.
AB=0
command -v hevc-bench-base > /dev/null 2>&1 && AB=1
bestab() { if [ "$AB" = 1 ]; then best "$@"; else echo 0; fi; }

# best <cmd...>: the shortest wall time in ns of REPS runs; fails when a run fails.
best() {
  b= i=0
  while [ $i -lt "$reps" ]; do
    s=$(date +%s%N)
    "$@" > /dev/null 2>&1 || return 1
    t=$(($(date +%s%N) - s))
    if [ -z "$b" ] || [ "$t" -lt "$b" ]; then b=$t; fi
    i=$((i + 1))
  done
  echo "$b"
}

# class <probe-file>: main, main10 or rext.
class() {
  set -- $(cat "$1" 2>/dev/null) x x x x x
  case "$3:$4" in
    420:8) echo main ;;
    420:10) echo main10 ;;
    *) echo rext ;;
  esac
}

# A/B mode: an input that only one of the two builds decodes fails the job, since the loops below
# skip an input when any tool fails on it.
agree() {
  [ "$2" = "$3" ] || { echo "one build only: $1 ($4: this $2, base $3)" >> $W/skipped; bad=1; }
}

# One line per stream: name class bytes, then the times in ns:
#  4 dec265-1t 5 ffmpeg-1t 6 hevc-1t 7 hevc-v4-1t 8 hevc-scalar-1t 9 hevc-avx2-1t
#  10 dec265-nt 11 ffmpeg-nt 12 hevc-nt 13 hevc-v4-nt 14 hevc-base 15 hevc, both at TH threads (A/B mode,
#  else 0; TH = BENCH_THREADS, default 1)
: > $W/all.tsv; : > $W/skipped
for p in $W/prefix/*.bit; do
  [ -f "$p" ] || continue
  b=${p##*/}; s=${b%.bit}
  if [ "$AB" = 1 ]; then
    hevc-bench --threads 1 "$p" > /dev/null 2>&1; x=$?
    hevc-bench-base --threads 1 "$p" > /dev/null 2>&1; y=$?
    agree "$s" $x $y "exit code"
  fi
  if c1=$(best dec265 -q -t1 "$p") \
    && f1=$(best ffmpeg -v error -nostdin -threads 1 -i "$p" -f null -) \
    && r1=$(best hevc-bench --threads 1 "$p") \
    && h1=$(bestab hevc-bench --threads "$TH" "$p") \
    && b1=$(bestab hevc-bench-base --threads "$TH" "$p") \
    && v1=$(bestv4 hevc-bench-v4 --threads 1 "$p") \
    && s1=$(HEVC_SIMD=scalar best hevc-bench --threads 1 "$p") \
    && a1=$(HEVC_SIMD=avx2 best hevc-bench --threads 1 "$p") \
    && cn=$(best dec265 -q -t"$NP" "$p") \
    && fn=$(best ffmpeg -v error -nostdin -i "$p" -f null -) \
    && rn=$(best hevc-bench "$p") \
    && vn=$(bestv4 hevc-bench-v4 "$p"); then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$s" "$(class "$W/probe/$s.probe")" \
      "$(wc -c < "$p")" "$c1" "$f1" "$r1" "$v1" "$s1" "$a1" "$cn" "$fn" "$rn" "$vn" "$b1" "$h1" >> $W/all.tsv
  else
    echo "$s" >> $W/skipped
  fi
done

# HEIC: one directory per file, so each process decodes one image. Columns as above, with
# heic-oracle (libheif) in the dec265 place and no ffmpeg (0).
: > $W/heic.tsv
if [ -f /heic.list ]; then
  export HEIC_BENCH=1  # decode only: no .yuv writes, no cross-check (examples/heic.rs, heic_oracle.c)
  i=0
  while IFS= read -r f; do
    i=$((i + 1)); d=$W/h/$i; mkdir -p $d/in
    cp "/heic/x/${f#./}" $d/in/
    n=$(printf '%s' "${f#./}" | sed 's#/#__#g')
    if [ "$AB" = 1 ]; then
      hevc-heic $d/in $d/ra > /dev/null 2>&1; x=$(ls $d/ra 2>/dev/null | grep -c '\.info$')
      hevc-heic-base $d/in $d/rb > /dev/null 2>&1; y=$(ls $d/rb 2>/dev/null | grep -c '\.info$')
      agree "heic:$n" $x $y "images decoded"
    fi
    if c1=$(HEIC_THREADS=1 best heic-oracle $d/in $d/o) && ls $d/o | grep -q '\.info$' \
      && r1=$(HEIC_THREADS=1 best hevc-heic $d/in $d/r) && ls $d/r | grep -q '\.info$' \
      && h1=$(HEIC_THREADS=$TH bestab hevc-heic $d/in $d/r) \
      && b1=$(HEIC_THREADS=$TH bestab hevc-heic-base $d/in $d/r) \
      && v1=$(HEIC_THREADS=1 bestv4 hevc-heic-v4 $d/in $d/r) \
      && s1=$(HEVC_SIMD=scalar HEIC_THREADS=1 best hevc-heic $d/in $d/r) \
      && a1=$(HEVC_SIMD=avx2 HEIC_THREADS=1 best hevc-heic $d/in $d/r) \
      && cn=$(best heic-oracle $d/in $d/o) \
      && rn=$(best hevc-heic $d/in $d/r) \
      && vn=$(bestv4 hevc-heic-v4 $d/in $d/r); then
      printf '%s\theic\t%s\t%s\t0\t%s\t%s\t%s\t%s\t%s\t0\t%s\t%s\t%s\t%s\n' "$n" "$(wc -c < "/heic/x/${f#./}")" \
        "$c1" "$r1" "$v1" "$s1" "$a1" "$cn" "$rn" "$vn" "$b1" "$h1" >> $W/heic.tsv
    else
      echo "heic:$n" >> $W/skipped
    fi
    rm -rf $d
  done < /heic.list
fi

# A/B mode, 1-thread cell: instructions of the same two builds under callgrind on a fixed subset of
# the inputs that were timed above (every 10th stream, every 4th HEIC file). Almost free of runner
# noise, so it shows whether a change adds work. valgrind hides AVX-512, so an x86_64 host runs the
# avx2 tier here. A run that fails in either build fails the job.
#  ic.tsv: class input base this; fn.tsv: class build instructions function (self)
: > $W/ic.tsv; : > $W/fn.tsv
# icount <class> <build> <cmd...>: prints the instruction count and adds the functions to fn.new.
icount() {
  k=$1 v=$2; shift 2
  rm -rf $W/h/ic/r $W/cg
  valgrind --tool=callgrind --callgrind-out-file=$W/cg "$@" > /dev/null 2>&1 || return 1
  # examples/heic exits 0 after a decode error; only a decoded image has an .info file.
  [ "$k" != heic ] || ls $W/h/ic/r | grep -q '\.info$' || return 1
  callgrind_annotate --threshold=99.9 $W/cg 2>/dev/null | awk -v k="$k" -v v="$v" '
    /PROGRAM TOTALS/ { next }
    /^ *[0-9][0-9,]* +\( *[0-9.]+%\)/ {
      c = $1; gsub(/,/, "", c); sub(/^ *[0-9,]+ +\( *[0-9.]+%\) +/, ""); sub(/ \[[^]]*\]$/, "")
      sub(/^[^:]*:/, ""); print k "\t" v "\t" c "\t" $0 }' | sed -E 's/::h[0-9a-f]{16}$//' >> $W/fn.new
  awk '/^(summary|totals):/ { n = $2 } END { if (n > 0) print n; else exit 1 }' $W/cg
}
# icpair <class> <input> <tool> <args...>: counts this build and the base build (<tool>-base).
icpair() {
  c=$1 in=$2 tool=$3; shift 3
  : > $W/fn.new
  if h=$(icount "$c" this "$tool" "$@") && b=$(icount "$c" base "$tool-base" "$@") \
    && [ "$(cut -f2 $W/fn.new | sort -u | wc -l)" -eq 2 ]; then
    printf '%s\t%s\t%s\t%s\n' "$c" "$in" "$b" "$h" >> $W/ic.tsv
    cat $W/fn.new >> $W/fn.tsv
  else
    echo "instruction count: $in" >> $W/skipped; bad=1
  fi
}
if [ "$AB" = 1 ] && [ "$TH" = 1 ]; then
  for s in $(awk -F'\t' 'NR % 10 == 1 { print $1 }' $W/all.tsv); do
    icpair stream "$s" hevc-bench --threads 1 "$W/prefix/$s.bit"
  done
  grep -q '^stream' $W/ic.tsv || bad=1
  if [ -f /heic.list ]; then
    export HEIC_THREADS=1
    awk -F'\t' 'NR % 4 == 1 { print $1 }' $W/heic.tsv > $W/heic.sub
    while IFS= read -r f; do
      n=$(printf '%s' "${f#./}" | sed 's#/#__#g')
      grep -qxF -e "$n" $W/heic.sub || continue
      d=$W/h/ic; rm -rf $d; mkdir -p $d/in; cp "/heic/x/${f#./}" $d/in/
      icpair heic "$n" hevc-heic $d/in $d/r
    done < /heic.list
    unset HEIC_THREADS
    grep -q '^heic' $W/ic.tsv || bad=1
  fi
fi

files=$(cat $W/all.tsv $W/heic.tsv | wc -l)
[ "$files" -gt 0 ] || bad=1
{
  echo "## hevc-rs vs libde265, ffmpeg and libheif: decode time, ms (lower is better)"; echo
  echo "Best of $reps runs, $NP CPUs, SIMD tier of the host: $(hevc-bench --tier). Information only, no gate."
  echo "$(wc -l < $W/skipped) inputs skipped (a tool failed or gave no picture)."
  [ "$V4" = 1 ] || echo "v4: not run, the host has no AVX-512"
  echo
  echo "### Totals per class"; echo
  echo "Reference: dec265 for main/main10/rext, libheif (with libde265) for heic. v4: hevc-rs built"
  echo "with -C target-cpu=x86-64-v4 and the false-deps features. Ratio: hevc-rs / reference."; echo
  echo "| class | n | ref 1t | ffmpeg 1t | hevc 1t | v4 1t | scalar 1t | avx2 1t | ratio 1t | ratio v4 1t | ref nt | ffmpeg nt | hevc nt | v4 nt | ratio nt | ratio v4 nt |"
  echo "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
  cat $W/all.tsv $W/heic.tsv | awk -F'\t' '
    function row(k) {
      printf "| %s | %d | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.2f | %.2f | %.1f | %.1f | %.1f | %.1f | %.2f | %.2f |\n",
        k, N[k], T[k,4]/1e6, T[k,5]/1e6, T[k,6]/1e6, T[k,7]/1e6, T[k,8]/1e6, T[k,9]/1e6,
        T[k,6]/T[k,4], T[k,7]/T[k,4], T[k,10]/1e6, T[k,11]/1e6, T[k,12]/1e6, T[k,13]/1e6,
        T[k,12]/T[k,10], T[k,13]/T[k,10]
    }
    { N[$2]++; for (i = 4; i <= 13; i++) T[$2,i] += $i
      if ($2 != "heic") { N["all"]++; for (i = 4; i <= 13; i++) T["all",i] += $i } }
    END { split("main main10 rext all heic", K, " ")
      for (j = 1; j <= 5; j++) if (N[K[j]] > 0) row(K[j]) }'
  if [ "$AB" = 1 ]; then
    echo; echo "### A/B: base build vs this build (default build and tier, $TH thread(s), same host)"; echo
    echo "Change: (this - base) / base. Faster: inputs where this build took less time."; echo
    echo "| class | n | base ${TH}t | this ${TH}t | change | faster |"
    echo "|---|---|---|---|---|---|"
    cat $W/all.tsv $W/heic.tsv | awk -F'\t' '
      function row(k) {
        printf "| %s | %d | %.1f | %.1f | %+.2f%% | %d |\n", k, N[k], B[k]/1e6, H[k]/1e6,
          (B[k] > 0 ? 100 * (H[k] - B[k]) / B[k] : 0), F[k]
      }
      function add(k) { N[k]++; B[k] += $14; H[k] += $15; if ($15 < $14) F[k]++ }
      { add($2); if ($2 != "heic") add("all") }
      END { split("main main10 rext all heic", K, " ")
        for (j = 1; j <= 5; j++) if (N[K[j]] > 0) row(K[j]) }'
  fi
  if [ "$AB" = 1 ]; then
    sb=$(wc -c < "$(command -v hevc-bench-base)"); sh=$(wc -c < "$(command -v hevc-bench)")
    echo; echo "Size of the decoder binary (examples/bench, release): base $sb bytes, this $sh bytes."
  fi
  if [ -s $W/ic.tsv ]; then
    echo; echo "### A/B: instructions, base build vs this build (callgrind, 1 thread, fixed subset)"; echo
    echo "| class | n | base M | this M | change | largest change of one input |"
    echo "|---|---|---|---|---|---|"
    awk -F'\t' '
      { N[$1]++; B[$1] += $3; H[$1] += $4; c = 100 * ($4 - $3) / $3; a = c < 0 ? -c : c
        if (a >= A[$1]) { A[$1] = a; M[$1] = c } }
      END { for (k in N) printf "| %s | %d | %.1f | %.1f | %+.3f%% | %+.3f%% |\n",
        k, N[k], B[k]/1e6, H[k]/1e6, 100 * (H[k] - B[k]) / B[k], M[k] }' $W/ic.tsv
    for k in stream heic; do
      echo; echo "Self instructions per function, $k, largest differences (base M, this M, difference in % of the base total):"; echo
      echo '```'
      awk -F'\t' -v k=$k '$1 == k { if ($2 == "base") { B[$4] += $3; T += $3 } else H[$4] += $3; S[$4] = 1 }
        END { if (T > 0) for (f in S) { d = H[f] - B[f]
          printf "%.0f\t%10.2f %10.2f %+8.3f%%  %s\n", (d < 0 ? -d : d), B[f]/1e6, H[f]/1e6, 100 * d / T, f } }' \
        $W/fn.tsv | sort -rn | head -n 25 | cut -f2- | cut -c1-200
      echo '```'
    done
  fi
  echo; echo "### Per input (1 thread; ms)"; echo
  echo "| input | class | bytes | ref | ffmpeg | hevc | v4 | scalar | avx2 | hevc / ref |"
  echo "|---|---|---|---|---|---|---|---|---|---|"
  cat $W/all.tsv $W/heic.tsv | awk -F'\t' '{ printf "| %s | %s | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n",
    $1, $2, $3, $4/1e6, $5/1e6, $6/1e6, $7/1e6, $8/1e6, $9/1e6, $6/$4 }'
  if [ -s $W/skipped ]; then echo; echo "Skipped:"; echo; sed 's/^/- /' $W/skipped; fi
} > "$REP/summary.md"
cp $W/all.tsv "$REP/all.tsv"; cp $W/heic.tsv "$REP/heic.tsv"
rm -rf $W
exit $bad
