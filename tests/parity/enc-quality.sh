#!/bin/sh
# Intra quality of the encoder (docs/encoder.md section 10). Gate: p5 >= 80 at the default quality.
# enc-quality.sh fetch <list> <dir>: download every photograph of <list> (enc-corpus.txt) into <dir>
# (3 tries for a failed download or a wrong sha256, then fail).
# enc-quality.sh check <list> <dir>: every line has a CC0-1.0 or public-domain licence and a source
# page, and every file is there and matches its sha256; fails otherwise.
# enc-quality.sh run <list> <dir> <report-dir> [<i>/<n>]: `check`, then the central 512x512 of every photograph,
# as BT.709 limited range 4:2:0 at 8 and at 10 bit, is encoded by hevc-encx at each quality of SWEEP
# and at the default, and by x265 (libx265 of ffmpeg, preset medium, all intra) at each CRF of CRFS;
# ffmpeg decodes each stream to 16-bit RGB and ssimulacra2 scores it against the RGB source. `source`
# is the 4:2:0 picture itself, not coded: the ceiling of the scores. Writes summary.md and results.txt
# (<encoder> <bit depth> <quality or CRF> <photograph> <bytes> <score>). Fails when a conversion, an
# encode, a decode or a score fails, or when p5 of ours at the default quality is below 80 at 8 or at
# 10 bit. p5 is the nearest rank: the ceil(n / 20)-th lowest.
# With <i>/<n> (CI), only every nth photograph, from the ith, and only results.txt is written.
# enc-quality.sh report <list> <report-dir>: summary.md and the gate from <report-dir>/results.txt, the
# results.txt of every part, concatenated; fails when a result of a photograph of <list> is missing.
# CI only (.github/ci/Dockerfile, enc-quality).
set -eu
export LC_ALL=C
SWEEP="65 70 75 80 85 88 90 92 95" CRFS="10 14 18 22 26 30 34" N=512 W=/work
FLAGS=bicubic+accurate_rnd+bitexact+full_chroma_int+full_chroma_inp
ua='hevc-rs-ci/1.0 (+https://github.com/dobbo-ca/hevc-rs; test corpus fetch)'
ff() { ffmpeg -nostdin -v error -y "$@"; }

# One job of `run`: prints its result line or a FAIL line, and always exits 0, so xargs goes on.
if [ "${1:-}" = job ]; then
  enc=$2 bd=$3 q=$4 n=$5 o=$W/$2.$3.$4.$5
  fail() { echo "FAIL $enc $bd $q $n: $*" | tr '\n' ' '; echo; exit 0; }
  # Any message is a failure: ffmpeg conceals a broken stream and still exits 0.
  quiet() { err=$("$@" 2>&1) && [ -z "$err" ] || fail "$err"; }
  if [ "$enc" = prep ]; then # <bits per sample of the PNG> <png>
    rgb=rgb24; [ "$bd" = 8 ] || rgb=rgb48be
    quiet ff -i "$q" -vf "crop=$N:$N,format=$rgb" -frames:v 1 -update 1 -c:v ppm "$W/$n.ref.ppm"
    for pf in yuv420p yuv420p10le; do
      quiet ff -i "$W/$n.ref.ppm" -vf "scale=out_color_matrix=bt709:out_range=limited:flags=$FLAGS,format=$pf" \
        -f rawvideo "$W/$n.$pf"
    done
    exit 0
  fi
  pf=yuv420p; [ "$bd" = 8 ] || pf=yuv420p10le
  raw="-f rawvideo -pixel_format $pf -video_size ${N}x$N" in=
  case $enc in
    source) cp "$W/$n.$pf" "$o.265"; in=$raw ;;
    ours) quiet hevc-encx encode $N $N "$bd" "$q" "$W/$n.$pf" "$o.265" ;;
    x265) quiet ff $raw -i "$W/$n.$pf" -c:v libx265 -preset medium -crf "$q" \
      -x265-params keyint=1:info=0:pools=none:frame-threads=1:log-level=error -f hevc "$o.265" ;;
  esac
  quiet ff $in -i "$o.265" -vf "scale=in_color_matrix=bt709:in_range=limited:flags=$FLAGS,format=rgb48be" \
    -frames:v 1 -update 1 -c:v ppm "$o.ppm"
  s=$(ssimulacra2 "$W/$n.ref.ppm" "$o.ppm" 2>/dev/null) || fail "ssimulacra2"
  case $s in '' | *[!0-9.-]*) fail "ssimulacra2: '$s'" ;; esac
  echo "$enc $bd $q $n $(stat -c %s "$o.265") $s"
  rm -f "$o.265" "$o.ppm"
  exit 0
fi

usage() { echo "usage: enc-quality.sh fetch|check <list> <dir> | run <list> <dir> <report-dir> [<i>/<n>] | report <list> <report-dir>" >&2; exit 2; }
[ $# -ge 3 ] || usage
mode=$1 list=$2 dir=$3
lines() { grep -v -e '^#' -e '^ *$' "$list"; }
# job_lines: the job lines of every photograph named on stdin (the lines of the list).
job_lines() {
  while read -r _ _ _ name _; do
    n=$(basename "$name" .png)
    for bd in 8 10; do
      echo "source $bd - $n"
      for q in $SWEEP default; do echo "ours $bd $q $n"; done
      for q in $CRFS; do echo "x265 $bd $q $n"; done
    done
  done
}
case $mode in
  fetch)
    lines | while read -r _ sum url name _; do
      f=$dir/$name try=0
      mkdir -p "$(dirname "$f")"
      until curl -fsSL --retry 3 --limit-rate 20M -A "$ua" -o "$f" "$url" \
          && echo "$sum  $f" | sha256sum -c --quiet -; do
        try=$((try + 1))
        [ $try -lt 3 ] || { echo "$name: no file with sha256 $sum after $try tries" >&2; exit 1; }
        sleep 10
      done
      echo "$name: $(stat -c %s "$f") bytes"
    done
    exit 0 ;;
  check | run) ;;
  report) ;;
  *) usage ;;
esac
if [ "$mode" != report ]; then
  lines | while read -r kind sum _ name lic page; do
    case "$kind $lic $page" in
      "sha256 CC0-1.0 https://"* | "sha256 public-domain https://"*) ;;
      *) echo "$name: not sha256 with a CC0-1.0 or public-domain licence and its page" >&2; exit 1 ;;
    esac
    echo "$sum  $dir/$name" | sha256sum -c --quiet - || { echo "$name: missing or wrong sha256" >&2; exit 1; }
  done
  count=$(lines | wc -l)
  echo "photographs: $count checked in $dir"
  [ "$mode" = run ] || exit 0

  [ $# -ge 4 ] || usage
  REP=$4 part=${5:-0/1}
  rm -rf $W; mkdir -p $W "$REP"
  lines | awk -v i="${part%/*}" -v n="${part#*/}" '(NR - 1) % n == i' > $W/list
  while read -r _ _ _ name _; do
    n=$(basename "$name" .png) d=${name#enc/}
    echo "prep ${d%%/*} $dir/$name $n" >> $W/prep
  done < $W/list
  job_lines < $W/list > $W/jobs
  for j in prep jobs; do xargs -P "$(nproc)" -L 1 sh "$0" job < $W/$j || true; done >"$REP/results.txt"
  if [ -n "${5:-}" ]; then
    grep '^FAIL' "$REP/results.txt" && exit 1
    [ "$(wc -l < "$REP/results.txt")" -eq "$(wc -l < $W/jobs)" ]
    exit
  fi
else
  # On the runner, where /work is not writable.
  REP=$dir count=$(lines | wc -l) W=$(mktemp -d)
  lines | job_lines > $W/jobs
fi
grep '^FAIL' "$REP/results.txt" > $W/failed || true
grep -v '^FAIL' "$REP/results.txt" > $W/ok || true
# One result for every job of every photograph of the list, and no other.
sort $W/jobs > $W/want
awk '{ print $1, $2, $3, $4 }' $W/ok | sort | cmp -s - $W/want \
  || echo "FAIL $(wc -l < $W/ok) results, want $(wc -l < $W/jobs)" >> $W/failed

# Per encoder, bit depth and setting: photographs, all bytes, mean, p5, min.
sort -k1,1 -k2,2n -k3,3n -k6,6g $W/ok | awk '
function flush() { if (n) printf "%s %d %d %.2f %.2f %.2f\n", key, n, b, s / n, v[int((n * 5 + 99) / 100)], v[1]; n = b = s = 0 }
{ k = $1 " " $2 " " $3; if (k != key) { flush(); key = k } v[++n] = $6; b += $5; s += $6 }
END { flush() }' > $W/stats
# The gate; no result at a bit depth fails too.
awk '$1 == "ours" && $3 == "default" { p[$2] = $7 }
  END { for (d = 8; d <= 10; d += 2) if (p[d] + 0 < 80) printf "FAIL ours %d bit default: p5 \"%s\", want at least 80\n", d, p[d] }' \
  $W/stats >> $W/failed

# Our bytes over x265 bytes at the same score, per photograph: the bytes of x265 interpolated between
# its two CRFs whose scores are nearest below and above ours; then the median per setting.
awk '
$1 == "x265" { k = $2 " " $4; m = ++c[k]; xs[k, m] = $6 + 0; xb[k, m] = $5 }
$1 == "ours" { o[++t] = $0 }
END {
  for (j = 1; j <= t; j++) {
    split(o[j], p, " "); k = p[2] " " p[4]; s = p[6] + 0; lo = hi = 0
    for (i = 1; i <= c[k]; i++) {
      if (xs[k, i] <= s && (!lo || xs[k, i] > xs[k, lo])) lo = i
      if (xs[k, i] >= s && (!hi || xs[k, i] < xs[k, hi])) hi = i
    }
    if (!lo || !hi) continue
    x = xb[k, lo]
    if (xs[k, hi] > xs[k, lo]) x += (xb[k, hi] - xb[k, lo]) * (s - xs[k, lo]) / (xs[k, hi] - xs[k, lo])
    print p[2], p[3], p[5] / x
  }
}' $W/ok | sort -k1,1n -k2,2 -k3,3g | awk '
function flush() { if (n) printf "%s %.3f %d\n", key, v[int((n + 1) / 2)], n; n = 0 }
{ k = $1 " " $2; if (k != key) { flush(); key = k } v[++n] = $3 }
END { flush() }' > $W/ratio

{
  echo "## Encoder quality, intra (gate: p5 >= 80 at the default quality)"; echo
  echo "$count photographs, the central ${N}x$N of each, 4:2:0, every one at 8 and at 10 bit. SSIMULACRA2 of the ffmpeg decode"
  echo "against the RGB source; bytes: all photographs. \`not coded\`: the 4:2:0 picture itself. Last column: median over"
  echo "the photographs whose score lies within those of the x265 sweep (their number)."
  if [ -s $W/failed ]; then echo; echo "$(wc -l < $W/failed) failures:"; echo; head -n 20 $W/failed | sed 's/^/- /'; fi
  echo; echo "Lowest swept quality with p5 >= 80:"; echo
  awk '$1 == "ours" && $3 != "default" { if (!($2 in q)) q[$2] = "none"; if ($7 + 0 >= 80 && (q[$2] == "none" || $3 + 0 < q[$2])) q[$2] = $3 + 0 }
    END { for (d = 8; d <= 10; d += 2) printf "- %d bit: %s\n", d, (d in q) ? q[d] : "no result" }' $W/stats
  echo
  echo "| bit depth | quality | n | bytes | mean | p5 | min | ours / x265 bytes at the same score |"
  echo "|---|---|---|---|---|---|---|---|"
  awk 'FILENAME == ARGV[1] { r[$1 " " $2] = $3 " (" $4 ")"; next }
    $1 == "source" { src[$2] = sprintf("| %s | not coded | %s | - | %s | %s | %s | - |\n", $2, $4, $6, $7, $8) }
    $1 == "ours" { k = $2 " " $3; l[$2] = l[$2] sprintf("| %s | %s | %s | %s | %s | %s | %s | %s |\n", $2, $3, $4, $5, $6, $7, $8, (k in r) ? r[k] : "-") }
    END { printf "%s%s%s%s", src[8], l[8], src[10], l[10] }' $W/ratio $W/stats
  echo; echo "x265, preset medium, all intra (information only):"; echo
  echo "| bit depth | CRF | n | bytes | mean | p5 | min |"
  echo "|---|---|---|---|---|---|---|"
  awk '$1 == "x265" { printf "| %s | %s | %s | %s | %s | %s | %s |\n", $2, $3, $4, $5, $6, $7, $8 }' $W/stats
} > "$REP/summary.md"
cat "$REP/summary.md"
[ ! -s $W/failed ]
