#!/bin/sh
# enc-oracle.sh <report-dir> [<i>/<n>]: hevc-encx oracle writes the synthetic streams and the encoder's
# pictures; dec265 and ffmpeg decode each stream, and both outputs must equal the encoder's
# pictures byte for byte. Fails on any difference, decoder failure or wrong .yuv size. With <i>/<n>
# only that part of the streams (encx oracle). <report-dir>/streams.txt names the streams that ran;
# ci.yml (enc-oracle-total) checks that the parts ran every stream exactly once. Names with -10b- are 10 bit (yuv420p10le, 2 bytes per sample), names with
# -inter- have 17 pictures (P and B pictures too), the others 3.
# CI only (.github/ci/Dockerfile, enc-oracle).
set -u
export LC_ALL=C
REP=$1 PART=${2:-} W=/work bad=0
rm -rf $W; mkdir -p "$REP" $W/s $W/d; : > $W/diff
hevc-encx oracle $W/s $PART || echo "hevc-encx oracle failed" >> $W/diff
n=0
for f in $W/s/*.265; do
  [ -f "$f" ] || continue
  s=${f##*/}; s=${s%.265}; n=$((n + 1)); echo "$s" >> "$REP/streams.txt"; d=${s##*-}; w=${d%x*}; h=${d#*x}
  case $s in *-10b-*) b=2 pf=yuv420p10le ;; *) b=1 pf=yuv420p ;; esac
  case $s in *-inter-*) p=17 ;; *) p=3 ;; esac
  want=$((p * b * (w * h + 2 * (w / 2) * (h / 2))))
  [ "$(wc -c < $W/s/$s.yuv)" -eq $want ] || echo "$s: encx .yuv is not $want bytes" >> $W/diff
  dec265 -q -o $W/d/$s.dec265.yuv "$f" > /dev/null 2>&1 || echo "$s: dec265 failed" >> $W/diff
  ffmpeg -nostdin -v error -flags unaligned -i "$f" -autoscale 0 -f rawvideo -fps_mode passthrough \
    -pix_fmt $pf $W/d/$s.ffmpeg.yuv > /dev/null 2>&1 || echo "$s: ffmpeg failed" >> $W/diff
  for t in dec265 ffmpeg; do
    cmp $W/s/$s.yuv $W/d/$s.$t.yuv > $W/c 2>&1 || echo "$s: $t: $(head -n1 $W/c)" >> $W/diff
  done
  echo "| $s | $(wc -c < "$f") |" >> $W/rows
done
[ -s $W/diff ] && bad=1
{ echo "## Encoder oracle: dec265 and ffmpeg vs the encoder's pictures"; echo
  echo "$n streams${PART:+ (part $PART)}, $(wc -l < $W/diff) failures."; echo
  echo "| stream | bytes |"; echo "|---|---|"; cat $W/rows 2>/dev/null
  [ $bad = 0 ] || { echo; echo "Failures:"; echo; sed 's/^/- /' $W/diff; }; } > "$REP/summary.md"
[ $bad = 0 ] || cp $W/s/*.265 "$REP/" 2>/dev/null
exit $bad
