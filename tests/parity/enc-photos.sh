#!/bin/sh
# enc-photos.sh fetch <list> <dir>: download every photograph of <list> (enc-photos.txt) into
# <dir>/png/ (3 tries for a failed download or a wrong sha256, then fail) and convert it with
# ffmpeg to one 1920x1080 8-bit 4:2:0 picture, <dir>/yuv/<name without .png>.yuv: scaled to cover
# 1920x1080 keeping the aspect ratio, then centre-cropped. Then the check below.
# enc-photos.sh check <list> <dir>: every PNG matches its sha256, every picture has 1920*1080*3/2 =
# 3110400 bytes (its sha256 is printed: the ffmpeg of x86_64 and of aarch64 convert a photo to
# slightly different pictures, so compare bytes and PSNR within one bench cell, base against
# this, not across architectures), and there is one picture per list
# line; fails otherwise. Needs sh and coreutils.
set -eu
export LC_ALL=C
[ $# -eq 3 ] || { echo "usage: enc-photos.sh fetch|check <list> <dir>" >&2; exit 2; }
mode=$1 list=$2 dir=$3
ua='hevc-rs-ci/1.0 (+https://github.com/dobbo-ca/hevc-rs; test corpus fetch)'
lines() { grep -v -e '^#' -e '^ *$' "$list"; }
if [ "$mode" = fetch ]; then
  mkdir -p "$dir/png" "$dir/yuv"
  lines | while read -r kind sum url name _; do
    [ "$kind" = sha256 ] || { echo "$name: unknown sum $kind" >&2; exit 1; }
    f=$dir/png/$(basename "$name") try=0
    until curl -fsSL --retry 3 --limit-rate 20M -A "$ua" -o "$f" "$url" \
        && echo "$sum  $f" | sha256sum -c --quiet -; do
      try=$((try + 1))
      [ $try -lt 3 ] || { echo "$name: no file with sha256 $sum after $try tries" >&2; exit 1; }
      sleep 10
    done
    ffmpeg -nostdin -v error -y -i "$f" \
      -vf 'scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080' \
      -pix_fmt yuv420p -frames:v 1 -f rawvideo "$dir/yuv/$(basename "$name" .png).yuv"
    echo "$name: $(stat -c %s "$f") bytes, converted"
  done
elif [ "$mode" != check ]; then
  echo "usage: enc-photos.sh fetch|check <list> <dir>" >&2; exit 2
fi
lines | {
  n=0
  while read -r kind sum url name _; do
    f=$dir/png/$(basename "$name") y=$dir/yuv/$(basename "$name" .png).yuv
    echo "$sum  $f" | sha256sum -c --quiet - || { echo "$f: sha256 mismatch" >&2; exit 1; }
    [ "$(stat -c %s "$y")" = 3110400 ] || { echo "$y: not 3110400 bytes" >&2; exit 1; }
    echo "$(basename "$y"): sha256 $(sha256sum "$y" | cut -d" " -f1)"
    n=$((n + 1))
  done
  got=$(find "$dir/yuv" -name '*.yuv' | wc -l)
  [ "$got" -eq "$n" ] || { echo "$dir/yuv: $got pictures, want $n" >&2; exit 1; }
  echo "photos: $n pictures checked in $dir"
}
