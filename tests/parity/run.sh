#!/bin/sh
# Parity gates of hevc-rs (docs/design.md, "Oracles and parity"). CI only, called by
# .github/ci/Dockerfile; needs the oracle binaries on PATH.
#   run.sh full <report-dir> [<i>/<n>]
#                              the gates on the whole streams of /data/x + tests/data/fuzz-grown (one
#                              stream at a time), and G7 and G7t on /heic/x. With <i>/<n> (CI), one
#                              part of n: parts 0 to n-2 gate every (n-1)th stream, part n-1 is G7 and G7t
#   run.sh ref <out-dir>       hevc-oracle on the intra prefixes of the first 20 corpus streams and ARM_SET, and on the whole streams of INTER_SET, one thread
#   run.sh arm <ref-dir>       the aarch64 oracle (native arm64) on the same inputs vs <ref-dir>
# Binaries: hevc-oracle (examples/oracle), hevc-heic (examples/heic), dec265 (libde265),
# heic-oracle (libheif), ffmpeg, ffprobe, and for `arm` hevc-oracle-arm64. Exit status 0 only when every gate is an empty diff.
# PARITY_DECODE=1 turns the picture gates (dec265, ffmpeg, hash) on; otherwise they only report.
set -u
export LC_ALL=C
W=/work

# flat <dst> <root>: copy the files named on stdin (paths under <root>) to <dst>, names flattened
# (/ becomes __) and the extension lowercased.
flat() {
  while IFS= read -r f; do
    rel=$(printf '%s' "${f#"$2"/}" | sed 's#/#__#g')
    e=$(printf '%s' "${rel##*.}" | tr 'A-Z' 'a-z')
    [ -e "$1/${rel%.*}.$e" ] && echo "$f" >> $W/collide
    cp "$f" "$1/${rel%.*}.$e"
  done
}

# gather <dst>: every bitstream of /data/x, and the fuzz-grown files (no extension: .bit added).
gather() {
  mkdir -p "$1"
  find /data/x -type f \( -iname '*.bit' -o -iname '*.bin' -o -iname '*.hevc' -o -iname '*.265' \) | sort | flat "$1" /data/x
  if [ -d tests/data/fuzz-grown ]; then
    find tests/data/fuzz-grown -type f ! -name '.*' | sort | while IFS= read -r f; do
      cp "$f" "$1/fuzz-grown__${f##*/}.bit"
    done
  fi
}

count() { find "$1" -type f -name "$2" | wc -l; }

# norm <chroma>: the chroma token of the oracle or of ffprobe, as mono or 420.
norm() {
  case $(printf '%s' "$1" | tr 'A-Z' 'a-z') in
    mono | gray | 400 | 0) echo mono ;;
    420 | yuv420 | yuv420p | 1) echo 420 ;;
    *) echo "$1" ;;
  esac
}

# gate <label> <diff-file> [soft]: an empty diff passes. A soft gate only fails when
# PARITY_DECODE=1.
gate() {
  lines=$(wc -l < "$2")
  if [ "$lines" -eq 0 ]; then
    echo "| $1 | ok |" >> "$REP/summary.md"; rm -f "$2"
  else
    head -n 200 "$2" > "$2.t" && mv "$2.t" "$2"
    if [ "${3:-}" = soft ] && [ "${PARITY_DECODE:-0}" != 1 ]; then
      echo "| $1 | $lines diff lines, not gated (PARITY_DECODE=0) |" >> "$REP/summary.md"
    else
      echo "| $1 | FAIL, $lines diff lines |" >> "$REP/summary.md"; bad=1
    fi
  fi
}

run() { "$@" || { echo "FAILED: $*" >&2; bad=1; }; }

# subseq <hevc-rs.yuv> <hevc-rs.info> <oracle.yuv>: true when the oracle output is the hevc-rs
# output with some whole pictures left out (an oracle that drops pictures, e.g. ffmpeg at a size
# change). Prints "<matched>/<pictures>". Frame sizes come from the .info lines
# (poc W H chroma depthY depthC hash).
subseq() {
  sq_total=$(wc -c < "$3"); sq_o=0 sq_off=0 sq_m=0 sq_n=0
  while read -r _ fw fh fc dy dc _; do
    sq_n=$((sq_n + 1))
    by=1; [ "$dy" -gt 8 ] && by=2
    bc=1; [ "${dc:-8}" -gt 8 ] && bc=2
    sz=$((fw * fh * by))
    case $fc in 420) sz=$((sz + 2 * ((fw + 1) / 2) * ((fh + 1) / 2) * bc)) ;; esac
    if [ $sq_o -lt "$sq_total" ] && cmp -s -n "$sz" -i "$sq_off:$sq_o" "$1" "$3"; then
      sq_o=$((sq_o + sz)); sq_m=$((sq_m + 1))
    fi
    sq_off=$((sq_off + sz))
  done < "$2"
  echo "$sq_m/$sq_n"
  [ $sq_m -gt 0 ] && [ $sq_o -eq "$sq_total" ]
}

# g0 <stream> <hevc-rs.yuv> <hevc-rs.info> <md5-dir>: G0, the conformance package MD5. Sets g0r to
# none (no md5 file of the zip, or no 32-hex token in them), noout (tokens, but hevc-rs wrote no
# .yuv), whole (the MD5 of the whole .yuv is a token), pic (one md5 file lists the picture MD5s,
# in order, one per picture; sizes from the .info lines as in subseq) or mismatch. The tokens are every run of 32 hex digits, any
# case, of the files of <md5-dir> except *_bin.* (the MD5 of the bitstream, not of the output).
# Sets g0whole to the MD5 of the whole .yuv.
g0() {
  g0r=none g0whole=
  [ -d "$4" ] || return 0
  for g_f in "$4"/*; do
    [ -f "$g_f" ] || continue
    case $g_f in *_[bB][iI][nN].*) continue ;; esac
    cat "$g_f"; echo
  done | tr -c '0-9a-fA-F' '\n' | tr 'A-F' 'a-f' | grep -x '[0-9a-f]\{32\}' | sort -u > $W/g0tok
  [ -s $W/g0tok ] || return 0
  [ -f "$2" ] || { g0r=noout; return 0; }
  g0whole=$(md5sum < "$2" | cut -d' ' -f1)
  if grep -qxF "$g0whole" $W/g0tok; then g0r=whole; return 0; fi
  g_off=0; : > $W/g0pic
  while read -r _ g_w g_h g_c g_dy g_dc _; do
    g_by=1; [ "$g_dy" -gt 8 ] && g_by=2
    g_bc=1; [ "${g_dc:-8}" -gt 8 ] && g_bc=2
    g_sz=$((g_w * g_h * g_by))
    case $g_c in 420) g_sz=$((g_sz + 2 * ((g_w + 1) / 2) * ((g_h + 1) / 2) * g_bc)) ;; esac
    tail -c +$((g_off + 1)) "$2" | head -c "$g_sz" | md5sum | cut -d' ' -f1 >> $W/g0pic
    g_off=$((g_off + g_sz))
  done < "$3"
  g0r=mismatch
  [ -s $W/g0pic ] || return 0
  for g_f in "$4"/*; do
    [ -f "$g_f" ] || continue
    case $g_f in *_[bB][iI][nN].*) continue ;; esac
    { cat "$g_f"; echo; } | tr -c '0-9a-fA-F' '\n' | tr 'A-F' 'a-f' | grep -x '[0-9a-f]\{32\}' | cmp -s - $W/g0pic && { g0r=pic; return 0; }
  done
}

# cmp1 <fileA> <labelA> <fileB> <labelB> <diff-file> <name>: compare the .yuv files of one stream.
# A file with output on one side only is a diff line; neither is nothing. Sets `both` to 1 when
# both files exist.
cmp1() {
  both=0
  if [ -f "$1" ] && [ -f "$3" ]; then
    both=1
    cmp -s "$1" "$3" || echo "$6: yuv differs ($2 $(wc -c < "$1") bytes, $4 $(wc -c < "$3") bytes)" >> "$5"
  elif [ -f "$1" ]; then echo "$6: only $2 has output" >> "$5"
  elif [ -f "$3" ]; then echo "$6: only $4 has output" >> "$5"; fi
}

# normi <info-file>: "W H chroma depthY depthC alpha" of an HEIC .info, with depthC "-" when the
# image is monochrome (chroma 400).
normi() {
  [ -f "$1" ] || { echo missing; return; }
  read -r w h c dy dc a _ < "$1"
  [ "$c" = 400 ] && dc=-
  echo "$w $h $c $dy $dc $a"
}

# heic_part: the HEIC gate (G7). hevc-heic (examples/heic) and heic-oracle (libheif) decode every
# *.heic *.heif *.hif file of /heic/x; for every file both decode, .yuv, .alpha and .info must be
# equal. A file only libheif decodes, where hevc-rs says `unsupported`, and a file only hevc-rs
# decodes, are listed in heic-disagreements.txt (explained, not failures); any other case is a
# line of d-heic. Fewer than PARITY_MIN_HEIC (default 20) files decoded by both is a line too. The counts go to $W/heic-summary.md. Monochrome images: the .info depthC is not
# compared (libheif has no chroma plane there).
heic_part() {
  mkdir -p $W/hin $W/hr $W/hl
  : > $W/collide
  find /heic/x -type f \( -iname '*.heic' -o -iname '*.heif' -o -iname '*.hif' \) 2> /dev/null | sort | flat $W/hin /heic/x
  nh=$(ls $W/hin | wc -l)
  [ "$nh" -gt 0 ] || { echo "heic corpus is empty" >&2; bad=1; }
  # Output names are the file name without its extension: two files with one stem (a.heic and
  # a.hif, or X.HEIC and X.heic that flat() merged) would overwrite each other's output.
  { ls $W/hin | sed 's/\.[^.]*$//' | sort | uniq -d | sed 's/$/ (same name without extension)/'; sed 's/$/ (same flattened name)/' $W/collide; } > $W/heic-names
  [ -s $W/heic-names ] && { echo "heic corpus name collisions:" >&2; cat $W/heic-names >&2; bad=1; }
  run hevc-heic $W/hin $W/hr
  run heic-oracle $W/hin $W/hl
  # One thread must give the same bytes as the default (conventions: parity at 1 and default).
  HEIC_THREADS=1 hevc-heic $W/hin $W/hr1 > /dev/null 2>&1
  diff -r $W/hr $W/hr1 > $W/heic-threads.diff 2>&1 || { echo "heic: 1 thread differs from default" >&2; bad=1; }
  for v in none nodeblock nosao; do HEIC_FILTERS=$v hevc-heic $W/hin $W/hv-$v > /dev/null 2>&1; done
  # Diagnosis: the primary coded item as Annex B, decoded by dec265 (a third witness).
  HEIC_ANNEXB=1 hevc-heic $W/hin $W/hx > /dev/null 2>&1; mkdir -p $W/hd
  for x in $W/hx/*.265; do [ -f "$x" ] && { b=${x##*/}; dec265 -q -o "$W/hd/${b%.265}.yuv" "$x" > /dev/null 2>&1 || rm -f "$W/hd/${b%.265}.yuv"; }; done
  : > $W/d-heic; : > $W/heic-explained
  hboth=0 heq=0 halpha=0 hbothfail=0
  for f in $W/hin/*; do
    [ -f "$f" ] || continue
    b=${f##*/}; s=${b%.*}
    r=$W/hr/$s l=$W/hl/$s
    if [ -f "$r.yuv" ] && [ -f "$l.yuv" ]; then
      hboth=$((hboth + 1)); hok=1
      if ! cmp -s "$r.yuv" "$l.yuv"; then
        # Diagnosis: bytes that differ, the first one, the luma plane size, and which hevc-rs
        # variant without an in-loop filter equals libheif.
        nd=$(cmp -l "$r.yuv" "$l.yuv" 2> /dev/null | wc -l)
        first=$(cmp "$r.yuv" "$l.yuv" 2> /dev/null | sed -n 's/.* \(byte\|char\) \([0-9]*\).*/\2/p')
        read -r iw ih _ idy _ < "$r.info"; ib=1; [ "$idy" -gt 8 ] && ib=2
        same=
        for v in none nodeblock nosao; do
          [ -f "$W/hv-$v/$s.yuv" ] && cmp -s "$W/hv-$v/$s.yuv" "$l.yuv" && same="$same $v"
        done
        d265=no-output; [ -f "$W/hd/$s.yuv" ] && { d265=neither; cmp -s "$W/hd/$s.yuv" "$r.yuv" && d265=hevc-rs; cmp -s "$W/hd/$s.yuv" "$l.yuv" && d265="$d265+libheif"; }
        echo "$s: yuv differs (dec265 on the item equals: $d265; hevc-rs $(wc -c < "$r.yuv") bytes, libheif $(wc -c < "$l.yuv") bytes; $nd bytes differ, first at byte $first, luma plane $((iw * ih * ib)) bytes; libheif equals hevc-rs with filters off:${same:- no variant})" >> $W/d-heic
        # Diagnosis: the first 24 samples of each side for small files.
        if [ "$(wc -c < "$r.yuv")" -le 20000 ]; then
          for k in r:$r.yuv l:$l.yuv d:$W/hd/$s.yuv; do
            [ -f "${k#*:}" ] && echo "    ${k%%:*} $(od -An -tu1 -N24 "${k#*:}" | tr -s ' \n' ' ')" >> $W/d-heic
            [ -f "${k#*:}" ] && echo "    ${k%%:*} at luma end $(od -An -tu1 -j $((iw * ih * ib)) -N16 "${k#*:}" | tr -s ' \n' ' ')" >> $W/d-heic
          done
        fi
        hok=0
      fi
      if [ -f "$r.alpha" ] && [ -f "$l.alpha" ]; then
        halpha=$((halpha + 1))
        cmp -s "$r.alpha" "$l.alpha" || { echo "$s: alpha differs (hevc-rs $(wc -c < "$r.alpha") bytes, libheif $(wc -c < "$l.alpha") bytes)" >> $W/d-heic; hok=0; }
      elif [ -f "$r.alpha" ] || [ -f "$l.alpha" ]; then
        echo "$s: alpha plane on one side only (hevc-rs $([ -f "$r.alpha" ] && echo yes || echo no), libheif $([ -f "$l.alpha" ] && echo yes || echo no))" >> $W/d-heic; hok=0
      fi
      [ "$(normi "$r.info")" = "$(normi "$l.info")" ] || { echo "$s: info hevc-rs='$(cat "$r.info" 2> /dev/null)' libheif='$(cat "$l.info" 2> /dev/null)'" >> $W/d-heic; hok=0; }
      [ $hok = 1 ] && heq=$((heq + 1))
    elif [ -f "$r.yuv" ]; then
      echo "$s: hevc-rs decodes, libheif fails ($(cat "$l.err" 2> /dev/null || echo no output))" >> $W/heic-explained
    elif [ -f "$l.yuv" ]; then
      # `limit`: libheif runs with its security limits off, hevc-rs with its default Limits.
      re=$(cat "$r.err" 2> /dev/null)
      if [ "$re" = unsupported ] || [ "$re" = limit ]; then
        echo "$s: libheif decodes ($(cat "$l.info" 2> /dev/null)), hevc-rs rejects as $re" >> $W/heic-explained
      else
        echo "$s: libheif decodes, hevc-rs fails ($(cat "$r.err" 2> /dev/null || echo no output): $(cat "$W/hr/$s.msg" 2> /dev/null))" >> $W/d-heic
      fi
    elif [ -f "$r.err" ] && [ -f "$l.err" ]; then
      hbothfail=$((hbothfail + 1))
    else
      echo "$s: no output (hevc-rs: $(ls "$r".* 2> /dev/null | wc -l) files, libheif: $(ls "$l".* 2> /dev/null | wc -l) files)" >> $W/d-heic
    fi
  done
  # Coverage: a libheif without a HEVC decoder fails every file and would leave nothing compared.
  [ "$hboth" -ge "${PARITY_MIN_HEIC:-20}" ] || echo "coverage: $hboth files decoded by both, below PARITY_MIN_HEIC=${PARITY_MIN_HEIC:-20}" >> $W/d-heic
  cp $W/heic-explained "$REP/heic-disagreements.txt"
  for e in $W/hr/*.err; do [ -f "$e" ] && echo "hevc-rs ${e#$W/hr/}: $(cat "$e")"; done > "$REP/heic-errors.txt"
  for e in $W/hl/*.err; do [ -f "$e" ] && echo "libheif ${e#$W/hl/}: $(cat "$e")"; done >> "$REP/heic-errors.txt"
  {
    echo; echo "### HEIC (hevc-rs vs libheif)"; echo
    echo "| set | count |"; echo "|---|---|"
    echo "| files (heic, heif, hif) | $nh |"
    echo "| hevc-rs: decoded / error | $(count $W/hr '*.yuv') / $(count $W/hr '*.err') |"
    echo "| libheif: decoded / error | $(count $W/hl '*.yuv') / $(count $W/hl '*.err') |"
    echo "| decoded by both | $hboth |"
    echo "| equal (yuv, alpha, info) | $heq |"
    echo "| alpha planes compared | $halpha |"
    echo "| rejected by both | $hbothfail |"
    echo "| only one side decodes, explained (heic-disagreements.txt) | $(wc -l < $W/heic-explained) |"
  } > $W/heic-summary.md
}

# heic_xfrm_part (after heic_part, on the same $W/hin): the second G7 pass, with the transforms
# applied on both sides (HEIC_TRANSFORMS=1: Options::apply_transforms in hevc-heic, libheif with
# its transformations on). As G7, except that a file where libheif gives 4:4:4 and hevc-rs 4:2:0
# at the same size (libheif changes the chroma format for odd clap offsets and odd sides) compares
# only the luma and alpha planes and is listed in heic-xfrm-disagreements.txt when they are equal.
heic_xfrm_part() {
  HEIC_TRANSFORMS=1 hevc-heic $W/hin $W/htr || { echo "FAILED: hevc-heic with transforms" >&2; bad=1; }
  HEIC_TRANSFORMS=1 heic-oracle $W/hin $W/htl || { echo "FAILED: heic-oracle with transforms" >&2; bad=1; }
  : > $W/d-heic-xfrm; : > $W/heic-xfrm-explained
  tboth=0 teq=0 tchanged=0 t444=0 tbothfail=0
  for f in $W/hin/*; do
    [ -f "$f" ] || continue
    b=${f##*/}; s=${b%.*}
    r=$W/htr/$s l=$W/htl/$s
    if [ -f "$r.yuv" ] && [ -f "$l.yuv" ]; then
      tboth=$((tboth + 1))
      # The transforms change the hevc-rs output of this file.
      { cmp -s "$r.yuv" "$W/hr/$s.yuv" && cmp -s "$r.info" "$W/hr/$s.info"; } || tchanged=$((tchanged + 1))
      aok=1
      if [ -f "$r.alpha" ] && [ -f "$l.alpha" ]; then cmp -s "$r.alpha" "$l.alpha" || aok=0
      elif [ -f "$r.alpha" ] || [ -f "$l.alpha" ]; then aok=0; fi
      read -r rw rh rc rdy _ ra _ < "$r.info"; read -r lw lh lc ldy _ la _ < "$l.info"
      if [ "$(normi "$r.info")" = "$(normi "$l.info")" ] && cmp -s "$r.yuv" "$l.yuv" && [ $aok = 1 ]; then
        teq=$((teq + 1))
      elif [ "$rc" = 420 ] && [ "$lc" = 444 ] && [ "$rw $rh $rdy $ra" = "$lw $lh $ldy $la" ]; then
        by=1; [ "$rdy" -gt 8 ] && by=2
        if cmp -s -n $((rw * rh * by)) "$r.yuv" "$l.yuv" && [ $aok = 1 ]; then
          t444=$((t444 + 1))
          echo "$s: libheif converts to 4:4:4 ($rw x $rh), hevc-rs keeps 4:2:0; luma and alpha equal" >> $W/heic-xfrm-explained
        else
          echo "$s: libheif 4:4:4, hevc-rs 4:2:0, and the luma or alpha differs (hevc-rs '$(cat "$r.info")', libheif '$(cat "$l.info")')" >> $W/d-heic-xfrm
        fi
      else
        echo "$s: differs (hevc-rs '$(cat "$r.info")', libheif '$(cat "$l.info")'; yuv $(cmp -s "$r.yuv" "$l.yuv" && echo equal || echo differs), alpha $([ $aok = 1 ] && echo equal || echo differs))" >> $W/d-heic-xfrm
      fi
    elif [ -f "$r.yuv" ]; then
      echo "$s: hevc-rs decodes, libheif fails ($(cat "$l.err" 2> /dev/null || echo no output))" >> $W/heic-xfrm-explained
    elif [ -f "$l.yuv" ]; then
      re=$(cat "$r.err" 2> /dev/null)
      if [ "$re" = unsupported ] || [ "$re" = limit ]; then
        echo "$s: libheif decodes ($(cat "$l.info" 2> /dev/null)), hevc-rs rejects as $re: $(cat "$r.msg" 2> /dev/null)" >> $W/heic-xfrm-explained
      else
        echo "$s: libheif decodes, hevc-rs fails ($(cat "$r.err" 2> /dev/null || echo no output): $(cat "$r.msg" 2> /dev/null))" >> $W/d-heic-xfrm
      fi
    elif [ -f "$r.err" ] && [ -f "$l.err" ]; then
      tbothfail=$((tbothfail + 1))
    else
      echo "$s: no output with transforms (hevc-rs: $(ls "$r".* 2> /dev/null | wc -l) files, libheif: $(ls "$l".* 2> /dev/null | wc -l) files)" >> $W/d-heic-xfrm
    fi
  done
  [ "$tboth" -ge "${PARITY_MIN_HEIC:-20}" ] || echo "coverage: $tboth files decoded by both with transforms, below PARITY_MIN_HEIC=${PARITY_MIN_HEIC:-20}" >> $W/d-heic-xfrm
  cp $W/heic-xfrm-explained "$REP/heic-xfrm-disagreements.txt"
  {
    echo; echo "### HEIC with transforms applied (hevc-rs apply_transforms vs libheif)"; echo
    echo "| set | count |"; echo "|---|---|"
    echo "| hevc-rs: decoded / error | $(count $W/htr '*.yuv') / $(count $W/htr '*.err') |"
    echo "| libheif: decoded / error | $(count $W/htl '*.yuv') / $(count $W/htl '*.err') |"
    echo "| decoded by both | $tboth |"
    echo "| of them changed by their transforms (hevc-rs output differs from G7) | $tchanged |"
    echo "| equal (yuv, alpha, info) | $teq |"
    echo "| libheif 4:4:4, luma and alpha equal (explained) | $t444 |"
    echo "| rejected by both | $tbothfail |"
    echo "| explained, all (heic-xfrm-disagreements.txt) | $(wc -l < $W/heic-xfrm-explained) |"
  } >> $W/heic-summary.md
}

# heic_gates: the two HEIC rows and their counts, into the summary.
heic_gates() {
  gate "G7 HEIC: hevc-rs vs libheif (yuv, alpha, info of every file both decode)" $W/d-heic
  gate "G7t HEIC with transforms applied: hevc-rs vs libheif (luma and alpha where libheif gives 4:4:4)" $W/d-heic-xfrm
}

# heic <report-dir>: G7 and G7t alone (the last part of `full`).
heic() {
  REP=$1 bad=0
  rm -rf $W; mkdir -p "$REP" $W
  heic_part
  heic_xfrm_part
  { echo "## hevc-rs parity, HEIC"; echo; echo "| gate | result |"; echo "|---|---|"; } > "$REP/summary.md"
  heic_gates
  cat $W/heic-summary.md >> "$REP/summary.md"
  for d in d-heic d-heic-xfrm; do [ -f $W/$d ] && cp $W/$d "$REP/$d.diff"; done
  rm -rf $W
  return $bad
}

full() {
  REP=$1 part=${2:-} bad=0
  if [ -n "$part" ]; then
    i=${part%/*} m=$((${part#*/} - 1))
    # Fewer than 2 parts would gate no stream.
    [ "$m" -ge 1 ] || { echo "parity: bad part $part" >&2; return 1; }
    [ "$i" -lt "$m" ] || { heic "$REP"; return; }
  fi
  rm -rf $W; mkdir -p "$REP" $W/rs1 $W/ffp
  gather $W/in
  # A part keeps the streams whose index in the sorted list is i mod m.
  [ -z "$part" ] || ls $W/in | awk -v i="$i" -v m="$m" '(NR - 1) % m != i' | while IFS= read -r f; do rm "$W/in/$f"; done
  n=$(ls $W/in | wc -l)
  [ "$n" -gt 0 ] || { echo "corpus is empty" >&2; bad=1; }

  run hevc-oracle probe $W/in $W/probe

  # ffprobe on every input: "W H chroma depthY" in the same shape as the hevc-rs probe.
  : > $W/ffprobe-failed
  for f in $W/in/*; do
    [ -f "$f" ] || continue
    b=${f##*/}; s=${b%.*}
    if pf=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,pix_fmt -of csv=p=0 "$f" 2> /dev/null) && [ -n "$pf" ]; then
      IFS=, read -r w h fmt <<EOT
$pf
EOT
      case $fmt in
        gray) c=mono d=8 ;; gray10le) c=mono d=10 ;; gray12le) c=mono d=12 ;;
        yuv420p) c=420 d=8 ;; yuv420p10le) c=420 d=10 ;; yuv420p12le) c=420 d=12 ;;
        *) echo "$s (pix_fmt $fmt)" >> $W/ffprobe-failed; continue ;;
      esac
      echo "$w $h $c $d" > "$W/ffp/$s.ffprobe"
    else
      echo "$s" >> $W/ffprobe-failed
    fi
  done

  # The whole streams, P and B pictures included, one stream at a time: every decoder's .yuv
  # files exist only while their stream is compared (the whole corpus at once would not fit the
  # disk). The .info and .err files of the one-thread run stay in $W/rs1 for G1, G4 and the
  # summary. ffmpeg's pix_fmt comes from the hevc-rs probe.
  for x in d-dec265 d-ffmpeg d-nofilters d-threads d-stream d-tiers d-confirm d-reject d-hash d-g0 g0list disagree ffsubset ffskip; do : > $W/$x; done
  printf 'stream\tdec265\tffmpeg\tpictures\thash ok\thash none\thash bad\n' > "$REP/streams.tsv"
  g0w=0 g0p=0 g0n=0 g0o=0 g0m=0
  nde=0 nff=0 nhash=0 cmpn=0 cmpb=0 dedone=0 defail=0 ffdone=0 fffail=0
  for f in $W/in/*; do
    [ -f "$f" ] || continue
    b=${f##*/}; s=${b%.*}; o=$W/o
    rm -rf $W/one $o; mkdir -p $W/one $o; ln -s "$f" "$W/one/$b"
    run hevc-oracle --threads 1 $W/one $o/rs1
    run hevc-oracle $W/one $o/rsn
    # G9: the streaming decoder (one access unit per push) gives the same files.
    run hevc-oracle --threads 1 --stream $W/one $o/rss
    run hevc-oracle --threads 1 --no-filters $W/one $o/rsnf
    # G8: the lower SIMD tiers give the same files as the default (best) tier, avx512 on the CI
    # hosts.
    for t in scalar avx2; do
      export HEVC_SIMD=$t; run hevc-oracle --threads 1 $W/one $o/rs-$t; unset HEVC_SIMD
    done
    # G5, G9, G8.
    diff -rq $o/rs1 $o/rsn >> $W/d-threads
    diff -rq $o/rs1 $o/rss >> $W/d-stream
    { diff -rq $o/rs1 $o/rs-scalar; diff -rq $o/rs1 $o/rs-avx2; } >> $W/d-tiers

    # libde265 and ffmpeg.
    if dec265 -q -o $o/de.yuv "$f" > /dev/null 2>&1; then dedone=$((dedone + 1)); else rm -f $o/de.yuv; defail=$((defail + 1)); fi
    dec265 -q --disable-deblocking --disable-sao -o $o/denf.yuv "$f" > /dev/null 2>&1 || rm -f $o/denf.yuv
    pf=
    if [ -f "$W/probe/$s.probe" ]; then
      read -r w h c d dc _ < "$W/probe/$s.probe"
      case "$(norm "$c")/$d" in
        mono/8) pf=gray ;; mono/10) pf=gray10le ;; mono/12) pf=gray12le ;;
        420/8) pf=yuv420p ;; 420/10) pf=yuv420p10le ;; 420/12) pf=yuv420p12le ;;
        *) pf= ;;
      esac
      # ffmpeg has one depth per pix_fmt: luma and chroma depths must match.
      [ -z "$pf" ] || [ "${dc:-$d}" = "$d" ] || pf=
      [ -n "$pf" ] || echo "$s" >> $W/ffskip
    fi
    if [ -n "$pf" ]; then
      if ffmpeg -nostdin -v error -flags unaligned -i "$f" -autoscale 0 -f rawvideo -fps_mode passthrough -pix_fmt "$pf" "$o/ff.yuv" > /dev/null 2>&1; then
        ffdone=$((ffdone + 1))
      else
        rm -f $o/ff.yuv; fffail=$((fffail + 1))
      fi
    fi

    # G3: pictures. G6 (diagnostic): reconstruction without the in-loop filters.
    y=$o/rs1/$s.yuv
    cmp1 $o/de.yuv dec265 "$y" hevc-rs $W/d-dec265 "$s"
    [ $both = 1 ] && { cmpn=$((cmpn + 1)); cmpb=$((cmpb + $(wc -c < "$y"))); }
    [ -z "$pf" ] || cmp1 $o/ff.yuv ffmpeg "$y" hevc-rs $W/d-ffmpeg "$s"
    cmp1 $o/denf.yuv dec265-nofilters $o/rsnf/$s.yuv hevc-rs-nofilters $W/d-nofilters "$s"

    # G0: the MD5 files of the stream's conformance zip (/data/x/<zip>/md5, see fetch.sh).
    g0 "$s" "$y" "$o/rs1/$s.info" "/data/x/${s%%__*}/md5"
    echo "$s: $g0r" >> $W/g0list
    case $g0r in
      whole) g0w=$((g0w + 1)) ;; pic) g0p=$((g0p + 1)) ;; none) g0n=$((g0n + 1)) ;; noout) g0o=$((g0o + 1)) ;;
      mismatch) g0m=$((g0m + 1)); echo "$s: hevc-rs yuv MD5 $g0whole is not in the package MD5 files, nor do they list its picture MD5s in order ($(wc -l < $W/g0tok) tokens)" >> $W/d-g0 ;;
    esac
    # G2: every stream that hevc-rs decodes is confirmed: its package MD5 matched (G0), or equal to dec265, or equal to ffmpeg, or
    # every picture has a decoded picture hash SEI that matched. A stream with an oracle that
    # differs while another check confirms hevc-rs is listed in disagreements.tsv (not a failure).
    if [ -f "$y" ]; then
      de=failed; [ -f "$o/de.yuv" ] && { cmp -s "$y" "$o/de.yuv" && de=equal || de=differs; }
      ff=failed; grep -Fxq "$s" $W/ffskip && ff=skipped
      [ -f "$o/ff.yuv" ] && { cmp -s "$y" "$o/ff.yuv" && ff=equal || ff=differs; }
      # ffmpeg may drop pictures (C.5.2.2 allows NoOutputOfPriorPicsFlag = 1 at a size change):
      # every picture it does write must equal the matching hevc-rs picture.
      if [ $ff = differs ] && matched=$(subseq "$y" "$o/rs1/$s.info" "$o/ff.yuv"); then
        ff=equal
        echo "$s: ffmpeg wrote $matched of the hevc-rs pictures, each equal (it drops pictures at a size change)" >> $W/ffsubset
      fi
      pics=$(wc -l < "$o/rs1/$s.info"); ok=$(grep -cw ok "$o/rs1/$s.info"); none=$(grep -cw none "$o/rs1/$s.info")
      hb=$((pics - ok - none))
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$s" "$de" "$ff" "$pics" "$ok" "$none" "$hb" >> "$REP/streams.tsv"
      [ $de = equal ] && nde=$((nde + 1)); [ $ff = equal ] && nff=$((nff + 1))
      full=no; [ "$pics" -gt 0 ] && [ "$ok" = "$pics" ] && { full=yes; nhash=$((nhash + 1)); }
      if [ $g0r = whole ] || [ $g0r = pic ] || [ $de = equal ] || [ $ff = equal ] || [ $full = yes ]; then
        [ $de = differs ] || [ $ff = differs ] && echo "$s: dec265 $de, ffmpeg $ff, hash ok $ok/$pics" >> $W/disagree
      else
        echo "$s: not confirmed (dec265 $de, ffmpeg $ff, hash ok $ok/$pics)" >> $W/d-confirm
      fi
    fi
    # G2r: a stream dec265 or ffmpeg decodes that hevc-rs rejects with a token other than
    # unsupported or limit (a stream that ends in an error drops out of G2 and G4).
    if [ -f "$o/rs1/$s.err" ] && { [ -f "$o/de.yuv" ] || [ -f "$o/ff.yuv" ]; }; then
      t=$(cat "$o/rs1/$s.err"); case $t in unsupported|limit) ;; *) echo "$s: $t" >> $W/d-reject ;; esac
    fi
    cp $o/rs1/$s.info $o/rs1/$s.err $W/rs1/ 2> /dev/null
    rm -rf $o $W/one
  done

  # G1: probe vs ffprobe.
  : > $W/d-probe; : > $W/probe-explained
  for f in $W/ffp/*.ffprobe; do
    [ -f "$f" ] || continue
    b=${f##*/}; s=${b%.ffprobe}
    want=$(cat "$f")
    if [ -f "$W/probe/$s.probe" ]; then
      read -r w h c d _ < "$W/probe/$s.probe"
      got="$w $h $(norm "$c") $d"
    else
      got="err $(cat "$W/probe/$s.err" 2> /dev/null)"
    fi
    [ "$want" = "$got" ] && continue
    if [ "$got" = "err unsupported" ]; then
      echo "$s: probe: ffprobe='$want' hevc-rs='$got' (a tool outside the hevc-rs scope)" >> $W/probe-explained
      continue
    fi
    # A stream whose pictures change size: ffprobe reports another SPS than the one of the first
    # picture. Explained when the hevc-rs probe is the size of its first decoded picture.
    sizes=$(cut -d' ' -f2,3 "$W/rs1/$s.info" 2> /dev/null | sort -u | wc -l)
    first=$(head -n 1 "$W/rs1/$s.info" 2> /dev/null | cut -d' ' -f2,3)
    if [ "${sizes:-0}" -gt 1 ] && [ "$first" = "$w $h" ]; then
      echo "$s: probe: ffprobe='$want' hevc-rs='$got' (the pictures change size; hevc-rs gives the first)" >> $W/probe-explained
    else
      echo "$s: ffprobe='$want' hevc-rs='$got'" >> $W/d-probe
    fi
  done

  cat $W/ffsubset $W/probe-explained >> $W/disagree; cp $W/disagree "$REP/disagreements.txt"; mkdir -p "$REP/info" && cp $W/rs1/*.info "$REP/info/"
  # G4: decoded picture hash SEI.
  find $W/rs1 -type f -name '*.info' -exec grep -lw bad {} + 2> /dev/null | sed 's#.*/##; s#\.info$#: hash bad#' | sort > $W/d-hash
  # G7: HEIC, hevc-rs vs libheif; G7t: the same with the transforms applied.
  [ -n "$part" ] || { heic_part; heic_xfrm_part; }

  pics=$(find $W/rs1 -type f -name '*.info' -exec cat {} + | wc -l)
  {
    echo "## hevc-rs parity${part:+, streams part $i of $m}"; echo
    echo "| set | count |"; echo "|---|---|"
    echo "| streams (corpus, fuzz-grown), whole | $n |"
    echo "| hevc-rs: decoded / error | $(count $W/rs1 '*.info') / $(count $W/rs1 '*.err') |"
    echo "| dec265: decoded / failed | $dedone / $defail |"
    echo "| ffmpeg: decoded / failed / skipped (pix_fmt) | $ffdone / $fffail / $(wc -l < $W/ffskip) |"
    echo "| pictures (hevc-rs .info lines) | $pics |"
    echo "| streams compared with dec265 | $cmpn |"
    echo "| bytes compared with dec265 | $cmpb |"
    echo "| ffprobe failed or unmapped | $(wc -l < $W/ffprobe-failed) |"
    echo "| streams equal to dec265 / ffmpeg / with every picture hash ok | $nde / $nff / $nhash |"
    echo "| pictures with hash ok / none / bad | $(cat $W/rs1/*.info | grep -cw ok) / $(cat $W/rs1/*.info | grep -cw none) / $(cat $W/rs1/*.info | grep -cw bad) |"
    echo "| oracle disagreements explained (disagreements.txt) | $(wc -l < $W/disagree) |"
    echo "| G0 package MD5: matched whole .yuv / matched per picture / no package MD5 / no hevc-rs output / MISMATCH | $g0w / $g0p / $g0n / $g0o / $g0m |"
    echo; echo "| gate | result |"; echo "|---|---|"
  } > "$REP/summary.md"
  gate "G0 conformance package MD5 (hevc-rs whole .yuv is in the zip md5 files, or one file lists its picture MD5s in order)" $W/d-g0
  # No vacuous pass: with a corpus, at least one stream must have matched its package MD5.
  if [ "$n" -gt 0 ] && [ $((g0w + g0p)) -eq 0 ]; then
    echo "| G0 matched streams | FAIL, none of $n streams matched a package MD5 |" >> "$REP/summary.md"; bad=1
  fi
  gate "G1 probe vs ffprobe (W H chroma depthY)" $W/d-probe
  gate "G2 every stream confirmed (dec265 or ffmpeg equal, or every picture hash ok)" $W/d-confirm soft
  gate "G2r no stream a reference decodes is rejected (token other than unsupported or limit)" $W/d-reject soft
  gate "G4 decoded picture hash (no bad)" $W/d-hash soft
  gate "G5 1 thread vs default threads" $W/d-threads
  gate "G8 HEVC_SIMD=scalar and avx2 vs the default tier" $W/d-tiers
  gate "G9 streaming decoder (--stream) vs decode_into" $W/d-stream
  echo "| G6 (report only) dec265 vs hevc-rs, deblocking and SAO off | $(wc -l < $W/d-nofilters) diff lines |" >> "$REP/summary.md"
  [ -n "$part" ] || heic_gates
  [ -s $W/ffprobe-failed ] && { echo; echo "ffprobe failed (G1 skips them), first 50:"; echo; head -n 50 $W/ffprobe-failed | sed 's/^/    /'; } >> "$REP/summary.md"
  [ -n "$part" ] || cat $W/heic-summary.md >> "$REP/summary.md"
  # Streams hevc-rs rejects, with the error token (unsupported tools are expected; see docs/parity.md).
  for e in $W/probe/*.err $W/rs1/*.err; do [ -f "$e" ] && echo "${e#$W/}: $(cat "$e")"; done > "$REP/errors.txt"
  for d in d-g0 d-probe d-dec265 d-ffmpeg d-reject d-hash d-threads d-stream d-tiers d-nofilters d-heic d-heic-xfrm; do [ -f $W/$d ] && cp $W/$d "$REP/$d.diff"; done
  cp $W/g0list "$REP/g0-package-md5.txt"
  rm -rf $W
  return $bad
}

# The tree every aarch64 run is compared with: the prefixes of the first 20 corpus streams plus
# the streams of ARM_SET (and the whole streams of INTER_SET, below), and what hevc-oracle makes of them with one thread. Of the first 20, 18
# give a prefix, all 8-bit 4:2:0; ARM_SET (name prefixes) adds the paths they never reach: 10 and
# 12 bits and unequal luma/chroma depths (the deblocking batches in 16-bit lanes), 4:0:0, PCM,
# transform skip, scaling lists (the dequantisation with a matrix), lossless
# (cu_transquant_bypass), deblocking control and overrides, tiles and every SAO stream. Each
# prefix must match a stream, and every stream it matches must give an intra prefix, so a
# renamed or rejected stream cannot drop out of the set unseen. The prefixes are grep patterns
# with no glob characters (they are word-split unquoted).
ARM_SET='WPP_._ericsson_MAIN10_ DBLK_A_MAIN10_ TSUNEQBD_A_MAIN10_ INITQP_B_Main10_ WP_A_MAIN10_ WP_MAIN10_B_ GENERAL_ ipcm_ TSKIP_A_ SLIST_ DBLK_._ TILES_ LS_ SAO_'
# INTER_SET: whole streams (conformance streams with P and B slices), decoded in full beside the
# prefixes so that an aarch64 run decodes inter pictures: merge and parallel merge (MERGE_A/C,
# PMERGE_A), MV clipping and picture-edge references (MVCLIP_A, MVEDGE_A), TMVP (TMVP_A), RPS
# and reference lists (RPS_A), weighted prediction (WP_A/WP_B_Toshiba). Same rules as ARM_SET: each prefix must
# match a stream and every stream it matches must decode, so none can drop out unseen. None may be
# among the first 20 (its output would share a name with its prefix's).
INTER_SET='MERGE_A_TI_ MERGE_C_TI_ PMERGE_A_TI_ MVCLIP_A_ MVEDGE_A_ TMVP_A_MS_ RPS_A_docomo_ WP_A_Toshiba_ WP_B_Toshiba_'
ref() {
  rm -rf $W; mkdir -p $W/all $W/in "$1/prefix" "$1/whole" "$1/out"
  gather $W/all
  { ls $W/all | head -n 20; for p in $ARM_SET; do ls $W/all | grep "^$p"; done; } | sort -u | while IFS= read -r f; do cp "$W/all/$f" "$W/in/$f"; done
  [ "$(ls $W/in | wc -l)" -gt 0 ] || { echo "corpus is empty" >&2; bad=1; }
  run hevc-oracle prefix $W/in "$1/prefix"
  for p in $ARM_SET; do
    ls $W/in | grep -q "^$p" || { echo "parity-arm64: no stream named $p*" >&2; bad=1; }
  done
  missing=$(for p in $ARM_SET; do ls $W/in | grep "^$p"; done | sort -u | while IFS= read -r f; do
    [ -f "$1/prefix/${f%.*}.bit" ] || echo "$f"
  done)
  [ -z "$missing" ] || { echo "parity-arm64: no intra prefix of" $missing >&2; bad=1; }
  for p in $INTER_SET; do
    m=$(ls $W/all | grep "^$p")
    [ -n "$m" ] || { echo "parity-arm64: no stream named $p*" >&2; bad=1; continue; }
    for f in $m; do cp "$W/all/$f" "$1/whole/$f"; done
  done
  echo "parity-arm64 set: $(ls "$1/prefix" | wc -l) prefixes, $(ls "$1/whole" | wc -l) whole streams"
  run hevc-oracle --threads 1 "$1/prefix" "$1/out"
  run hevc-oracle --threads 1 "$1/whole" "$1/out"
  # A whole stream must decode (a .yuv) and must not share its name with a prefix.
  notdec=$(ls "$1/whole" | while IFS= read -r f; do
    [ -f "$1/out/${f%.*}.yuv" ] && [ ! -f "$1/prefix/${f%.*}.bit" ] || echo "$f"
  done)
  [ -z "$notdec" ] || { echo "parity-arm64: whole stream not decoded or also a prefix:" $notdec >&2; bad=1; }
  # A whole stream must hold a P or B picture: its intra prefix decodes to fewer pictures.
  mkdir -p $W/wp $W/wpo
  run hevc-oracle prefix "$1/whole" $W/wp
  [ -z "$(ls $W/wp)" ] || run hevc-oracle --threads 1 $W/wp $W/wpo
  intra=$(ls "$1/whole" | while IFS= read -r f; do
    s=${f%.*}; w=$(wc -l < "$1/out/$s.info" 2> /dev/null || echo 0); p=0
    [ -f "$W/wpo/$s.info" ] && p=$(wc -l < "$W/wpo/$s.info")
    [ "$p" -lt "$w" ] || echo "$f"
  done)
  [ -z "$intra" ] || { echo "parity-arm64: whole stream with no P or B picture:" $intra >&2; bad=1; }
  rm -rf $W
  return "${bad:-0}"
}

arm() {
  REP=$1 bad=0
  rm -rf $W
  [ "$(ls "$REP/prefix" | wc -l)" -gt 0 ] || { echo "no prefix streams in $REP" >&2; bad=1; }
  for p in $INTER_SET; do
    ls "$REP/whole" | grep -q "^$p" || { echo "parity-arm64: no whole stream named $p* in $REP" >&2; bad=1; }
  done
  for simd in default scalar; do
    if [ $simd = scalar ]; then export HEVC_SIMD=scalar; else unset HEVC_SIMD; fi
    mkdir -p $W/out
    run /usr/local/bin/hevc-oracle-arm64 --threads 1 "$REP/prefix" $W/out
    run /usr/local/bin/hevc-oracle-arm64 --threads 1 "$REP/whole" $W/out
    if diff -rq "$REP/out" $W/out > $W/d; then echo "aarch64 $simd: identical to x86_64"
    else echo "aarch64 $simd: DIFF"; head -n 50 $W/d; bad=1; fi
    rm -rf $W/out
  done
  rm -rf $W
  return $bad
}

cmd=${1:-}; [ $# -gt 0 ] && shift
case $cmd in
  full) full "$@" ;;
  ref) bad=0; ref "$@" ;;
  arm) arm "$@" ;;
  *) echo "usage: run.sh full|ref|arm ..." >&2; exit 2 ;;
esac
