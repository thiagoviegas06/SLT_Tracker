#!/bin/bash
# Download AL036 (Steinmetz et al. 2021 chronic NP2.0, 4-shank, 16 sessions) from the UCL Research Data Repository
# (doi 10.5522/04/24411841, CC BY-NC-SA 4.0) into /scratch/tjv235/AL036/AL036_<date>/ (raw .cbin/.ch/.meta, stimIDs,
# stimTimes, ks/ = pyKilosort). Per session: download (resumable) -> md5 check -> extract -> delete the .tar.
# A session is done when AL036_<date>/.download_ok exists; re-running skips it.
# usage: bash al036_download.sh [session index 0-15 ...]   (no argument = all 16, in date order)
set -uo pipefail
OUT=/scratch/tjv235/AL036
LIST=$(dirname "$0")/al036_files.txt
mkdir -p "$OUT"
mapfile -t ROWS < "$LIST"
IDX=("$@"); [ ${#IDX[@]} -eq 0 ] && IDX=($(seq 0 $((${#ROWS[@]} - 1))))
for i in "${IDX[@]}"; do
  read -r NAME URL MD5 SIZE <<< "${ROWS[$i]}"
  if [ -f "$OUT/$NAME/.download_ok" ]; then echo "[$NAME] done already"; continue; fi
  TAR="$OUT/$NAME.tar"
  echo "[$NAME] $(date +%T) downloading $((SIZE / 1000000000)) GB"
  for attempt in 1 2 3 4 5; do
    curl -sSL --fail --retry 5 --retry-delay 30 -C - -o "$TAR.part" "$URL" && break
    echo "[$NAME] curl attempt $attempt failed, retrying"; sleep 60
  done
  if [ "$(stat -c %s "$TAR.part" 2>/dev/null)" != "$SIZE" ]; then echo "[$NAME] FAILED: size mismatch"; continue; fi
  GOT=$(md5sum "$TAR.part" | cut -d' ' -f1)
  if [ "$GOT" != "$MD5" ]; then echo "[$NAME] FAILED: md5 $GOT != $MD5 (removing)"; rm -f "$TAR.part"; continue; fi
  mv "$TAR.part" "$TAR"
  echo "[$NAME] $(date +%T) md5 ok, extracting"
  if tar -xf "$TAR" -C "$OUT" --no-same-owner --no-same-permissions && [ -d "$OUT/$NAME" ]; then
    rm -f "$TAR"; date > "$OUT/$NAME/.download_ok"; echo "[$NAME] $(date +%T) done"
  else
    echo "[$NAME] FAILED: extraction"
  fi
done
echo "ALLDONE $(date)"
