#!/usr/bin/env bash
# Build report/overleaf_package.zip: main.tex plus the figures it uses, ready to upload to Overleaf
# (New Project -> Upload Project). Compiler: pdfLaTeX (Overleaf's default).
#
#   bash report/make_overleaf.sh        # from the repo root; run scripts/make_figures.py first
set -euo pipefail
cd "$(dirname "$0")"
OUT=overleaf_package
rm -rf "$OUT" "$OUT.zip"
mkdir -p "$OUT/figures"

# main.tex = report.tex with the figure path changed from ../figures/ to figures/
sed 's|\\graphicspath{{../figures/}}|\\graphicspath{{figures/}}|' report.tex > "$OUT/main.tex"

# copy exactly the figures the report includes
grep -o '\\includegraphics\[[^]]*\]{[^}]*}' report.tex | sed 's/.*{\(.*\)}/\1/' | while read -r f; do
  cp "../figures/$f" "$OUT/figures/$f"
done

(cd "$OUT" && zip -qr "../$OUT.zip" .)
rm -rf "$OUT"
echo "wrote report/$OUT.zip"
unzip -l "$OUT.zip"
