#!/bin/sh
# Builds the arXiv source package and tests it in a clean directory.
set -e
cd "$(dirname "$0")/.."
sh paper/build.sh >/dev/null
OUT=paper/arxiv
TMP=$(mktemp -d)
mkdir -p "$OUT" "$TMP/src/generated" "$TMP/src/figures"
cp paper/main.tex paper/main.bbl "$TMP/src/"
for f in $(grep -o 'generated/[A-Za-z0-9_]*' paper/main.tex | sort -u); do cp "paper/$f.tex" "$TMP/src/generated/"; done
for f in $(grep -o 'figures/[A-Za-z0-9_]*\.pdf' paper/main.tex | sort -u); do cp "paper/$f" "$TMP/src/figures/"; done
( cd "$TMP/src" && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null \
  && pdflatex -interaction=nonstopmode -halt-on-error main.tex | grep -E "undefined|Output written" ; rm -f main.aux main.log main.out main.pdf main.blg )
( cd "$TMP/src" && tar -czf ../arxiv_source.tar.gz . )
cp "$TMP/arxiv_source.tar.gz" "$OUT/arxiv_source.tar.gz"
cp paper/main.pdf "$OUT/miolo_position_of_evidence_2026.pdf"
tar -tzf "$OUT/arxiv_source.tar.gz" | sort
rm -rf "$TMP"
