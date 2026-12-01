#!/bin/sh
# Rebuilds every generated asset and the PDF. Run from anywhere: sh paper/build.sh
set -e
cd "$(dirname "$0")/.."
.venv/bin/python scripts/paper_assets.py "$@"
python3 -I scripts/order_bbl.py
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null || { echo "LaTeX FAILED:"; grep -A2 '^!' main.log | head -12; exit 1; }
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex | grep -E "Warning|Overfull|undefined|Output written" | sort | uniq -c | head -40
