"""Writes paper/arxiv/metadata.txt: the fields to paste into the arXiv submission form (ASCII only).

The abstract is taken from main.tex with the macros of generated/numbers.tex expanded, so it cannot
drift from the PDF. arXiv rejects abstracts longer than 1,920 characters.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tex = (ROOT / "paper" / "main.tex").read_text()
macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (ROOT / "paper" / "generated" / "numbers.tex").read_text()))
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
abstract = abstract.replace("\\noindent", "")
abstract = re.sub(r"\\(\w+)\{\}", lambda m: macros.get(m.group(1), m.group(0)), abstract)
abstract = re.sub(r"\\([A-Za-z]+)", lambda m: macros.get(m.group(1), m.group(0)), abstract)
abstract = abstract.replace("\\%", "%").replace("--", "-").replace("``", '"').replace("''", '"').replace("~", " ")
abstract = " ".join(abstract.split())
assert "\\" not in abstract and "{" not in abstract, abstract
assert all(ord(c) < 128 for c in abstract), [c for c in abstract if ord(c) >= 128]
assert len(abstract) <= 1920, len(abstract)
title = re.search(r"\\title\{(.*?)\}\n", tex, re.S).group(1).replace("\\\\", "").replace("--", "-")
title = " ".join(title.split())
import subprocess
info = subprocess.run(["pdfinfo", str(ROOT / "paper" / "main.pdf")], capture_output=True, text=True).stdout
pages = re.search(r"Pages:\s+(\d+)", info).group(1)
n_fig, n_tab = tex.count("\\begin{figure}"), tex.count("\\begin{table}")
out = f"""ARXIV SUBMISSION FIELDS (paste as they are; ASCII only)

Title:
{title}

Authors:
Bruno Miolo (Independent researcher)

Abstract ({len(abstract)} characters; limit 1920):
{abstract}

Comments:
{pages} pages, {n_fig} figures, {n_tab} tables. Code and raw responses: https://github.com/brunmd/ophtho-context-position-bench

Primary category: cs.CL
Cross-lists (at most two): cs.AI, cs.LG
ACM-class (optional): I.2.7; J.3
Report-no, Journal-ref, DOI: leave empty

Licence: your choice, irrevocable. The arXiv non-exclusive licence is the conservative option if you may
submit to a conference or journal later; CC BY 4.0 is the open option.

Files to upload: arxiv_source.tar.gz (LaTeX source, compiled by arXiv with pdflatex).
"""
(ROOT / "paper" / "arxiv" / "metadata.txt").write_text(out)
print(f"abstract: {len(abstract)} characters")
