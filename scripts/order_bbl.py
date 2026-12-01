"""Rewrites paper/main.bbl so that references appear in the order of first citation in main.tex.

Fails if a cited key has no entry or an entry is never cited.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tex = (ROOT / "paper" / "main.tex").read_text()
bbl_path = ROOT / "paper" / "main.bbl"
bbl = bbl_path.read_text()
head = bbl[:bbl.index("\\bibitem")]
body = bbl[bbl.index("\\bibitem"):bbl.index("\\end{thebibliography}")]
items = {re.match(r"\\bibitem\{([^}]+)\}", it).group(1): it.strip() for it in re.split(r"\n\s*\n(?=\\bibitem)", body.strip())}
order: list[str] = []
for group in re.findall(r"\\cite\{([^}]+)\}", tex):
    for key in (k.strip() for k in group.split(",")):
        if key not in order:
            order.append(key)
missing = [k for k in order if k not in items]
unused = [k for k in items if k not in order]
assert not missing, f"cited but not in main.bbl: {missing}"
assert not unused, f"in main.bbl but never cited: {unused}"
bbl_path.write_text(head + "\n\n".join(items[k] for k in order) + "\n\n\\end{thebibliography}\n")
print(f"main.bbl: {len(order)} references in citation order")
