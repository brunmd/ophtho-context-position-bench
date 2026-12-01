"""Verifies that Python files differ from the last commit only in comments and docstrings.

  python3 -I scripts/check_comments_only.py src/cpbench/medico.py scripts/piloto_local.py ...

Compares the abstract syntax trees with docstrings removed. Exits non-zero on any code difference.
"""
from __future__ import annotations

import ast
import subprocess
import sys


def strip(tree: ast.AST) -> str:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


bad = 0
for path in sys.argv[1:]:
    old = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True, text=True, check=True).stdout
    new = open(path).read()
    same = strip(ast.parse(old)) == strip(ast.parse(new))
    print(("ok      " if same else "CHANGED ") + path)
    bad += not same
sys.exit(1 if bad else 0)
