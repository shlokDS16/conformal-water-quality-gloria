#!/usr/bin/env python
"""Keep the cross-references from paper/supplementary.tex to paper/main.tex in step.

The supplement is a separate LaTeX document (no xr package: the Word builder parses main.tex
only), so every \\ref in it that points to an object of the article, for example
"Table~\\ref{tab:coverage}" in an inherited table caption, would print "??". The supplement
therefore redefines \\ref through a small table of \\mainref{label}{number} lines between the
markers "BEGIN MAINREFS" and "END MAINREFS". This script generates that table from the labels
of main.aux, so the numbers cannot drift from the article.

Usage:
    python src/sync_supplement_refs.py           rewrite the table in paper/supplementary.tex
    python src/sync_supplement_refs.py --check   exit 1 if the table differs from main.aux

Run it after every build of paper/main.tex that changes a number, and before the final build
of the supplement.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SUPP = PAPER / "supplementary.tex"
AUX = PAPER / "main.aux"
BEGIN, END = "%% BEGIN MAINREFS", "%% END MAINREFS"


def flatten(path: Path, depth: int = 0) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if depth > 4:
        return text
    out, last = [], 0
    for m in re.finditer(r"\\input\{([^}]*)\}", text):
        inc = (path.parent / m.group(1)).resolve()
        out.append(text[last:m.start()])
        out.append(flatten(inc, depth + 1) if inc.exists() else m.group(0))
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def first_group(s: str) -> str:
    """The text of the first top-level {...} group in the already-unwrapped label value."""
    depth, start = 0, None
    for i, ch in enumerate(s):
        if ch == "{":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                return s[start:i]
    return s


def aux_labels(aux: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for line in aux.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\\newlabel\{([^}@]+)\}\{(.*)\}\s*$", line)
        if not m:
            continue
        # value is {{number}{page}{title}{anchor}{}} -> strip the outer pair, take the first group
        labels[m.group(1)] = first_group(m.group(2)).strip()
    return labels


def build_block(src: str, labels: dict[str, str]) -> tuple[str, list[str]]:
    used = set(re.findall(r"\\ref\{([^}]+)\}", src))
    defined = set(re.findall(r"\\label\{([^}]+)\}", src))
    need = sorted(used - defined)
    missing = [k for k in need if k not in labels]
    rows = [f"\\mainref{{{k}}}{{{labels[k]}}}" for k in need if k in labels]
    return "\n".join(rows), missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not AUX.exists():
        print("paper/main.aux not found: build paper/main.tex first")
        return 1
    raw = SUPP.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")
    block, missing = build_block(flatten(SUPP), aux_labels(AUX))
    i, j = text.index(BEGIN), text.index(END)
    old = text[i + len(BEGIN):j].strip("\n")
    for k in missing:
        print(f"  WARN label {k!r} is used in the supplement, defined nowhere")
    if args.check:
        ok = old == block and not missing
        print("supplement cross-reference table:", "in step with main.aux" if ok else "OUT OF STEP")
        return 0 if ok else 1
    new = text[:i + len(BEGIN)] + "\n" + block + "\n" + text[j:]
    SUPP.write_bytes(new.replace("\n", nl).encode("utf-8"))
    print(f"wrote {block.count(chr(10)) + 1 if block else 0} \\mainref lines; missing {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
