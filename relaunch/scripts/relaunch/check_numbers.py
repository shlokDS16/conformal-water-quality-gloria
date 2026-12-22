"""Number check for the RSE manuscript.

Convention (documented in DRAFT2_REPORT.md):
  % key: K1; K2; flow:S2.scenes     directive on the SAME line (after the text) or on the line(s) ABOVE a line.
  % allow: 20, 0.85                 extra tokens allowed on the target line (method constants, counts not in the ledger).
A directive on its own line applies to the next non-comment, non-empty line (consecutive directive lines accumulate).
A directive after text applies to that line only.
For every target line, each decimal token (e.g. 0.622, -1.358) must equal est, lo, hi (or n_reps) of one of the
listed keys at the printed precision (round half up or half even), the sign being compared first and, if the text
token carries no explicit minus sign, the absolute value being accepted as well (prose such as "lowered by 0.62").
Integer tokens of at least two digits (not years, not inside words or commands) are checked on lines that carry a
`flow:` key, or against est/lo/hi/n_reps of ledger keys as integers.
Keys: ledger_core.csv key, or flow:<step>.<column> from results/relaunch_r4a2/figdata/flow_counts.csv.
Exit code 1 on any mismatch, missing key, or unmatched token.
"""
import csv
import re
import sys
from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "results/relaunch_r4a2/ledger_core.csv"
FLOW = ROOT / "results/relaunch_r4a2/figdata/flow_counts.csv"
MS = ROOT / "submission/RSE/manuscript"
FILES = sorted((MS / "sections").glob("*.tex")) + sorted((MS / "tables").glob("*.tex")) + [MS / "main.tex", MS / "highlights.tex", MS / "supplement.tex"] + sorted((MS / "supp").glob("*.tex"))
GLOBAL_ALLOW = {"0.85", "0.95", "0.90", "0.9", "0.70", "0.05", "0.1", "0.5", "0.0215", "0.01", "0.99"}

DEC = re.compile(r"(?<![\w.\\])(-?)(\d+\.\d+)(?![\w])")
INT = re.compile(r"(?<![\w.\\{=-])(\d{2,})(?![\w.])")


def load_ledger():
    out = {}
    with open(LEDGER, newline="") as f:
        for r in csv.DictReader(f):
            vals = []
            for c in ("est", "lo", "hi", "n_reps", "p"):
                try:
                    vals.append(float(r[c]))
                except (ValueError, TypeError):
                    pass
            out[r["key"]] = vals
    return out


def load_flow():
    out = {}
    with open(FLOW, newline="") as f:
        for r in csv.DictReader(f):
            for c in ("scenes", "rows", "water_bodies", "excluded_vs_previous"):
                if r[c] != "":
                    out[f"flow:{r['step']}.{c}"] = [float(r[c])]
    return out


def rounds(v, p):
    d = Decimal(repr(v))
    q = Decimal(1).scaleb(-p)
    return {str(d.quantize(q, ROUND_HALF_UP)), str(d.quantize(q, ROUND_HALF_EVEN))}


def split_comment(line):
    """return (text, comment) splitting at the first unescaped %"""
    m = re.search(r"(?<!\\)%", line)
    if not m:
        return line, ""
    return line[: m.start()], line[m.end():]


def parse_dir(comment):
    keys, allow = [], set()
    for part in re.split(r"(?=\b(?:key|allow):)", comment):
        part = part.strip()
        if part.startswith("key:"):
            keys += [k.strip() for k in part[4:].split(";") if k.strip()]
        elif part.startswith("allow:"):
            allow |= {a.strip() for a in part[6:].split(",") if a.strip()}
    return keys, allow


def main():
    led, flow = load_ledger(), load_flow()
    allv = {**led, **flow}
    errors, nchecked, nlines, unused, unkeyed = [], 0, 0, [], []
    for fp in FILES:
        if not fp.exists():
            continue
        lines = fp.read_text(encoding="utf-8").splitlines()
        pend_keys, pend_allow = [], set()
        for i, line in enumerate(lines, 1):
            text, comment = split_comment(line)
            keys, allow = parse_dir(comment) if comment else ([], set())
            has_text = bool(text.strip())
            if not has_text:
                if keys or allow:
                    pend_keys += keys
                    pend_allow |= allow
                continue
            ks = pend_keys + keys
            al = pend_allow | allow
            pend_keys, pend_allow = [], set()
            if not ks:
                if "\\begin{" in text:
                    continue
                tt = re.sub(r"\\[A-Za-z]+(\[[^\]]*\])?(\{[^}]*\})?", " ", text)
                for m in DEC.finditer(tt):
                    if m.group(2) not in GLOBAL_ALLOW and m.group(2) not in al:
                        unkeyed.append(f"{fp.name}:{i}: {m.group(1)}{m.group(2)}")
                continue
            nlines += 1
            vals = []
            isflow = any(k.startswith("flow:") for k in ks)
            used = set()
            for k in ks:
                if k not in allv:
                    errors.append(f"{fp.name}:{i}: key not found: {k}")
                    continue
                vals.append((k, allv[k]))
            # strip commands/labels/cites before tokenising
            t = re.sub(r"\\(label|ref|eqref|cite[a-z]*|includegraphics|input|IfFileExists|graphicspath)\*?(\[[^\]]*\])?\{[^}]*\}", " ", text)
            t = re.sub(r"\\[A-Za-z]+", " ", t)
            for m in DEC.finditer(t):
                sign, tok = m.group(1), m.group(2)
                full = sign + tok
                if tok in GLOBAL_ALLOW or full in al or tok in al:
                    continue
                p = len(tok.split(".")[1])
                ok = False
                for k, vs in vals:
                    for v in vs:
                        cand = rounds(v, p)
                        want = {full, tok} if not sign else {full}
                        # sign-aware: written -0.622 must equal est rounded; unsigned token may equal abs
                        c2 = cand | {c.lstrip("-") for c in cand} if not sign else cand
                        if (sign and full in cand) or (not sign and (tok in cand or tok in {c.lstrip('-') for c in cand})):
                            ok = True
                            used.add(k)
                    if ok:
                        break
                nchecked += 1
                if not ok:
                    errors.append(f"{fp.name}:{i}: number {full} not matched by keys {[k for k,_ in vals]}")
            for m in INT.finditer(t):
                tok = m.group(1)
                if tok in al or re.fullmatch(r"(19|20)\d\d", tok):
                    continue
                n = float(tok)
                ok = any(n in vs for _, vs in vals)
                if ok:
                    used |= {k for k, vs in vals if n in vs}
                    nchecked += 1
                elif isflow:
                    nchecked += 1
                    errors.append(f"{fp.name}:{i}: integer {tok} not matched by keys {[k for k,_ in vals]}")
            for k, _ in vals:
                if k not in used:
                    unused.append(f"{fp.name}:{i}: key not used by a printed number: {k}")
    print(f"lines checked: {nlines}; numbers checked: {nchecked}; errors: {len(errors)}; unused keys: {len(unused)}")
    for e in errors:
        print("ERROR", e)
    if "-v" in sys.argv:
        for u in unused:
            print("WARN", u)
    print(f"decimal numbers on lines without a key: {len(unkeyed)}")
    if "-u" in sys.argv:
        for u in unkeyed:
            print("UNKEYED", u)
    print("number checks:", "pass" if not errors else "fail")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
