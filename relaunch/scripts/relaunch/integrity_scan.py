"""Integrity scan for PDF and DOCX files (typesetting causes of 'hidden text' and 'replaced characters' flags).

Usage: python integrity_scan.py FILE [FILE ...]   (add --json to print machine-readable rows)

PDF, per file:
  a1  invisible text: render mode 3 (ignore), fill opacity < 1, white-ish fill (all channels >= 0.95), size < 4 pt
  a2  duplicated glyphs (same character, same position within 0.2 pt) and glyph pairs whose boxes overlap > 60 %
      (ligature expansions fi/fl/ff are excluded)
  a3  (informative, not counted as a candidate) micro-kern splits: TJ adjustments of +-1 or +-2 thousandths of an em that cut a word or a number into
      fragments (pdfTeX width-rounding corrections); informative, counted as hidden-text candidates after
      the fix script removes them
  b1  letters of a non-Latin script in the text layer (Greek, Cyrillic, ...)
  b2  confusable symbols in the text layer: characters of script Common that look like ASCII or Greek
      (U+2217 asterisk operator, U+2206 increment, U+02DC, U+02C6, U+00AF, U+2218, U+223C ...), noncharacters
      (U+FFFE, U+FFFF), invisible format characters (U+200B..U+200F, U+2060, U+00AD, U+FEFF)
  The explained set (not counted): U+2212 minus, en/em dash, typographic quotes, bullets, relation and bracket
  symbols that have no ASCII look-alike (in, <=, >=, arrows, infinity, union, ceilings).

DOCX, per file (XML scan of word/*.xml):
  a1  w:vanish, w:specVanish, run colour FFFFFF (or near white), white highlight, font size < 4 pt
  b1  Greek or Cyrillic letters inside a Latin word (homoglyph pattern)
  b2  zero-width characters, soft hyphen, odd spaces (U+00A0 is reported separately, not counted), noncharacters
  info: Greek letters standing alone (math symbols), reported as 'greek_alone'
"""
import re
import sys
import json
import zipfile
import unicodedata
import collections

try:
    import fitz
except ImportError:  # pragma: no cover
    fitz = None

INVISIBLE = set(range(0x200B, 0x2010)) | {0x2060, 0x00AD, 0xFEFF, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
                                          0x2066, 0x2067, 0x2068, 0x2069, 0xFFFE, 0xFFFF}
CONFUSABLE = {0x2217, 0x2206, 0x02DC, 0x02C6, 0x00AF, 0x2218, 0x223C, 0x00B7, 0x2219, 0x2215, 0x2044, 0x2223}
EXPLAINED = {0x2212, 0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2020, 0x2021, 0x2026, 0x00A0,
             0x2208, 0x2264, 0x2265, 0x2190, 0x2192, 0x221E, 0x222A, 0x2308, 0x2309, 0x2299, 0x25E6, 0x0338,
             0x00D7, 0x00B1, 0x00B0, 0x2032, 0x2033, 0x00A7, 0x00B6}


def script_of(ch):
    n = unicodedata.name(ch, "")
    if n.startswith("GREEK"):
        return "Greek"
    if n.startswith("CYRILLIC"):
        return "Cyrillic"
    if n.startswith("LATIN"):
        return "Latin"
    if unicodedata.category(ch).startswith("L"):
        return n.split(" ")[0].title() or "Other"
    return "Common"


def scan_pdf(path):
    r = collections.OrderedDict(kind="pdf", a1=0, a2=0, a3=0, b1=0, b2=0)
    detail = collections.defaultdict(list)
    doc = fitz.open(path)
    r["pages"] = len(doc)
    for pn, page in enumerate(doc, 1):
        # a1 from the text trace
        try:
            trace = page.get_texttrace()
        except Exception:
            trace = []
        seen = {}
        for t in trace:
            col = t.get("color") or (0, 0, 0)
            if not isinstance(col, (tuple, list)):
                col = (col, col, col)
            white = len(col) >= 3 and min(col[:3]) >= 0.95
            bad = (t.get("type") == 3) or (t.get("opacity", 1.0) < 1.0) or white or (t.get("size", 12) < 4)
            for ch in t.get("chars", []):
                if not chr(ch[0]).strip():
                    continue
                if bad:
                    r["a1"] += 1
                    detail["a1"].append((pn, chr(ch[0]), t["font"], t.get("type"), col, round(t.get("size", 0), 1)))
                seen.setdefault((t["font"], round(ch[2][0] / 0.2), round(ch[2][1] / 0.2)), []).append(ch[0])
        for key, lst in seen.items():
            # several characters at one origin and font: ligature or ToUnicode expansion (one glyph); only an
            # identical character repeated at one origin with no other character there is a duplicated glyph
            if len(lst) > 1 and len(set(lst)) == 1 and chr(lst[0]) not in "fli":
                r["a2"] += 1
                detail["a2"].append((pn, "dup", chr(lst[0])))
        # a2 overlaps, b from rawdict
        chars = []
        for b in page.get_text("rawdict")["blocks"]:
            for l in b.get("lines", []):
                for s in l["spans"]:
                    for c in s["chars"]:
                        chars.append((fitz.Rect(c["bbox"]), c["c"], s["font"], tuple(round(v, 1) for v in c["origin"])))
        org = collections.Counter((c[2], c[3]) for c in chars)  # chars sharing an origin: one glyph expanded by ToUnicode
        for i in range(len(chars) - 1):
            a, b = chars[i], chars[i + 1]
            if (a[1] in "il" and i > 0 and chars[i - 1][1] in "fi" and chars[i - 1][3][1] == a[3][1]) or org[(a[2], a[3])] > 1 or org[(b[2], b[3])] > 1 or a[1] in "^~\u02c6\u02dc\u00af`-" or b[1] in "^~\u02c6\u02dc\u00af`-":
                continue  # ligature/ToUnicode expansions and accents over a base letter overlap by design
            if a[2].startswith(("CMMI", "CMSY", "CMR", "CMEX")) and a[1] in "Deltaphsigmpi" and b[1] not in " ":
                if a[1] == "i" or a[1] == "a":
                    continue  # last letter of a mapped math name (Delta, alpha, pi, sigma, theta)
            if not a[1].strip() or not b[1].strip():
                continue
            if a[3] == b[3] or a[0] == b[0] or (a[1] in "ffil" and b[1] in "filf") or "\u0338" in (a[1], b[1]):
                continue  # ligature expansions (shared box) and combining-overlay glyphs
            inter = a[0] & b[0]
            if inter.is_valid and not inter.is_empty:
                m = min(a[0].get_area(), b[0].get_area())
                if m > 0 and inter.get_area() > 0.6 * m and a[0] != b[0]:
                    # italic kerning pairs overlap a little; only report heavy overlaps
                    if inter.get_area() > 0.75 * m:
                        r["a2"] += 1
                        detail["a2"].append((pn, "overlap", a[1], b[1], a[2]))
        for rect, ch, font, _o in chars:
            o = ord(ch)
            if o < 128:
                continue
            sc = script_of(ch)
            if sc in ("Greek", "Cyrillic") or (sc not in ("Latin", "Common")):
                r["b1"] += 1
                detail["b1"].append((pn, ch, hex(o), font))
            elif o in CONFUSABLE or o in INVISIBLE or (0xFDD0 <= o <= 0xFDEF):
                r["b2"] += 1
                detail["b2"].append((pn, hex(o), unicodedata.name(ch, "?"), font))
            elif sc == "Common" and o not in EXPLAINED and unicodedata.category(ch).startswith(("S", "M")) \
                    and not (0x1D400 <= o <= 0x1D7FF):
                detail["unexplained_common"].append((pn, hex(o), unicodedata.name(ch, "?"), font))
            elif 0x1D400 <= o <= 0x1D7FF:
                r["b2"] += 1
                detail["b2"].append((pn, hex(o), "math alphanumeric", font))
        # a3 micro-kerns
        c = page.read_contents().decode("latin1")
        r["a3"] += len(re.findall(r"\)-?[12]\(", c))
    r["unexplained_common"] = len(detail["unexplained_common"])
    r["_detail"] = detail
    return r


def scan_docx(path):
    r = collections.OrderedDict(kind="docx", a1=0, a2=0, a3=0, b1=0, b2=0)
    detail = collections.defaultdict(list)
    z = zipfile.ZipFile(path)
    greek_alone = 0
    math_greek = 0
    for name in z.namelist():
        if not name.startswith("word/") or not name.endswith(".xml"):
            continue
        x = z.read(name).decode("utf-8", "ignore")
        for pat, lab in ((r"<w:vanish\b(?![^>]*w:val=\"(?:0|false)\")", "vanish"), (r"<w:specVanish\b", "specVanish"),
                         (r"<w:color\b[^>]*w:val=\"(?:FFFFFF|FEFEFE|FDFDFD|FCFCFC|FBFBFB|FAFAFA)\"", "white colour"),
                         (r"<w:highlight\b[^>]*w:val=\"white\"", "white highlight"),
                         (r"<w:shd\b[^>]*w:fill=\"FFFFFF\"[^>]*w:color=\"FFFFFF\"", "white shading")):
            for m in re.finditer(pat, x):
                r["a1"] += 1
                detail["a1"].append((name, lab))
        for m in re.finditer(r"<w:sz\b[^>]*w:val=\"(\d+)\"", x):
            if int(m.group(1)) < 8:
                r["a1"] += 1
                detail["a1"].append((name, "size<4pt", m.group(1)))
        # prose = text outside OMML equations; math = m:t runs (equation objects, editable in Word)
        math_xml = " ".join(re.findall(r"<m:t[ >][^<]*|<m:t>[^<]*", x))
        prose_xml = re.sub(r"<m:oMath\b.*?</m:oMath>", "", x, flags=re.S)
        prose_xml = re.sub(r"</w:p>", "\n", prose_xml)
        text = re.sub(r"<[^>]+>", "", prose_xml)
        mtext = re.sub(r"<[^>]+>", "", math_xml)
        for m in re.finditer(r"[A-Za-z]*[\u0370-\u03FF\u0400-\u04FF][A-Za-z\u0370-\u03FF\u0400-\u04FF]*", text):
            w = m.group(0)
            if re.search(r"[A-Za-z]", w):
                r["b1"] += 1
                detail["b1"].append((name, w))
            else:
                greek_alone += 1
        for ch in text:
            o = ord(ch)
            if o in INVISIBLE or o in CONFUSABLE or 0x1D400 <= o <= 0x1D7FF:
                r["b2"] += 1
                detail["b2"].append((name, hex(o)))
        for ch in mtext:  # inside equations only invisible characters count; Greek and operators are math symbols
            o = ord(ch)
            if o in INVISIBLE:
                r["b2"] += 1
                detail["b2"].append((name + " (math)", hex(o)))
            elif script_of(ch) == "Greek":
                math_greek += 1
    r["greek_alone_in_prose"] = greek_alone
    r["greek_in_equations"] = math_greek
    r["_detail"] = detail
    return r


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    show = "--detail" in argv
    as_json = "--json" in argv
    files = [a for a in argv if not a.startswith("--")]
    rows = []
    for f in files:
        try:
            res = scan_pdf(f) if f.lower().endswith(".pdf") else scan_docx(f)
        except Exception as e:  # report, do not hide
            res = {"error": str(e), "kind": "?"}
        res["file"] = f
        rows.append(res)
        if not as_json:
            d = res.pop("_detail", {})
            items = " ".join("%s=%s" % (k, v) for k, v in res.items() if k not in ("file",))
            print("%s  %s" % (f, items))
            if show:
                for k, v in d.items():
                    cnt = collections.Counter(tuple(map(str, t[1:4])) for t in v)
                    for kk, vv in cnt.most_common(12):
                        print("    %s %s x%d" % (k, kk, vv))
    if as_json:
        for r in rows:
            r.pop("_detail", None)
        print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
