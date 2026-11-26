"""Build submission/upload_ISPRS/: one clearly named item per Editorial Manager upload slot.

Phase 14 section D. Nothing here is invented: the manuscript PDF, Word file, highlights,
figures and flat LaTeX source are copied from submission/, which
src/make_submission_package.py already built from paper/main.tex. This script adds the two
items that folder does not hold (title page, cover letter), gives every item a slot-numbered
folder, and writes nothing into paper/, results/, tables/ or src/analysis/.

Usage:
    python src/make_upload_package.py            # build
    python src/make_upload_package.py --check    # build, then re-run the section E checks
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"
OUT = SUB / "upload_ISPRS"
TEX = ROOT / "paper" / "main.tex"

# ---------------------------------------------------------------- author facts
# Source: paper/main.tex frontmatter (read only) and progress.md user step R1.
TITLE = ("Group-aware conformal calibration for water-quality retrieval: "
         "marginal validity under random water-body assignment and the conditional "
         "coverage gap")
AFFIL = ("School of Computer Science and Engineering, Vellore Institute of Technology, "
         "Vellore, 632014, Tamil Nadu, India")
AUTHORS = [
    ("Shlok Kumar Goenka", "shlok.goenka2023@vitstudent.ac.in", False),
    ("R. Manjula", "rmanjula@vit.ac.in", True),
]
REPO = "https://github.com/shlokDS16/conformal-water-quality-gloria"
ZENODO = "10.5281/zenodo.22791748"   # concept DOI (resolves to the latest version); 22791749 is v1.0.0
# Preregistration digests (review fix M2). The first is the file with Amendments 1 to 5 as frozen before the confirmatory
# analysis (progress.md ledger, 2026-09-16); the second is computed from research/PREREGISTRATION.md (Amendments 1 to 7).
PREREG_SHA_AMEND5 = "1CE64A822B74E5801E1C804B0BB6C2E838FF0AAE831E26BED8DDC4DC458AB5E6"
SATELLITE_RELEASE_SENTENCE = ("The code and result summaries of the two satellite tests (Amendments 6 and 7) are in release v1.2.0 of "
                              "the same GitHub repository and will be archived in the next version of the Zenodo record.")


def prereg_sha_current() -> str:
    return hashlib.sha256((ROOT / "research" / "PREREGISTRATION.md").read_bytes()).hexdigest().upper()


def prereg_sentence_tex() -> str:
    return (r"The SHA256 digest of the preregistration file with Amendments 1 to 5, as frozen before the confirmatory analysis, is "
            r"\texttt{\seqsplit{" + PREREG_SHA_AMEND5 + r"}}. With Amendments 6 and 7, added for the satellite tests, it is "
            r"\texttt{\seqsplit{" + prereg_sha_current() + r"}}.")


def prereg_sentence() -> str:
    return ("The SHA256 digest of the preregistration file with Amendments 1 to 5, as frozen before the confirmatory analysis, is "
            + PREREG_SHA_AMEND5 + ". With Amendments 6 and 7, added for the satellite tests, it is " + prereg_sha_current() + ".")

COVER_LETTER = """\
28 November 2026

Clément Mallet and Qihao Weng
Editors-in-Chief
ISPRS Journal of Photogrammetry and Remote Sensing

Dear Editors-in-Chief,

We submit the manuscript "Group-aware conformal calibration for water-quality retrieval: \
marginal validity under random water-body assignment and the conditional coverage gap" for \
consideration as a \
Paper in the ISPRS Journal of Photogrammetry and Remote Sensing.

The study audits prediction intervals for chlorophyll-a, total suspended solids, colored \
dissolved organic matter absorption at 440 nm and Secchi disk depth, retrieved from in situ \
hyperspectral remote-sensing reflectance in the GLORIA compilation. Match-up databases hold \
many samples per water body, so a random split trains, calibrates and tests on the same lakes. \
We therefore hold training, calibration and test water bodies disjoint, compare eleven interval \
methods, and prove a finite-sample marginal coverage result for split conformal calibration \
that draws a single error score per calibration water body.

The work fits this journal because it is about the reliability of a remote sensing retrieval \
rather than about a new retrieval. It reports the evaluation protocol, the Sentinel-2 MSI and \
Sentinel-3 OLCI band simulations, and simulated atmospheric-correction noise calibrated on \
published ACIX-Aqua error levels, so the results speak to operational products built on those \
sensors.

Three findings matter. Native mixture density network intervals under-cover: 0.676 to 0.748 \
water-body-averaged coverage against a nominal 0.90. Group-aware conformal calibration held \
the nominal level under water-body hold-out, at 0.895 to 0.905, and the cost is width, a factor \
of 15.5 for chlorophyll-a. Conditional coverage stayed below the nominal level for every method we \
tested, including the valid ones: the worst test water body of a split received 0.468 to \
0.594, and no variant closed the gap. Marginal validity is achievable and per-water-body \
validity was not reached, so a validation report should state both.

A descriptive test on 91 Sentinel-2 match-ups, below the size we preregistered, suggests that the \
in situ calibration does not carry over to satellite reflectance: the same intervals gave \
water-body-averaged coverage of 0.611 to 0.843 for chlorophyll-a and total suspended solids on \
Sentinel-2 reflectance, against 0.909 or more on the in situ simulated reflectance of the same samples. \
The chlorophyll-a result rests on 25 match-ups in six water bodies and is not informative, and the \
bootstrap intervals for both targets contain 0.90, so we do not present the contrast as established. \
We report it as descriptive, and a second, independent test is in the Supplementary Material \
with the reason it is not interpretable. Secondary tables, figures and testing details are in a \
Supplementary PDF.

The analysis was preregistered before the confirmatory runs. None of the 16 preregistered \
tests was rejected after correction for multiple testing, and the non-inferiority test of conformal \
validity had a power of only 0.14 to 0.17, so the findings rest on effect sizes and descriptive \
components rather than on confirmatory rejections. The manuscript says so in the abstract and \
in the Results, and it keeps the results that went against our own preregistered \
expectations.

The code that reproduces every reported number except the satellite tests, the water-body \
grouping table, the split definitions and the result ledgers are public on GitHub and archived \
on Zenodo under the concept DOI 10.5281/zenodo.22791748, which resolves to the latest version. \
The code and result summaries of the satellite tests are in release v1.2.0 of the same GitHub \
repository and will be archived in the next Zenodo version. GLORIA itself is publicly \
available from PANGAEA and is cited as a dataset.

We confirm that this work is original, that it has not been published previously, and that it \
is not under consideration for publication elsewhere. Both authors have read and approved the \
submitted manuscript and agree to its submission to this journal. The research received no \
specific grant, and we declare no competing interests.

Yours sincerely,

R. Manjula
Corresponding author, on behalf of both authors
School of Computer Science and Engineering
Vellore Institute of Technology
Vellore, 632014, Tamil Nadu, India
rmanjula@vit.ac.in
"""


SUPPLEMENTARY_NOTE = """\
# Supplementary material

Two files are uploaded at the Attach/Upload Files step, both with the Editorial Manager item type
"Supplementary Material":

| File | What it holds | Where the manuscript calls for it |
|---|---|---|
| `Supplementary_Material.pdf` | the Supplementary PDF, built from `paper/supplementary.tex`: Sections S1 to S10, Tables S1 to S16, Figs. S1 to S6, Algorithms S1 and S2 | the "Supplementary Section / Table / Fig. S..." pointers in the manuscript and the cover letter |
| `Supplementary_Table_S1_point_errors.csv` | log-MAE, log-bias and log-RMSE, with MdSA, SSPB and the repeat count, for every cell Table 4 prints: water-body protocol, primary population, three sensor configurations, eight point models, four targets (63 rows). Optional: the manuscript does not cite it | Table 4 |

The PDF is produced by `python src/build_paper.py --supplement`; the CSV by `src/make_supplementary.py` from
`tables/summary.csv`, at full stored precision, with nothing recomputed. The LaTeX source of the Supplementary PDF
(`supplementary.tex`, its tables and `figS_*` figures) is in `06_LaTeX_Source/LaTeX_Source.zip` beside the manuscript source.

## Where the material sits

| Material | Where it is |
|---|---|
| Realized split sizes, statistical testing details (Holm, intersection-union, power of H2) | Supplementary Sections S1 and S2, Table S1 |
| Results at the other two nominal levels | Supplementary Section S3, Tables S2 and S3, Fig. S1 |
| Both multispectral sensors, interval scores, simulated noise sweep | Supplementary Section S4, Tables S4 to S6, Figs. S2 and S3 |
| Local calibration budget, across-seed spread, sensitivity analyses | Supplementary Section S5, Tables S7 and S8 |
| Per-water-body conditional coverage, water-body sizes, nearest-neighbor distance | Supplementary Section S6, Figs. S4 to S6 |
| Hyperparameters, implementation, algorithms | Supplementary Section S7, Algorithms S1 and S2 |
| Notation tables | Supplementary Section S8, Tables S9 and S10 |
| Sentinel-2 match-up test: other targets, the 3 h window, point accuracy, all preregistered endpoints | Supplementary Section S9, Tables S11 to S14 |
| AquaCorr-Global test (not used as evidence) | Supplementary Section S10, Tables S15 and S16 |
| Band simulation, spectral response functions, irradiance | Appendix A of the manuscript, Tables A.1 and A.2 |
| Proofs | Appendix B of the manuscript, Lemmas B.1 and B.2 |
| The water-body grouping table named in Section 2.2 | the deposit, `data/interim/wb_groups.csv` |
| Code that reproduces every reported number except the satellite tests | https://github.com/shlokDS16/conformal-water-quality-gloria |
| Code and result summaries of the satellite tests (`src/satellite/`, `results/satellite_v1/*.csv`) | the same GitHub repository, release v1.2.0; they will be archived in the next Zenodo version (not in version 1.1.0) |
| Code, derived data, splits, result ledgers, budget results | Zenodo, concept DOI 10.5281/zenodo.22791748 (latest version 1.1.0, 10.5281/zenodo.23330963) |
| Per-split result archives of the core, CV+, sensitivity and noise experiments | Zenodo version 1.0.0, 10.5281/zenodo.22791749 (unchanged; checksums in the manifest of version 1.1.0) |
| The raw GLORIA compilation (not redistributed) | PANGAEA, doi:10.1594/PANGAEA.948492 |

The Zenodo deposit is about 1.36 GiB across 13 files in the two versions, far larger than a submission system is
meant to carry, which is why it is a citation and not an upload.

## Status of the Zenodo record at submission time

The record is **public**. The concept DOI 10.5281/zenodo.22791748 resolves to the latest
version, 1.1.0 (10.5281/zenodo.23330963, published 2026-10-13), which holds the nine small files
of `release/zenodo/`. Version 1.0.0 (10.5281/zenodo.22791749, published 2026-09-16) holds the four
large result archives, which did not change; its code and ledgers predate the review fixes. Neither version holds
the satellite-test code or result summaries: those are in the GitHub release v1.2.0 and are to be archived in the
next Zenodo version, and the manuscript and cover letter say so. See `research/DATA_AVAILABILITY.md` and
`submission/ZENODO_SETUP.md`.

## If the editor asks for more

Do not build a new file. Point the editor at the GitHub repository and the Zenodo record, or
upload `submission/upload_ISPRS/06_LaTeX_Source/LaTeX_Source.zip`, which holds the complete
typesetting source of the manuscript and the Supplementary PDF.
"""


# ------------------------------------------------------------------- utilities
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_docx_metadata(path: Path) -> None:
    """Rewrite docProps/core.xml and docProps/app.xml so no name, company or tool is left.

    Reuses src/make_docx.py, which already does exactly this for the Word manuscript, so the
    whole package carries one metadata convention.
    """
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.make_docx import strip_metadata
    strip_metadata(path)


def clear_docx_metadata(d) -> None:
    """Leave no author field in the file. Checked afterwards by --check."""
    cp = d.core_properties
    cp.author = ""
    cp.last_modified_by = ""
    cp.title = ""
    cp.subject = ""
    cp.keywords = ""
    cp.category = ""
    cp.comments = ""
    cp.content_status = ""
    cp.identifier = ""
    cp.language = ""
    cp.version = ""


def new_document():
    import docx
    from docx.shared import Cm, Pt
    d = docx.Document()
    for s in d.sections:
        s.left_margin = s.right_margin = Cm(2.5)
        s.top_margin = s.bottom_margin = Cm(2.5)
    st = d.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    return d


def para(d, text: str, bold: bool = False, size: int = 12, space_after: int = 8):
    from docx.shared import Pt
    p = d.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    r.bold = bold
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    return p


def author_line(d, name: str, mark: str, space_after: int = 2):
    """One author, with the affiliation letter set as a true superscript run."""
    from docx.shared import Pt
    p = d.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(name)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    s = p.add_run(mark)
    s.font.name = "Times New Roman"
    s.font.size = Pt(12)
    s.font.superscript = True
    return p


# ------------------------------------------------------------------ title page
def write_title_page_docx(path: Path) -> None:
    d = new_document()
    para(d, "Title page", bold=True, size=14)
    para(d, TITLE, bold=True, size=13, space_after=14)

    # The Guide: "Indicate all affiliations with a lower-case superscript letter immediately
    # after the author's name", so the marker is a real superscript run, not a bare letter.
    para(d, "Authors", bold=True)
    author_line(d, "Shlok Kumar Goenka", "a")
    author_line(d, "R. Manjula", "a,*", space_after=10)

    para(d, "Affiliation", bold=True)
    aff = d.add_paragraph()
    from docx.shared import Pt as _Pt
    aff.paragraph_format.space_after = _Pt(10)
    m = aff.add_run("a")
    m.font.name = "Times New Roman"
    m.font.size = _Pt(12)
    m.font.superscript = True
    t = aff.add_run(" " + AFFIL)
    t.font.name = "Times New Roman"
    t.font.size = _Pt(12)

    para(d, "Corresponding author", bold=True)
    para(d, "* R. Manjula", space_after=2)
    para(d, AFFIL, space_after=2)
    para(d, "E-mail: rmanjula@vit.ac.in", space_after=10)

    para(d, "E-mail addresses", bold=True)
    para(d, "Shlok Kumar Goenka: shlok.goenka2023@vitstudent.ac.in", space_after=2)
    para(d, "R. Manjula: rmanjula@vit.ac.in", space_after=10)

    # ORCID (decision 2026-10-13): no ORCID block on the title page. The identifiers are
    # linked in the Editorial Manager author profiles, so no placeholder can be uploaded.

    para(d, "Declarations", bold=True)
    para(d, "Funding: This research did not receive any specific grant from funding agencies "
            "in the public, commercial, or not-for-profit sectors.", space_after=6)
    para(d, "Declaration of competing interest: The authors declare that they have no known "
            "competing financial interests or personal relationships that could have appeared "
            "to influence the work reported in this paper.", space_after=6)
    para(d, "CRediT authorship contribution statement: Shlok Kumar Goenka: Conceptualization, "
            "Methodology, Software, Formal analysis, Investigation, Data curation, "
            "Visualization, Writing - original draft. R. Manjula: Conceptualization, "
            "Supervision, Project administration, Writing - review and editing.", space_after=6)
    para(d, "Declaration of generative AI and AI-assisted technologies in the manuscript "
            "preparation process: During the preparation of this work the authors used Claude "
            "(Anthropic) in order to assist with drafting and to improve the language of the "
            "manuscript. After using this tool/service, the authors reviewed and edited the "
            "content as needed and take full responsibility for the content of the published "
            "article.", space_after=6)
    # Guide compliance G20 (2026-10-12): the Guide asks that acknowledgements are not put on the
    # title page; they stay in the manuscript, before the references.
    para(d, "Data availability: The GLORIA compilation is publicly available from PANGAEA. The "
            "code that reproduces every result reported here except the satellite tests, the water-body grouping table, "
            "the split definitions and the derived result ledgers "
            "are available on GitHub at " + REPO + " and are archived on Zenodo under the "
            "concept DOI " + ZENODO + ", which resolves to the latest version of the public "
            "record, 1.1.0. The per-split result files of the calibration-budget experiment "
            "are in that version. Those of the other four experiment sets are unchanged since "
            "version 1.0.0 and are held there (DOI 10.5281/zenodo.22791749); the manifest of "
            "version 1.1.0 lists their checksums. " + SATELLITE_RELEASE_SENTENCE + " " + prereg_sentence(), space_after=6)

    clear_docx_metadata(d)
    d.save(str(path))


TITLE_PAGE_TEX = r"""%% Title page with author details, ISPRS Journal of Photogrammetry and Remote Sensing.
%% Compiles on its own: pdflatex Title_Page.tex
%% The journal operates a single anonymized review process, so the author names also appear on
%% the manuscript itself; this file is the editable title page the submission system asks for.
\documentclass[preprint,12pt,authoryear]{elsarticle}
\usepackage{lmodern}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{xurl}
\usepackage{seqsplit}

\journal{ISPRS Journal of Photogrammetry and Remote Sensing}

\begin{document}
\begin{frontmatter}

\title{TITLE_GOES_HERE}

\author[a]{Shlok Kumar Goenka}
\ead{shlok.goenka2023@vitstudent.ac.in}

\author[a]{R. Manjula\corref{cor1}}
\ead{rmanjula@vit.ac.in}

\cortext[cor1]{Corresponding author.}

\affiliation[a]{organization={School of Computer Science and Engineering, Vellore Institute of Technology},
  city={Vellore},
  postcode={632014},
  state={Tamil Nadu},
  country={India}}

\end{frontmatter}

\section*{Corresponding author}
R. Manjula, School of Computer Science and Engineering, Vellore Institute of Technology,
Vellore, 632014, Tamil Nadu, India. E-mail: \texttt{rmanjula@vit.ac.in}.

\section*{Funding}
This research did not receive any specific grant from funding agencies in the public,
commercial, or not-for-profit sectors.

\section*{Declaration of competing interest}
The authors declare that they have no known competing financial interests or personal
relationships that could have appeared to influence the work reported in this paper.

\section*{CRediT authorship contribution statement}
\textbf{Shlok Kumar Goenka:} Conceptualization, Methodology, Software, Formal analysis,
Investigation, Data curation, Visualization, Writing - original draft.
\textbf{R. Manjula:} Conceptualization, Supervision, Project administration,
Writing - review and editing.

\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}
During the preparation of this work the authors used Claude (Anthropic) in order to assist with
drafting and to improve the language of the manuscript. After using this tool/service, the
authors reviewed and edited the content as needed and take full responsibility for the content
of the published article.

\section*{Data availability}
The GLORIA compilation of in situ hyperspectral remote-sensing reflectance and paired
water-quality measurements is publicly available from PANGAEA. The code that reproduces every
result reported here except the satellite tests, the water-body grouping table, the split definitions, the per-split
endpoint files and the derived result ledgers are available on GitHub at
\url{REPO_GOES_HERE} and are archived on Zenodo under the concept digital object identifier
(DOI) \texttt{ZENODO_GOES_HERE}, which resolves to the latest version of the public record.
SATELLITE_GOES_HERE
PREREG_GOES_HERE

\end{document}
"""


def write_title_page_tex(path: Path) -> None:
    src = (TITLE_PAGE_TEX
           .replace("TITLE_GOES_HERE", TITLE)
           .replace("REPO_GOES_HERE", REPO)
           .replace("ZENODO_GOES_HERE", ZENODO)
           .replace("SATELLITE_GOES_HERE", SATELLITE_RELEASE_SENTENCE)
           .replace("PREREG_GOES_HERE", prereg_sentence_tex()))
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(src)


# ----------------------------------------------------------------- cover letter
def write_cover_letter_txt(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(COVER_LETTER)


def write_cover_letter_docx(path: Path) -> None:
    d = new_document()
    blocks = [b for b in COVER_LETTER.split("\n\n")]
    for b in blocks:
        b = b.strip("\n")
        if not b:
            continue
        if "\n" in b:
            # address blocks and the signature: one paragraph per line, tight spacing
            for i, line in enumerate(b.split("\n")):
                para(d, line, space_after=(8 if i == len(b.split("\n")) - 1 else 0))
        else:
            para(d, " ".join(b.split()), space_after=10)
    clear_docx_metadata(d)
    d.save(str(path))


def cover_letter_word_count() -> int:
    """Words of the letter body only: the date, address block and signature are excluded."""
    body = COVER_LETTER.split("Dear Editors-in-Chief,", 1)[1]
    body = body.split("Yours sincerely,", 1)[0]
    return len(body.split())


# ------------------------------------------------------------------- the build
def copy_tree(src: Path, dst: Path) -> list[Path]:
    dst.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(src.iterdir()):
        if p.is_file():
            shutil.copy2(p, dst / p.name)
            out.append(dst / p.name)
    return out


def add_supplement_source(dst: Path) -> list[Path]:
    """Flatten paper/supplementary.tex (review fix M4): \\input tables and \\includegraphics figures are copied beside it.

    supplementary.tex shares refs.bib with main.tex; its cross-references to the article are a literal \\mainref table,
    so it compiles on its own (pdflatex, bibtex, pdflatex, pdflatex on supplementary.tex).
    """
    tex = ROOT / "paper" / "supplementary.tex"
    raw = tex.read_text(encoding="utf-8")
    written: list[Path] = []

    def fi(m):
        src = (tex.parent / m.group(1)).resolve()
        shutil.copy2(src, dst / src.name)
        written.append(dst / src.name)
        return "\\input{%s}" % src.name

    def fg(m):
        src = (tex.parent / m.group(2)).resolve()
        shutil.copy2(src, dst / src.name)
        written.append(dst / src.name)
        return "\\includegraphics%s{%s}" % (m.group(1) or "", src.name)

    new = re.sub(r"\\input\{([^}]*)\}", fi, raw)
    new = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}", fg, new)
    with (dst / "supplementary.tex").open("w", encoding="utf-8", newline="") as f:
        f.write(new)
    written.append(dst / "supplementary.tex")
    bbl = ROOT / "paper" / "supplementary.bbl"
    if bbl.exists():
        shutil.copy2(bbl, dst / bbl.name)
        written.append(dst / bbl.name)
    return written


def build() -> None:
    # Only the numbered upload-slot folders are rebuilt. HOW_TO_SUBMIT.md and the two notes at
    # the top level are hand-written prose and are never deleted by this script.
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("01_Cover_Letter", "02_Title_Page", "03_Manuscript", "04_Highlights",
                 "05_Figures", "06_LaTeX_Source", "07_Supplementary"):
        if (OUT / name).exists():
            shutil.rmtree(OUT / name)
    # REVIEW_final F3: the package used to carry a pointer folder saying there was nothing to
    # upload, while the note under Table 5 promised a supplementary CSV. The file is produced now,
    # so the pointer folder is replaced by a real supplementary slot.
    if (OUT / "07_Supplementary_pointer").exists():
        shutil.rmtree(OUT / "07_Supplementary_pointer")

    # 01 cover letter
    d = OUT / "01_Cover_Letter"
    d.mkdir()
    write_cover_letter_docx(d / "Cover_Letter.docx")
    write_cover_letter_txt(d / "Cover_Letter.txt")

    # 02 title page
    d = OUT / "02_Title_Page"
    d.mkdir()
    write_title_page_docx(d / "Title_Page.docx")
    write_title_page_tex(d / "Title_Page.tex")

    # 03 manuscript
    d = OUT / "03_Manuscript"
    d.mkdir()
    shutil.copy2(SUB / "Manuscript_review.pdf", d / "Manuscript.pdf")
    shutil.copy2(SUB / "Manuscript.docx", d / "Manuscript.docx")

    # 04 highlights
    d = OUT / "04_Highlights"
    d.mkdir()
    shutil.copy2(SUB / "Highlights.docx", d / "Highlights.docx")
    shutil.copy2(SUB / "Highlights.txt", d / "Highlights.txt")

    # every .docx written or copied above gets the same empty core.xml and app.xml
    for p in sorted(OUT.rglob("*.docx")):
        strip_docx_metadata(p)

    # 05 figures. The numbered Figure_N files come from submission/figures/, which
    # make_submission_package.py builds by mapping each figure to its PRINTED number. The
    # graphical abstract has no printed number - it is a separate Editorial Manager upload slot -
    # so it is not in that folder and is copied straight from figures/. Without this it would be
    # deleted on every rebuild of the package.
    copy_tree(SUB / "figures", OUT / "05_Figures")
    for name in ("graphical_abstract.pdf", "graphical_abstract.png"):
        src = ROOT / "figures" / name
        if src.exists():
            shutil.copy2(src, OUT / "05_Figures" / name)
        else:
            print(f"  note: {name} not found in figures/; the graphical-abstract slot is empty")

    # 06 LaTeX source, flat, plus a single archive for the LaTeX upload item
    d = OUT / "06_LaTeX_Source"
    files = copy_tree(SUB / "latex_source", d)
    files += add_supplement_source(d)
    zpath = OUT / "06_LaTeX_Source" / "LaTeX_Source.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            z.write(p, p.name)

    # 07 supplementary material
    d = OUT / "07_Supplementary"
    d.mkdir()
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.make_supplementary import OUT as SUPP_CSV, build as build_supp
    build_supp(ROOT / "tables" / "summary.csv", SUPP_CSV)
    shutil.copy2(SUPP_CSV, d / SUPP_CSV.name)
    # review fix M4: the Supplementary PDF is the Supplementary Material file the manuscript points to
    shutil.copy2(ROOT / "paper" / "supplementary.pdf", d / "Supplementary_Material.pdf")
    (d / "Supplementary_Material.md").write_text(SUPPLEMENTARY_NOTE, encoding="utf-8", newline="")

    print("built", OUT)
    print("cover letter body words:", cover_letter_word_count())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    build()
    if a.check:
        import subprocess
        subprocess.run(["python", str(ROOT / "src" / "check_upload_package.py")], cwd=ROOT)


if __name__ == "__main__":
    main()
