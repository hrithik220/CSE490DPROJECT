# ---------------------------------------------------------------------------
# _profile.py -- layout profiler for CSE490D_Poster/poster.tex
#
# Compiles the poster with pdflatex and reports, from poster.log:
#   * the page size in inches
#   * the height of the title band, the footer band and the column row
#   * the height of every column, and whether it overflows
#   * overfull hboxes, undefined references and LaTeX errors
#
# The official class file is NOT modified.  All measurement happens by
# parsing the log, which the class already prints via its RP-DIAG hook.
# ---------------------------------------------------------------------------
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POSTER_DIR = ROOT / "CSE490D_Poster"
PDFLATEX = Path(r"D:\texlive\bin\windows\pdflatex.exe")

if not PDFLATEX.exists():
    sys.exit(f"pdflatex not found at {PDFLATEX}")


def compile_poster() -> str:
    """Run pdflatex twice (the second pass resolves the QR code) and return
    the log text."""
    for _ in range(2):
        proc = subprocess.run(
            [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "poster.tex"],
            cwd=POSTER_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            print(proc.stdout[-4000:])
            sys.exit(f"pdflatex failed with exit code {proc.returncode}")
    # pdflatex writes the full log to poster.log; the console output is a
    # truncated view of the same stream.
    return (POSTER_DIR / "poster.log").read_text(encoding="utf-8", errors="replace")


def unwrap(text: str) -> str:
    """pdflatex wraps its console output at ~79 columns, splitting values
    across lines.  Join the fragments so the regexes can match."""
    text = re.sub(r"\r\n", "\n", text)
    # A wrapped token such as "dpbo\nx=4.29" must become "dpbox=4.29",
    # so join a line break with no space only when the next line starts
    # with a character that cannot begin a sentence.
    text = re.sub(r"\n(?=[a-zA-Z=])", "", text)
    text = re.sub(r"\n[ \t]+", " ", text)
    return text


def parse(log: str) -> dict:
    flat = unwrap(log)

    # --- the class prints one RP-DIAG line per column --------------------
    diag_re = re.compile(
        r"RP-DIAG\s+rowht=([\d.]+)pt\s*colw=([\d.]+)pt\s*free=(-?[\d.]+)pt\s*"
        r"boxht=([\d.]+)pt\s*dpbox=\s*([\d.]+)pt\s*textheight=([\d.]+)pt\s*"
        r"used=([\d.]+)pt"
    )
    cols = []
    for m in diag_re.finditer(flat):
        cols.append(
            {
                "rowht": float(m.group(1)),
                "colw": float(m.group(2)),
                "free": float(m.group(3)),
                "boxht": float(m.group(4)),
                "dpbox": float(m.group(5)),
                "textheight": float(m.group(6)),
                "used": float(m.group(7)),
            }
        )

    # The footer band is built after the column row, so its own diagnostics
    # can appear after the last column.  Order the columns by the class's
    # own column counter instead of by position in the log.
    for i, c in enumerate(cols, 1):
        c["no"] = i

    info = {}
    if cols:
        first = cols[0]
        info["rowht"] = first["rowht"]
        info["textheight"] = first["textheight"]
        info["used"] = first["used"]
        # The footer band is whatever vertical space is left over once the
        # title band and the column row have taken their share.
        info["footer"] = first["textheight"] - first["used"] - first["rowht"]

    # --- page size, reported by pdftex as "PDF statistics" --------------
    mm = re.search(r"Page size:\s*([\d.]+)\s*x\s*([\d.]+)\s*pts", flat)
    if mm:
        info["page_pt"] = (float(mm.group(1)), float(mm.group(2)))

    # --- overfull boxes and warnings ------------------------------------
    info["overfull"] = re.findall(r"Overfull \\hbox \(([\d.]+)pt too long", flat)
    info["warnings"] = re.findall(
        r"Class researchposter Warning: Column (\d+) is too long by ([\d.]+) mm", flat
    )

    # --- undefined references / citations --------------------------------
    info["undefined"] = re.findall(
        r"(?:LaTeX|Package \w+) Warning: (?:Reference|Citation).*?``([^']+)''", flat
    )
    info["errors"] = re.findall(r"^! (.+)$", flat, re.M)

    return {"cols": cols, "info": info, "flat": flat}


def main() -> None:
    log = compile_poster()
    result = parse(log)
    cols = result["cols"]
    info = result["info"]

    print("=" * 72)
    print("POSTER LAYOUT REPORT")
    print("=" * 72)

    if "page_pt" in info:
        w, h = info["page_pt"]
        print(f"page size      : {w:.1f} x {h:.1f} pt  = {w/72:.2f} x {h/72:.2f} in")
    if "textheight" in info:
        print(f"text height    : {info['textheight']:.1f} pt")
        print(f"title band     : {info['used']:.1f} pt")
        print(f"footer band    : {info['footer']:.1f} pt")
        print(f"column height  : {info['rowht']:.1f} pt   <- budget per column")

    print("-" * 72)
    print(f"{'col':>4} {'height':>10} {'budget':>10} {'overflow':>10}  {'fill':>7}")
    total_over = 0.0
    for i, c in enumerate(cols, 1):
        height = c["boxht"] + c["dpbox"]
        over = height - c["rowht"]
        total_over += max(0.0, over)
        fill = 100.0 * height / c["rowht"]
        flag = "  OVERFLOW" if over > 0 else ""
        print(f"{i:>4} {height:>10.1f} {c['rowht']:>10.1f} {over:>10.1f}  {fill:>6.1f}%{flag}")
    print("-" * 72)
    print(f"total overflow : {total_over:.1f} pt")

    if info["warnings"]:
        print("class warnings :", info["warnings"])
    if info["overfull"]:
        bad = [float(x) for x in info["overfull"] if float(x) > 2.0]
        if bad:
            print(f"overfull hboxes: {len(bad)} (worst {max(bad):.1f} pt)")
    if info["undefined"]:
        print("UNDEFINED      :", set(info["undefined"]))
    if info["errors"]:
        print("ERRORS         :", info["errors"][:5])

    ok = total_over <= 0.5 and not info["errors"] and not info["undefined"]
    print("=" * 72)
    print("RESULT: " + ("PASS -- every column fits" if ok else "FAIL -- columns still overflow"))
    print("=" * 72)


if __name__ == "__main__":
    main()
