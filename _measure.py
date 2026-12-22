"""Compile the poster and report per-column heights vs the available row height.

Usage:  python _measure.py [path-to-poster.tex]
Prints rowht, each column's content height, and the overflow per column.
"""
import os
import re
import subprocess
import sys

TEXLIVE = r"D:\texlive\bin\windows"
POSTER = sys.argv[1] if len(sys.argv) > 1 else \
    r"c:\Users\Hp\Downloads\poster490hrithik\CSE490D_Poster\poster.tex"
D = os.path.dirname(POSTER)

env = dict(os.environ)
env["PATH"] = TEXLIVE + os.pathsep + env["PATH"]

subprocess.run(
    [os.path.join(TEXLIVE, "pdflatex.exe"), "-interaction=nonstopmode",
     os.path.basename(POSTER)],
    cwd=D, env=env, capture_output=True)

log = open(os.path.join(D, "poster.log"), encoding="utf-8", errors="ignore").read()
m = re.search(r"RP-DIAG rowht=([\d.]+)pt", log)
rowht = float(m.group(1)) if m else 0.0
heights = [round(float(x)) for x in re.findall(r"boxht=([\d.]+)pt", log)]
over = [round(h - rowht) for h in heights]
errs = re.findall(r"^! (.+)$", log, re.M)

print(f"rowht = {rowht:.0f}pt   capacity/column")
print(f"columns      : {heights}")
print(f"overflow     : {over}")
print(f"total excess : {round(sum(over))}pt")
if errs:
    print("ERRORS:", errs[:5])
