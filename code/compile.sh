#!/bin/bash
# Build the paper PDF (pdflatex -> bibtex -> pdflatex x2) and the PDF of the supplementary material (pdflatex x2).  The
# two files do not need each other: build_tex.py has already written the numbers with which one cites the other.
# Prints errors, undefined references, overfull boxes and the page count of each PDF (TDSC: at most 18 pages for the
# paper, references and biographies included).
cd "${BETA_PAPER:-$(dirname "$0")/../paper}"
pdflatex -interaction=nonstopmode -no-shell-escape main.tex > build_l1.log 2>&1; bibtex main > build_bib.log 2>&1
pdflatex -interaction=nonstopmode -no-shell-escape main.tex > build_l2.log 2>&1; pdflatex -interaction=nonstopmode -no-shell-escape main.tex > build_l3.log 2>&1
grep -E "^!|Undefined|undefined|Overfull|Warning: Ref|Warning: Cit" build_l3.log | sort | uniq -c | head -40; grep -i -E "warn|error" build_bib.log | head; grep "Output written" build_l3.log
if [ -f supplement.tex ]; then
  pdflatex -interaction=nonstopmode -no-shell-escape supplement.tex > build_s1.log 2>&1
  pdflatex -interaction=nonstopmode -no-shell-escape supplement.tex > build_s2.log 2>&1
  grep -E "^!|Undefined|undefined|Overfull|Warning: Ref" build_s2.log | sort | uniq -c | head -20; grep "Output written" build_s2.log
fi
