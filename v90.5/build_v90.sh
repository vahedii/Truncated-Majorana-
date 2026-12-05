#!/usr/bin/env bash
# The main text and supplement cross-reference one another with xr.
# A clean build therefore requires alternating passes to seed and refresh both aux files.
set -euo pipefail
latexmk -C v90.5_supplement.tex
latexmk -C v90.5_main.tex
latexmk -g -pdf -interaction=nonstopmode -halt-on-error v90.5_supplement.tex
latexmk -g -pdf -interaction=nonstopmode -halt-on-error v90.5_main.tex
latexmk -g -pdf -interaction=nonstopmode -halt-on-error v90.5_supplement.tex
latexmk -g -pdf -interaction=nonstopmode -halt-on-error v90.5_main.tex
