# Report

`report.pdf` is the course report (7 pages; the limit is 8). Its source is `report.tex`.

To rebuild it, regenerate the figures first, then run LaTeX twice so the cross-references resolve:

```bash
python scripts/make_figures.py     # from the repo root; writes figures/*.pdf
cd report && pdflatex report.tex && pdflatex report.tex
```

The figures are read from `../figures/`. The only packages used are standard TeX Live ones: mathptmx, booktabs, subcaption, natbib and hyperref.

## Overleaf

`overleaf_package.zip` holds `main.tex` (the same text as `report.tex`) and the eight figure PDFs it uses, in `figures/`.
To use it, open Overleaf, choose New Project → Upload Project, and pick the zip. Overleaf's default compiler, pdfLaTeX,
builds it as is. If you edit the report or the figures here, rebuild the zip with `bash report/make_overleaf.sh`.
