# Report

`report.pdf` is the course report (7 pages; the limit is 8). Its source is `report.tex`.

To rebuild it, regenerate the figures first, then run LaTeX twice so the cross-references resolve:

```bash
python scripts/make_figures.py     # from the repo root; writes figures/*.pdf
cd report && pdflatex report.tex && pdflatex report.tex
```

The figures are read from `../figures/`. The only packages used are standard TeX Live ones: mathptmx, booktabs, subcaption, natbib and hyperref.
