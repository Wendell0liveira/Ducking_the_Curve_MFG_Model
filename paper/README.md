# Ducking the Curve

[main.tex](main.tex) is the editable manuscript. [main.pdf](main.pdf) is the release PDF. See the [reproduction guide](../docs/reproducibility.md) for the LaTeX build, saved-output validation, figure generation, and a fresh numerical campaign.

[The short paper](../ducking_the_curve_short.pdf) uses the same manuscript sections and figures with a condensed appendix. To rebuild it, run these commands from this directory.

```sh
pdflatex -interaction=nonstopmode -halt-on-error -jobname=short '\def\ShortManuscript{December 9, 2026}\input{main.tex}'
bibtex short
pdflatex -interaction=nonstopmode -halt-on-error -jobname=short '\def\ShortManuscript{December 9, 2026}\input{main.tex}'
pdflatex -interaction=nonstopmode -halt-on-error -jobname=short '\def\ShortManuscript{December 9, 2026}\input{main.tex}'
```
