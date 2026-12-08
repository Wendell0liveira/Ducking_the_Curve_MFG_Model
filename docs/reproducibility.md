# Reproduce the paper

Use Python 3.12, Julia 1.12.6, pdfLaTeX, BibTeX, and Poppler for PDF checks. Run the commands from the repository root unless specified otherwise.

## Set up Python and Julia

Create a virtual environment. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux or macOS, then install the numerical dependencies. Julia should be on PATH. Set the `JULIA` environment variable to use a specific executable.

```sh
python -m venv .venv
```

```sh
python -m pip install -r requirements-operator.txt
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

## Build the checked-in manuscript

From `paper/`, run the following. All figures and tables required for this build are included.

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Check saved results and regenerate the numerical figures

```sh
python model_extensions/ons_operator_production/validate_ten_type_paper.py
python model_extensions/ons_operator_production/publish_ten_type_paper.py
```

The validation reads the saved 1,000-interval trajectories, verifies regional dispatch and the recorded household tolerances, and compares selected dispatches against the regional LP. It updates the study summaries and validation reports. The publication step writes a staged build and Overleaf ZIP to the core study's `publication/` directory. The manuscript in `paper/` is the release copy.

## Solve the experiments again

Set `MFG_PAPER_OUTPUT_DIR=reruns/paper` in the process environment before running the following command. For PowerShell, use `$env:MFG_PAPER_OUTPUT_DIR = "reruns/paper"`. The folder starts empty on a fresh run and can be reused to resume an interrupted run. The campaign reads the included processed inputs and numerical starting points.

```sh
python model_extensions/ons_operator_production/finish_ten_type_paper.py --parallel
```

The campaign runs the core and new-PV attachment cases, validates the results, and builds the staged paper. See [the results inventory](../results/README.md) for the study directories.
