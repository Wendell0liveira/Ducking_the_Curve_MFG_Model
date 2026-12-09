# Ducking the Curve

This repository accompanies *Ducking the Curve: A Mean Field Game Model for Household Battery Incentives*. The paper compares fixed time-of-use pricing, mean-field pricing, coordinated household batteries, and centralized storage using a Brazilian calibration.

- [Paper PDF](paper/main.pdf) and [LaTeX source](paper/main.tex)
- [Short paper PDF](ducking_the_curve_short.pdf) and [LaTeX entry point](paper/short.tex)
- [Reproduction instructions](docs/reproducibility.md) and [data sources](data/README.md)
- [Numerical results and starting points](results/README.md)
- [Poster 1](poster/main_fgv_emap.pdf) and [Poster 2](poster2/main.pdf)
- [19-slide presentation](presentation/ducking_the_curve_19_slides.pdf)
- [Tarifa Hora Certa](tarifa_hora_certa/main.pdf)

The paper uses ten residential PV capacity bands, one household exchange coefficient across battery-owning types at each ownership rate, and a Cemig B1 time-of-use tariff matched to the reference MFG bill. The dispatch model uses four ONS regions, five-minute reporting, and entropy regularization of 0.025 R$/kWh. The household solver uses 1,000 control intervals on a 141 × 141 state grid.
