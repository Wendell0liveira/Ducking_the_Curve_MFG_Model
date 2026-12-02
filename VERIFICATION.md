# Verification of the Cemig release

Run `python reproduce.py verify` to check the release hashes, the common
tariff shift and matching reference net bills, 120 accepted method records,
and the 100 dense ownership results. The check also verifies the attachment
study's 58 feasible method records and 26 MFG certificates, the three failing
and passing MFG brackets, the diagnostic input hashes and the 56 plotted
supplementary cost coordinates. The archived tariff and cost–recovery figures are compared
byte for byte with the corresponding manuscript figures.

The standalone LaTeX archive builds the revised manuscript without undefined
citations or references. The figure command regenerates six figures from the
saved campaign data. The attachment-cost command recomputes 18 positive-storage
ToU dispatches, adds household battery wear and compares all plotted cost
coordinates with the archived CSV. It checks the regional balance,
stationarity and reserve margin at every recomputed dispatch.

The two studies' `validation.json` files record the production audits.
The main study includes the same-demand LP comparisons, and the new-PV study
includes the per-case dispatch feasibility evidence and the score diagnostics.
The archived manuscript gives the corresponding numerical tolerances.
