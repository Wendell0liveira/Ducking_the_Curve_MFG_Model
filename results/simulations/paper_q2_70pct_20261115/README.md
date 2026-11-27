# Active paper: seventy-percent household exchange weight

The active operating study uses 0.7 times every original household q^2
coefficient: chi_f=0.112/(reference_PV_share*f), gamma_k=chi_f/P_k^2.
It contains 120 method records in the union of all published operating
scenarios: 27 MFG equilibria, 18 ToU cases, 16 VPP corrections, 16 BESS,
16 BMP and 27 no-battery baselines. MFG and VPP are recomputed. Certification and any explicitly qualified
supporting attempts are recorded in validation.json and qualified_optimizers.json.
The BESS and BMP objectives contain no household q^2 term; they are freshly
solved and certified. Every method retains the original
physical operator, grids, battery sizing, demand laws and PV.


The fixed ToU tariff adds 0.4364980492201643 R$/kWh to its base rates.
The resulting rates are 0.8864980492201643, 1.1364980492201642 and
1.4364980492201642 R$/kWh in all 18 ToU cases. The uplift matches
the no-battery population net bill to the accepted reference MFG price
at 25% ownership.

All 59 optimizer certificates, including all 16 VPP cases, meet their original targets.
No supporting optimizer case remains unconverged.

The main results include seven figures and two PV-growth comparison tables.
The Overleaf package contains the active manuscript and its referenced figures.
The same illustrative household and demand path are retained. Complete VPP
policies are assigned for the day, without feedback averaging.

Dispatch feasibility and any infeasibility witnesses are reported in
validation.json and infeasible_cases.json. All 25 additional high-PV
feasibility LPs and absorption diagnostics are also freshly solved.

Reproduce scientific results and publication:
python model_extensions/ons_operator_production/finish_paper_weight70.py
Then build and review:
python model_extensions/ons_operator_production/build_paper.py
python model_extensions/ons_operator_production/qa_pdf.py

Scenario logs, status, inputs, optimizer certificates, independent checks,
source snapshots and hashes remain here. before_paper.zip preserves the
publication before this revision; the historical original-weight simulations
remain intact in their original directories. --publish-only regenerates the
manuscript from already certified results. The Overleaf source is synchronized.


Figures 11 and 12 illustrate the same medium-PV household path, selected
from the saved matched paths by the daily PV-generation-to-demand ratio
closest to 90%. The selection uses demand and PV before viewing battery
responses. Its daily demand is 23.213868 kWh and PV generation is
20.816163 kWh (89.6712% coverage). Details and physical replay checks
are recorded in agent_validation.json.
