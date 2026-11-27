# Batteries attached to new PV installations

Section 7.3 replacement, November 26, 2026. The regional operator and household calibration remain Brazilian.

Current PV share: 3.62836702%. All legacy PV remains without batteries; only new systems receive storage.
The population demand marginal and legacy PV demand laws are fixed exactly. Attachment is independent of demand within each new PV size.
Exchange scale is held at 12.3471522347, the paper's 25% reference-ownership preference. It is not rescaled with new attachment.

The daily score is variance about each trajectory's own mean plus twice squared internal five-minute ramps.
Every future scenario is compared with the same current-PV no-battery score. This is an operating-shape criterion, not a capital-cost or subsidy estimate.

| PV share | Failing MFG attachment | Passing MFG attachment | ToU passing range |
| --- | --- | --- | --- |
| 5% | 78% | 78.5% | 70.991% to 100.000% |
| 7.5% | 84% | 84.5% | None |
| 10% | 89.5% | 90% | None |

Reproduce from the workspace root:

```powershell
python model_extensions/ons_operator_production/new_pv_battery_threshold.py
python model_extensions/ons_operator_production/publish_new_pv_battery_threshold.py
python model_extensions/ons_operator_production/build_paper.py
```

The main section retains the PV-axis policy comparison and adds three matched net-demand panels. The table reports MFG brackets and exact constrained ToU optima.
Each MFG marker is a fresh certified equilibrium. Straight plot segments do not substitute for a solve. The policy_plot_coordinates.csv file records each plotted coordinate and source.
The separate requirement plot remains available and compares the conservative MFG threshold with fixed 75%, 85%, 90% and 100% policies.
analysis/NUMERICAL_FINDINGS.md, CSV tables and six vector PDF figures report shape decomposition, exact ToU quadratics, equilibrium prices and gross battery flows. No new simulation or parameter change is used for these diagnostics.
ToU is exactly affine in cohort weights at the fixed tariff; independent policy solves verify this identity. Its score is quadratic, so all passing intervals are identified.
validation.json and physical_checks.json contain the independent checks. Per-case cohort inputs, full schedules, oracle requests and equilibrium certificates are retained.
source_snapshot/ and source_hashes.json preserve the implementation and inputs. before_paper.zip preserves the previous manuscript.
