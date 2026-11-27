# Numerical findings for Section 7.3

All results below reuse the saved attachment experiment. No model, preference, calibration, operator or battery input is changed. No new equilibrium is claimed.

Reference score: 0.463137578009; flatness 0.299448319904 (64.6565% of reference total), weighted ramping 0.163689258105 (35.3435%).

All profiles use exact five-minute aggregate averages. F = dt * sum((Q-mean(Q))^2); R = (2/dt) * sum(diff(Q)^2); D = F+R. R includes the weight 2. Contributions below are percentages of the reference combined score, not component-specific percentage changes.

## Full battery attachment to new PV

| PV | Method | Flatness (% reference D) | Weighted ramps (% reference D) | Combined (% reference D) | Ramps near tariff steps (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 5% | MFG | 61.0663 | 33.5018 | 94.5680 | 21.7689 |
| 5% | TOU | 58.4384 | 34.9605 | 93.3990 | 21.5964 |
| 7.5% | MFG | 57.5050 | 31.9532 | 89.4582 | 20.8003 |
| 7.5% | TOU | 51.3947 | 61.0072 | 112.4019 | 54.1657 |
| 10% | MFG | 57.3609 | 32.0589 | 89.4198 | 19.9892 |
| 10% | TOU | 49.8210 | 121.5158 | 171.3368 | 76.0096 |

The flatness contribution under full-attachment ToU at 7.5% and 10% PV is lower than in the reference. Its increased ramp contribution therefore accounts for the entire net deterioration in the combined score; the flatness improvement offsets part of that increase.
The tariff-step statistic is the share of the weighted ramping component within +/-10 minutes of 05:40, 07:00, 17:00, 18:00, 21:00 and 22:00. It describes timing concentration, not an independent causal identification.

At low attachment, residual flatness deterioration can dominate. The following table uses changes from the reference components, in percentage points of reference D, to distinguish the sources of the excess score at 10% PV.

| New PV with batteries | Flatness increment (pp) | Weighted-ramp increment (pp) | Combined deterioration (%) | Larger excess component |
| --- | ---: | ---: | ---: | --- |
| 0% | 111.8807 | 26.8137 | 138.6944 | flatness |
| 25% | 71.4626 | 19.4723 | 90.9349 | flatness |
| 50% | 36.8706 | 26.9183 | 63.7888 | flatness |
| 75% | 8.1045 | 49.1516 | 57.2561 | ramping |
| 85% | -1.7706 | 62.1854 | 60.4148 | ramping |
| 90% | -6.3586 | 69.5895 | 63.2310 | ramping |
| 100% | -14.8355 | 86.1723 | 71.3368 | ramping |

At the constrained ToU optimum at 10% PV (70.422863% attachment), flatness adds 12.935501 percentage points and weighted ramps add 43.975148; together they give the 56.910649% deterioration. Thus ramping dominates at that optimum too, while both components exceed their reference contributions.

## Exact ToU quadratic and constrained optimum

For attachment fraction a in [0,1], Q(a)=q0+a*d, d=Q(1)-Q(0). The exact score is A*a^2+B*a+C. With centered vectors z=q0-mean(q0), v=d-mean(d):
A=dt*(v dot v)+(2/dt)*(diff(d) dot diff(d)); B=2*dt*(z dot v)+(4/dt)*(diff(q0) dot diff(d)); C=D(q0). The constrained minimizer is clip(-B/(2*A),0,1).

| PV | A | B | C | Best attachment (%) | Minimum D (% reference) | Passing attachment interval (%) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 5% | 0.035451931895 | -0.166008862737 | 0.563122683504 | 100.000000 | 93.398975 | [70.991469, 100.000000] |
| 7.5% | 0.282203982286 | -0.561033581256 | 0.799405029898 | 99.402138 | 112.399721 | None |
| 10% | 0.763747370703 | -1.075705535060 | 1.105483497403 | 70.422863 | 156.910649 | None |

The coefficients include the ramp weight 2. Their separate flatness and ramp coefficients are exported in tou_quadratics.csv. The continuous ToU optimum is analytical; it is verified against every available saved ToU solution and is not presented as an additional numerical equilibrium.

## Full-attachment battery response

Positive and negative gross flows are reconstructed as (mean absolute power +/- mean signed power)/2. This preserves simultaneous charging/discharging across different households; it does not take the positive part of population mean power.

| PV | Method | Charge (kWh/household) | Discharge (kWh/household) | Peak charge (kW; hour) | Peak discharge (kW; hour) | Mean charge hour | Mean discharge hour |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| 5% | TOU | 0.183290 | 0.183127 | 0.031939; 11.916667 | 0.040032; 18.916667 | 11.062849 | 18.712942 |
| 5% | MFG | 0.171732 | 0.171553 | 0.035284; 12.250000 | 0.029366; 18.666667 | 11.598863 | 19.824958 |
| 7.5% | TOU | 0.517080 | 0.516593 | 0.090179; 11.916667 | 0.112755; 18.916667 | 11.062352 | 18.725250 |
| 7.5% | MFG | 0.483720 | 0.483045 | 0.098794; 12.250000 | 0.080366; 18.750000 | 11.598506 | 19.883892 |
| 10% | TOU | 0.850549 | 0.849714 | 0.148438; 11.916667 | 0.185273; 18.916667 | 11.063303 | 18.734844 |
| 10% | MFG | 0.794986 | 0.793473 | 0.161095; 12.250000 | 0.130211; 18.666667 | 11.597111 | 19.916741 |

Absolute population battery flows grow with the battery fleet. full_attachment_operation.csv additionally reports peaks divided by fleet power capacity, window-specific energies, terminal storage, and maximum changes in population net battery power.

## MFG equilibrium prices at full attachment

These are the authoritative 288-interval prices from dispatch.csv; resampling 1000-step display prices back to five minutes would smooth interval boundaries.

| PV | Mean price | Minimum (hour) | Maximum (hour) | Mean 09:00-16:00 | Mean 17:00-22:00 |
| --- | ---: | --- | --- | ---: | ---: |
| 5% | 1.010477 | 0.825365 (12.416667) | 1.243082 (18.583333) | 0.899982 | 1.205267 |
| 7.5% | 0.977049 | 0.784202 (12.416667) | 1.183338 (18.583333) | 0.854442 | 1.153590 |
| 10% | 0.942490 | 0.741675 (12.416667) | 1.129923 (18.583333) | 0.806612 | 1.102291 |

From 5% to 10% PV, mean full-attachment MFG price falls from 1.0105 to 0.9425 R$/kWh. The daily minimum falls from 0.8254 to 0.7417; the maximum falls from 1.2431 to 1.1299. Minima occur at 12:25 and maxima at 18:35 at all three PV levels.
The MFG energy-weighted mean charging hour remains about 11.60; ToU remains about 11.06. MFG mean discharging hour moves from 19.82 to 19.92, compared with 18.71 to 18.73 for ToU. Peak-hour and energy-weighted mean-hour statistics measure different features and are reported separately.
MFG peak population discharge rises from 0.029366 to 0.130211 kW/household as the fleet grows; divided by fleet power it falls from 34.42% to 32.85%. ToU peak population discharge rises from 0.040032 to 0.185273 kW/household, with normalized peaks 46.92% and 46.74%.
At 10% PV, the largest full-attachment ToU net-demand jump is at 21.00 h: 0.076541 kW/household. It decomposes exactly into 0.081160 battery power and -0.004619 non-storage demand. The largest five saved ToU events at that penetration all coincide with tariff boundaries.

Prices are in R$/kWh. The price and flow figures describe changes in timing and magnitude; they do not identify which dispatch constraints cause those price changes.

## Optional sizing sensitivity

Not run in this revision. The required diagnostics use existing outputs and do not require changing battery specifications. Feasibility and attachment thresholds for 1 or 1.5 kWh/kWp cannot be inferred from the 2 kWh/kWp results.
If that separate sensitivity is run, maintain gamma_k=chi/P_k^2 at its current value. With energy/power both scaled by lambda relative to the existing battery, the worker exchange_scale must be chi*lambda^2, not chi; otherwise changing power silently changes the actual preference coefficient. For 1 and 1.5 kWh/kWp, lambda is 0.5 and 0.75. All convergence and physical checks must be repeated.

## Outputs

- figures/: six vector PDF figures and PNG previews.
- shape_decomposition.csv: every saved PV/attachment/method case.
- tou_quadratics.csv/json: full coefficients, constrained optima and complete passing intervals.
- five_minute_profiles.csv: reference, no-storage, ToU and MFG profiles, authoritative MFG prices and gross battery flows.
- full_attachment_operation.csv: full numerical timing and magnitude statistics.
- largest_ramp_events.csv: five largest events in each saved case, including battery and non-storage contributions.
- validation.json: read-only input hashes, analytical checks and certificate checks.
