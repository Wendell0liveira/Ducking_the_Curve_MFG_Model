"""Rebuild the note's figures from the certified Cemig campaign."""
import json
import os
from pathlib import Path
import sys

note = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(note.parent / "model_extensions/ons_operator_production"))
os.environ["MFG_CEMIG_RESTORED_Q2"] = "1"
from render_cemig_note import pt, render_figures, run

assert run.EXCHANGE_MULTIPLIER == 2.604
assert json.loads((run.STUDY / "validation.json").read_text())["passed"]
results = json.loads((run.STUDY / "summary.json").read_text())
curves = json.loads((run.STUDY / "cost_recovery_5pct/curve_summary.json").read_text())
rows, _ = render_figures(note, results, curves)
base, tou, mfg, vpp, bess = [rows[m] for m in ("baseline", "tou", "mfg", "vpp", "bess")]
least_cost_tou = min((r for r in curves if r["method"] == "tou" and r["operator_feasible"]),
                     key=lambda r: r["common_cost"])


def saving(row):
    return base["common_cost"] - row["common_cost"]


values = {
    "picoToUReducao": pt(100 * (1 - tou["peak_load"] / base["peak_load"]), 1),
    "rampaSemBateria": pt(base["maximum_absolute_ramp"] * 100 / 60),
    "rampaToU": pt(tou["maximum_absolute_ramp"] * 100 / 60),
    "fatorRampaToU": pt(tou["maximum_absolute_ramp"] / base["maximum_absolute_ramp"], 1),
    "adesaoMenorCustoToU": str(least_cost_tou["battery_ownership"]),
    "economiaToUTotal": pt(tou["cost_saving_percent"]),
    "economiaMFG": pt(100 * saving(mfg)),
    "economiaVPP": pt(100 * saving(vpp)),
    "economiaBESS": pt(100 * saving(bess)),
    "reducaoRampaMFG": pt(100 * (1 - mfg["maximum_absolute_ramp"] / tou["maximum_absolute_ramp"]), 1),
    "fracaoEconomiaBESS": pt(100 * saving(mfg) / saving(bess), 1),
}
(note / "figuras/resultados-calibracao.tex").write_text(
    "% Gerado por figuras/gerar_comparacoes.py.\n"
    + "".join(rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in values.items()),
    encoding="utf-8",
)
