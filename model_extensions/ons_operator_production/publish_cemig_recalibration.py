"""Publish the certified Cemig repricing study into staged manuscript sources."""

import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import cemig_recalibration as run
import analyze_cemig_recalibration as audit

np = run.np
ROOT, STUDY = run.ROOT, run.STUDY
STAGED = STUDY / "publication"
PAPER = STAGED / "paper"
NOTE = STAGED / "tarifa_hora_certa"
PAPER_ONLY = run.RESTORE_EXCHANGE_RATIO


def edit(path, update):
    original = path.read_text(encoding="utf-8")
    revised = update(original)
    if revised != original:
        path.write_text(revised, encoding="utf-8")


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def block(source, start, end, new):
    first = source.index(start)
    last = source.index(end, first)
    return source[:first] + new.rstrip() + "\n\n" + source[last:]


def existing_sources():
    def ignore(directory, names):
        allowed = {".tex", ".bib", ".sty", ".pdf", ".png", ".py", ".jl", ".md"}
        return [n for n in names if
            ((Path(directory)/n).is_file() and Path(n).suffix not in allowed)
            or n in (".codex_tmp", ".vscode", "tmp", "__pycache__")]
    names = ("paper",) if PAPER_ONLY else ("paper", "tarifa_hora_certa")
    for name in names:
        shutil.copytree(ROOT/name, STAGED/name, dirs_exist_ok=True, ignore=ignore)
    files = {str(path.relative_to(STAGED)): hashlib.sha256(path.read_bytes()).hexdigest()
             for name in names for path in (STAGED/name).rglob("*")
             if path.is_file() and (ROOT/path.relative_to(STAGED)).is_file()}
    (STAGED/"original_hashes.json").write_text(json.dumps(files, indent=2))
    if run.RESTORE_EXCHANGE_RATIO:
        previous = run.PRIOR_CEMIG/"publication"
        with zipfile.ZipFile(previous/"original_manuscripts.zip") as archive:
            for name in archive.namelist():
                path = Path(name)
                if path.parts[0] != "paper" or path.suffix not in (".tex", ".bib"):
                    continue
                if (STAGED/path).read_bytes() == (previous/path).read_bytes():
                    (STAGED/path).write_bytes(archive.read(name))


def calibration():
    factor, offset = run.FACTOR, run.OFFSET
    low, mid, high = run.CEMIG + audit.tou_shift()
    matching = json.loads((STUDY/"matching_checks.json").read_text())
    path = PAPER/"sections/06_calibration.tex"
    if run.RESTORE_EXCHANGE_RATIO:
        coefficient = run.exchange_scale(run.REFERENCE_SHARE, 25)/5.2089**2
        edit(path, lambda text: replace(text, r"\chi_f=0.112/", rf"\chi_f={run.EXCHANGE_NUMERATOR:.6f}/"))
        edit(path, lambda text: replace(text, r"\gamma_k=0.4551", rf"\gamma_k={coefficient:.4f}"))
        edit(path, lambda text: replace(text, "preference enters the household objective.",
            "preference enters the household objective. We multiply the earlier coefficient by "
            f"{run.EXCHANGE_MULTIPLIER:.3f} to preserve its ratio to the retail price spread "
            "at the precision of the calibration."))
    edit(path, lambda text: block(text, "The fixed ToU tariff uses", r"\subsection{ONS Data",
        rf"""The fixed ToU tariff uses off-peak, intermediate and peak rates of
{low:.6f}, {mid:.6f} and {high:.6f} R\$/kWh. We retain the original tariff windows
and take the differences between posts from the Cemig B1 residential
green-flag tariff \citep{{cemig2026tarifabranca}}. A common additive shift
matches the net bill at the reference no-battery exchange profile,
including PV exports, to the MFG settlement price at 3.63\% PV adoption
and 25\% battery ownership. Both prices yield a bill of
{matching['mfg_reference_bill_brl']:.4f} R\$/household/day at that exchange,
equivalent to {matching['energy_weighted_price_brl_kwh']:.6f} R\$/kWh of
net energy. The tariff is held fixed across adoption cases.

MFG and VPP share a retail settlement rule with slope {factor:.6f}
and intercept {offset:.6f} R\$/kWh, applied to the original dispatch-based
price. These coefficients map the endpoints of the earlier reference MFG
price at 25\% ownership to the Cemig off-peak and peak rates. They are
fixed before solving the new equilibria, so the resulting price ranges
can vary with adoption. The BESS minimizes the same physical dispatch
cost plus wear at matched aggregate energy and power. Its corresponding
price is evaluated ex post."""))
    edit(path, lambda text: replace(text, r"The price multiplier remains $\zeta=2.9606004068$.",
        r"The underlying dispatch normalization remains $\zeta=2.9606004068$. "
        "The retail price map is applied after the dispatch coefficients are fixed."))
    edit(path, lambda text: replace(text,
        r"""not observed regional battery shares. The common price multiplier
$\zeta=2.9606004068$ is retained for comparability with the prescribed
household tariff; model settlement signals are not regulated PLD forecasts.""",
        r"""not observed regional battery shares. The underlying dispatch uses
$\zeta=2.9606004068$ before the retail calibration. The settlement
signals are modeled household incentives."""))
    path = PAPER/"sections/03_operator_dispatch.tex"
    edit(path, lambda text: replace(text,
        r"\mathcal C(Q)&=V_\varepsilon(\bar L^{\rm oth}+MQ),",
        r"\mathcal C(Q)&=a V_\varepsilon(\bar L^{\rm oth}+MQ)+b\int_0^T Q(t)\,dt,"))
    edit(path, lambda text: replace(text,
        r"\mathcal R[Q]&=M^*\nabla_\Delta V_\varepsilon(\bar L^{\rm oth}+MQ)",
        r"\mathcal R[Q]&=aM^*\nabla_\Delta V_\varepsilon(\bar L^{\rm oth}+MQ)+b\mathbf 1"))
    edit(path, lambda text: replace(text, r"The operator $\mathcal R:\mathcal O\to H$",
        r"""The retail slope $a>0$ and intercept $b$ are fixed by the calibration.
The positive rescaling and linear load term preserve convexity.
The operator $\mathcal R:\mathcal O\to H$"""))
    edit(path, lambda text: replace(text, r"D\mathcal R[Q]=M^*\nabla_\Delta^2",
        r"D\mathcal R[Q]=aM^*\nabla_\Delta^2"))
    citation = r"""
@misc{cemig2026tarifabranca,
  author = {{Companhia Energética de Minas Gerais}},
  title = {Tarifas Vigentes: Tarifa Branca, B1 Residencial},
  year = {2026},
  howpublished = {\url{https://www.cemig.com.br/valores-e-tarifas/tarifas-vigentes/}}
}
"""
    edit(PAPER/"references.bib", lambda text: text + citation)
    edit(PAPER/"sections/07_operation_results.tex", lambda text: block(
        text, r"At 18{:}00", r"\begin{figure}",
        rf"""At 18{{:}}00 the ToU rate rises from {mid:.6f} to {high:.6f} R\$/kWh.
The common transition changes household battery operation at the posted
time. The MFG and VPP schedules follow their respective dispatch-based signals."""))


def headline_results(rows, curves, checks):
    ref = {(r["method"], r["battery_ownership"]): r for r in rows if r["pv_share"] == run.REFERENCE_SHARE}
    base, mfg, tou, vpp, bess = [ref[m, 100] for m in ("baseline", "mfg", "tou", "vpp", "bess")]
    recovery = 100*(base["common_cost"]-mfg["common_cost"])/(base["common_cost"]-bess["common_cost"])
    best = min((r for r in curves if r["method"]=="tou" and r["operator_feasible"]),
               key=lambda r:r["common_cost"])
    cost = (f"At full ownership ToU costs {tou['common_cost']:.4f} and saves "
            + rf"{tou['cost_saving_percent']:.2f}\% relative to no storage."
            if tou["operator_feasible"] else
            "At full ownership the prescribed ToU load has no feasible regional dispatch.")
    chapter = PAPER/"sections/07_penetration_results.tex"
    edit(chapter, lambda text: block(text, "At full ownership, decentralized", r"Figure~\ref{fig:penetration-demand}",
        rf"""At full ownership, MFG achieves {mfg['recovery_full_percent']:.1f}\% shape recovery
at {mfg['common_cost']:.4f} R\$/household/day. It captures {recovery:.1f}\%
of the cost reduction delivered by BESS ({bess['common_cost']:.4f},
{bess['recovery_full_percent']:.1f}\% recovery). VPP achieves
{vpp['recovery_full_percent']:.1f}\% recovery at {vpp['common_cost']:.4f}.
The lowest ToU cost on the simulated ownership grid is {best['common_cost']:.4f}
at {best['battery_ownership']}\% ownership. {cost}
Full-ownership ToU shape recovery is {tou['recovery_full_percent']:.1f}\%."""))
    edit(chapter, lambda text: block(text, "At full ownership the largest", r"Figure~\ref{fig:household-synchronization}",
        rf"""At full ownership the largest five-minute ramp reaches
{tou['maximum_absolute_ramp']:.3f} kW/household/hour under ToU and
{mfg['maximum_absolute_ramp']:.3f} under MFG, a factor of
{tou['maximum_absolute_ramp']/mfg['maximum_absolute_ramp']:.1f}."""))
    edit(chapter, lambda text: text.replace("evaluates the marginal dispatch price", "evaluates the retail-equivalent dispatch price"))
    edit(PAPER/"sections/07_mechanism_results.tex", lambda text: block(
        text, "The largest five-minute net-demand ramp", "Tariff transitions",
        rf"""The largest five-minute net-demand ramp at full ownership is
{tou['maximum_absolute_ramp']:.3f} kW/household/hour under ToU and
{mfg['maximum_absolute_ramp']:.3f} under MFG."""))
    edit(PAPER/"sections/07_mechanism_results.tex", lambda text: replace(
        text, r"\begin{figure}[!htbp]", r"\begin{figure}[H]"))
    reduction = 100*(1-mfg["maximum_absolute_ramp"]/tou["maximum_absolute_ramp"])
    edit(PAPER/"main.tex", lambda text: block(text, "On the modeled day,", r"\end{abstract}",
        rf"""On the modeled day, both pricing schemes shift solar energy toward
hours of higher demand. A fixed tariff with differentials taken from
Brazil's Tarifa Branca synchronizes battery switching at tariff transitions.
At 3.63\% PV adoption and full battery ownership among solar households,
decentralized operation reduces the largest ramp by {reduction:.1f}\% relative
to the fixed tariff and captures {recovery:.1f}\% of the operating-cost saving
achieved by centralized storage. Aggregate battery energy and power are
matched across mechanisms."""))
    edit(PAPER/"sections/08_conclusion.tex", lambda text: block(text, "The MFG price links",
        "When only new PV systems", rf"""The MFG price links household incentives to constrained regional
hydrothermal dispatch calibrated with ONS data. At current PV adoption and
full battery ownership among PV households, MFG achieves
{mfg['recovery_full_percent']:.1f}\% of BMP's shape improvement and {recovery:.1f}\% of the
BESS cost saving. It reduces the largest ramp by {reduction:.1f}\% compared
with the fixed tariff at matched aggregate energy and power."""))
    def sci(number):
        mantissa, exponent = f"{number:.2e}".split("e")
        return "$" + rf"{mantissa}\times 10^{{{int(exponent)}}}" + "$"
    with (STUDY/"same_demand_lp.csv").open(newline="") as stream:
        lp = list(csv.DictReader(stream))
    max_cost_difference = max(abs(float(row["signed_cost_difference_pct"])) for row in lp)
    max_price_mae = max(float(row["price_mae"]) for row in lp)
    edit(PAPER/"sections/appendix_results_validation.tex", lambda text: block(text,
        "All 120 method records", r"\input{tables/regularization_lp_comparison}",
        rf"""The original scenario grid yields {checks['total_records']} method records.
Dispatch is feasible in {checks['feasible_dispatch_records']} of them.
The largest MFG price residual is {sci(checks['max_mfg_price_residual'])} R\$/kWh.
The largest MFG, VPP and BESS gaps are {sci(checks['max_mfg_gap'])},
{sci(checks['max_vpp_gap'])} and {sci(checks['max_bess_gap'])} R\$/household/day.
Primal-dual checks verify the BMP solutions. We also solve the regional LP
at each of the {len(lp)} feasible final demand profiles on the reference-PV
comparison grid. The largest absolute difference in physical dispatch cost
is {max_cost_difference:.5f}\%, and the largest mean absolute price difference
after the retail transformation is {max_price_mae:.6f} R\$/kWh.
Table~\ref{{tab:regularized-results}} shows the full-ownership comparison."""))
    return ref


def make_core_figures():
    import publish_paper_weight70 as publisher
    publisher.PAPER = PAPER
    publisher.FIGURES = PAPER/"figures/results_study"
    publisher.TABLES = PAPER/"tables"
    publisher.STUDY = STUDY
    publisher.REFERENCE = STUDY/"reference"
    publisher.MECH = audit.MECHANISMS
    publisher.location = audit.location
    publisher.main(publish_attachment=False, package=False, exchange_factor=run.EXCHANGE_FACTOR)


def attachment_results():
    import new_pv_battery_threshold as attachment
    import publish_new_pv_battery_threshold as publisher
    import analyze_new_pv_attachment as diagnostics

    attachment.EXPERIMENT = run.ATTACHMENT
    attachment.location = audit.location
    attachment.CHI = run.exchange_scale(run.REFERENCE_SHARE, 25)
    for module in (publisher, diagnostics):
        module.EXPERIMENT = run.ATTACHMENT
        module.REFERENCE = STUDY/"reference"
        module.location = audit.location
        module.CHI = attachment.CHI
    diagnostics.ANALYSIS = run.ATTACHMENT/"analysis"
    diagnostics.FIGURES = diagnostics.ANALYSIS/"figures"
    publisher.PAPER = PAPER
    publisher.FIGS = run.ATTACHMENT/"figures"
    rows, checks = publisher.validate(require_original_patterns=False)
    publisher.figures(rows, policy_only=True)
    numerical = diagnostics.generate(legacy_narrative=False)
    shutil.copyfile(diagnostics.FIGURES/"01_net_demand_profiles.pdf",
                    PAPER/"figures/results_study/09_pv_net_demand_profiles.pdf")
    table = [r"\begin{table}[H]\centering\small", r"\begin{tabular}{rrrr}", r"\toprule",
             r"PV share & MFG passing bracket & Best ToU $a$ & Minimum ToU $D/D_0$ (\%)\\", r"\midrule"]
    brackets = []
    statements = []
    for s, opt in zip(attachment.FUTURE,numerical["quadratics"]):
        result = json.loads((attachment.solar_dir(s)/"thresholds.json").read_text())
        crossing = result["mfg_crossings"][0] if result["mfg_crossings"] else None
        limits = (rf"({crossing['failing_percent']:.1f}, {crossing['passing_percent']:.1f}]\%"
                  if crossing else "No crossing on grid")
        if crossing:
            brackets.append(rf"{crossing['passing_percent']:.1f}\% at {100*s:g}\% PV")
        table.append(rf"{100*s:g}\% & {limits} & {opt['optimal_attachment_percent']:.1f}\% & {opt['minimum_pct_reference']:.1f}\\")
        passing = opt["passing_intervals_percent"]
        if passing:
            intervals = ", ".join(rf"{lo:.1f}--{hi:.1f}\%" for lo,hi in passing)
            statements.append(rf"At {100*s:g}\% PV the ToU score meets the threshold over {intervals} attachment.")
        else:
            statements.append(rf"At {100*s:g}\% PV the best ToU shape score is {opt['minimum_pct_reference']:.1f}\% of the reference, above the threshold.")
    table.extend([r"\bottomrule", r"\end{tabular}",
        r"\caption{Battery attachment relative to the current-PV, no-storage shape score. A reported MFG bracket has a failing lower and passing upper endpoint. The ToU optimum is for the quadratic shape score over the unit interval.}",
        r"\label{tab:new-pv-threshold}",r"\end{table}"])
    (PAPER/"tables/new_pv_battery_threshold.tex").write_text("\n".join(table)+"\n",encoding="utf-8")
    chapter = PAPER/"sections/07_pv_growth_results.tex"
    passing_summary = f"The passing MFG endpoints are {', '.join(brackets)}. " if brackets else ""
    edit(chapter, lambda text: block(text,"Under MFG",r"\input{tables/new_pv_battery_threshold}",
        rf"""Table~\ref{{tab:new-pv-threshold}} compares the MFG crossing brackets
with the best shape score under the fixed tariff. {passing_summary}Each bracket
uses a failing and passing equilibrium at most
one percentage point apart. Under ToU, the aggregate demand is affine in the
attachment rate and the score is quadratic. """+" ".join(statements)))
    full = {(r["pv_share"],r["method"]):r for r in rows if r["attachment_percent"]==100}
    tou,mfg=full[.1,"tou"],full[.1,"mfg"]
    def percentage_change(row):
        delta = row["score_change_percent"]
        return ("improves" if delta<=0 else "worsens")+rf" the score by {abs(delta):.1f}\%"
    components = next(r for r in numerical["decomposition"] if r["pv_share"] == .1
                      and r["attachment_percent"] == 100 and r["method"] == "tou")
    ref = numerical["reference"]
    flatness = 100*ref["flatness"]/ref["score"]
    ramping = 100*ref["ramping"]/ref["score"]
    detail = rf"""Figure~\ref{{fig:new-pv-profiles}} compares the demand profiles at full
attachment. At 10\% PV, ToU {percentage_change(tou)}, and
MFG {percentage_change(mfg)}, relative to the current-PV no-storage
reference. Under ToU the flatness term falls from {flatness:.1f}\% to
{components['flatness_pct_reference_combined']:.1f}\% of the reference score,
while weighted ramping rises from {ramping:.1f}\% to
{components['ramping_pct_reference_combined']:.1f}\%.
{components['ramping_share_near_tariff_steps_pct']:.1f}\% of that ramping term
occurs within ten minutes of a tariff change."""
    if not checks["all_dispatches_feasible"]:
        detail += (" We display ToU response scores for the assumed household behavior. "
                   "The feasibility checks identify which responses can be served by the regional dispatch.")
    edit(chapter, lambda text: block(text,r"Figure~\ref{fig:new-pv-profiles}",r"\begin{figure}",detail))
    edit(PAPER/"sections/08_conclusion.tex",lambda text: block(text,"When only new PV systems",
         "The convex potential",rf"""With batteries restricted to new PV systems, the attachment comparison
gives the passing conditions in Table~\ref{{tab:new-pv-threshold}}.
At 10\% PV and full attachment, ToU {percentage_change(tou)} and MFG
{percentage_change(mfg)}. Battery requirements interact with the operating
incentives used by the new installations."""))
    chapter=PAPER/"sections/appendix_results_validation.tex"
    if run.RESTORE_EXCHANGE_RATIO:
        edit(chapter, lambda text: re.sub(
            r"\$\\chi=0\.112/\(p_0\\times0\.25\)=[\d.]+\$, and\s+\$\\gamma_k=\\chi/P_k\^2\$ for battery owners\. This is the paper's 70\\%\s+preference",
            lambda _: rf"$\chi={run.EXCHANGE_NUMERATOR:.6f}/(p_0\times0.25)={attachment.CHI:.8f}$, and "
                r"$\gamma_k=\chi/P_k^2$ for battery owners. This is the household preference",
            text, count=1))
    edit(chapter,lambda text: block(text,"All 23 positive-storage","At the fixed ToU tariff",
        rf"""The {checks['mfg_certificates']} positive-storage equilibria satisfy
the numerical price residual and fresh-response tolerances. Regional
balances, generation bounds, hourly ramps, flows, reservoir accounting
and reserves are independently reconstructed. Storage and population
balances are checked for both mechanisms."""))
    count=sum(row["dispatch_feasible"] for row in rows)
    edit(chapter, lambda text: text.replace("All\n52 new method records are dispatch-feasible.",
         f"Dispatch was feasible in {count} of {len(rows)} new method records."))
    return checks


def tex_environment():
    config=ROOT/"tmp/repro-clean-20261122/miktex-build"
    environment=os.environ.copy()
    if config.is_dir():
        environment.update(MIKTEX_USERCONFIG=str(config/"config"),
                           MIKTEX_USERDATA=str(config/"data"),
                           MIKTEX_USERINSTALL=str(Path.home()/"AppData/Roaming/MiKTeX"))
    return environment


def run_build(folder, bibliography=False):
    tex=Path("C:/Program Files/MiKTeX/miktex/bin/x64")
    environment=tex_environment()
    command=[str(tex/"pdflatex.exe"),"--disable-installer","-interaction=nonstopmode","-halt-on-error","main.tex"]
    commands = [command,[str(tex/"bibtex.exe"),"main"],command,command] if bibliography else [command,command]
    for index, args in enumerate(commands):
        build_log = folder/f"build_{index}.log"
        bibtex_pass = Path(args[0]).stem == "bibtex"
        output_path = folder/("main.bbl" if bibtex_pass else "main.pdf")
        previous_write = output_path.stat().st_mtime_ns if output_path.exists() else 0
        with build_log.open("w",encoding="utf-8") as log:
            result = subprocess.run(args,cwd=folder,env=environment,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            messages = build_log.read_text(errors="replace")
            fresh_output = (output_path.exists() and output_path.stat().st_size > 0
                            and output_path.stat().st_mtime_ns > previous_write)
            installer_warning = "no MiKTeX administrator has checked for updates" in messages
            completed = ("Database file #1:" if bibtex_pass else "Output written on main.pdf") in messages
            errors = re.search(r"^!|fatal error occurred|\(There (?:was|were) .*error message", messages, re.I|re.M)
            if not (fresh_output and installer_warning and completed and errors is None):
                result.check_returncode()
    log=(folder/"main.log").read_text(errors="replace")
    assert not re.search(r"(undefined references|Citation .* undefined|Reference .* undefined)",log,re.I)
    output=re.search(r"Output written on .*?\((\d+) pages?,", log, flags=re.S)
    assert output
    return int(output[1])


def note_generator():
    path=NOTE/"figuras/gerar_comparacoes.py"
    source = '''"""Rebuild the note's figures from the certified Cemig campaign."""
import json
from pathlib import Path
import sys

note = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(note.parent / "model_extensions/ons_operator_production"))
from render_cemig_note import render_figures, run

results = json.loads((run.STUDY / "summary.json").read_text())
curves = json.loads((run.STUDY / "cost_recovery_5pct/curve_summary.json").read_text())
render_figures(note, results, curves)
'''
    path.write_text(source, encoding="utf-8")
    edit(NOTE/"README.md", lambda text: re.sub(
        r"^- `figuras/` contém .*?$",
        "- `figuras/` contém os PDFs vetoriais, as inclusões em LaTeX e o gerador de figuras. "
        "O gerador usa a campanha recalibrada em `results/simulations/paper_cemig_price_20261129/`.",
        text, count=1, flags=re.M))
    edit(NOTE/"secoes/01-expansao-solar.tex",lambda text:text.replace(
        "VERSÃO 1.0 PARA REVISÃO", "VERSÃO 1.1 PARA REVISÃO").replace(
        "28 DE NOVEMBRO DE 2026","29 DE NOVEMBRO DE 2026"))


def paper_readme():
    document = '''# Ducking the Curve

`main.tex` is the editable manuscript and `main.pdf` is the compiled paper.
The November 29 revision uses the Cemig B1 residential Tarifa Branca price
differences and the original ToU hours. The fixed tariff matches the MFG
net reference bill. MFG and VPP use the same dispatch-based retail map,
and all comparisons match the aggregate energy and power of the batteries.

The recalibrated main runs, dense ownership curves, physical screen and
validation are in `results/simulations/paper_cemig_price_20261129/`.
The new-PV battery attachment runs are in
`results/simulations/new_pv_cemig_price_20261129/`.

Compile local edits with pdfLaTeX, BibTeX and two more pdfLaTeX passes.
Run the simulation campaign from the repository root with:

```powershell
python model_extensions/ons_operator_production/finish_cemig_recalibration.py
```

The campaign resumes saved cases, verifies the numerical results and
builds both manuscripts. The Overleaf package is
`exports/overleaf/ducking_the_curve_cemig.zip`.
'''
    if PAPER_ONLY:
        document = (document.replace("The November 29 revision", "The restored-ratio revision")
                    .replace("and all comparisons match the aggregate energy and power of the batteries.",
                             "and all comparisons match the aggregate energy and power of the batteries.\n"
                             "MFG, ToU, and VPP use the household exchange penalty multiplied by 2.604.")
                    .replace("paper_cemig_price_20261129", run.STUDY.name)
                    .replace("new_pv_cemig_price_20261129", run.ATTACHMENT.name)
                    .replace("python model_extensions", "$env:MFG_CEMIG_RESTORED_Q2='1'\npython model_extensions")
                    .replace("builds both manuscripts", "builds and verifies the paper"))
    (PAPER/"README.md").write_text(document, encoding="utf-8")


def render_review(paper_pages, note_pages):
    review=STAGED/"review"
    review.mkdir(exist_ok=True)
    environment=tex_environment()
    poppler = Path(shutil.which("pdftoppm")).with_name("pdftotext.exe")
    text_command = str(poppler) if poppler.is_file() else "pdftotext"
    builds = [("paper",PAPER,paper_pages)]
    if note_pages is not None:
        builds.append(("note",NOTE,note_pages))
    for name,folder,pages in builds:
        text=review/f"{name}.txt"
        subprocess.run([text_command,"-layout","-enc","UTF-8",str(folder/"main.pdf"),str(text)],env=environment,check=True)
        extracted=text.read_text(encoding="utf-8")
        assert len([page for page in extracted.split("\f") if page.strip()])==pages
        if name=="note":
            assert "Quanto a bateria economiza" in extracted and "Retorno simples" not in extracted
            render=[1,note_pages]
            bbox=review/"note_bbox.html"
            subprocess.run([text_command,"-bbox-layout",str(folder/"main.pdf"),str(bbox)],env=environment,check=True)
            namespace={"pdf":"http://www.w3.org/1999/xhtml"}
            for page in ET.parse(bbox).findall(".//pdf:page",namespace):
                for word in page.findall(".//pdf:word",namespace):
                    assert float(word.attrib["xMin"])>=0 and float(word.attrib["yMin"])>=0
                    assert float(word.attrib["xMax"])<=float(page.attrib["width"])+.25
                    assert float(word.attrib["yMax"])<=float(page.attrib["height"])+.25
        else:
            assert "Tarifa Branca" in extracted and "Cemig" in extracted
            effect_pages=[i+1 for i,page in enumerate(extracted.split("\f")) if
                          "Battery Attachment" in page or "Comparisons at Current PV" in page]
            render=[1,min(pages,max(effect_pages)+1)] if effect_pages else [1,3]
        subprocess.run(["pdftoppm","-f",str(render[0]),"-l",str(render[1]),"-scale-to","1200",
                        "-png",str(folder/"main.pdf"),str(review/name)],env=environment,check=True)


def activate():
    marker = STAGED/"verified_builds.json"
    checked = json.loads(marker.read_text())
    assert checked["all_optimizer_targets_met"] and (PAPER_ONLY or checked["note_pages"] == 6)
    original = json.loads((STAGED/"original_hashes.json").read_text())
    allowed = {".tex", ".bib", ".sty", ".pdf", ".png", ".py", ".jl", ".md"}
    changed = {}
    for folder in ((PAPER,) if PAPER_ONLY else (PAPER, NOTE)):
        for file in folder.rglob("*"):
            if not file.is_file() or file.suffix not in allowed:
                continue
            relative = str(file.relative_to(STAGED))
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if digest == original.get(relative):
                continue
            current = ROOT/relative
            if current.exists():
                old = hashlib.sha256(current.read_bytes()).hexdigest()
                if old == digest:
                    continue
                if old != original.get(relative):
                    raise RuntimeError(f"Local changes since staging: {current}")
            elif relative in original:
                raise RuntimeError(f"Source removed since staging: {current}")
            changed[current] = file
    changed[ROOT/"output/pdf/ducking_the_curve_regional_operator.pdf"] = PAPER/"main.pdf"
    changed[ROOT/"exports/overleaf/ducking_the_curve_cemig.zip"] = STAGED/"overleaf/ducking_the_curve_weight70.zip"
    backup=STAGED/"original_manuscripts.zip"
    if not backup.exists():
        with zipfile.ZipFile(backup, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in changed:
                if path.exists():
                    archive.write(path, path.relative_to(ROOT))
    for target, source in sorted(changed.items(), key=lambda pair: pair[0].name=="main.pdf"):
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp=target.with_suffix(target.suffix+".cemig-stage")
        shutil.copyfile(source,tmp)
        os.replace(tmp,target)
    checked["activated"]=True
    checked["updated_paths"]=sorted(set(checked.get("updated_paths", [])) |
                                    {str(path.relative_to(ROOT)) for path in changed})
    marker.write_text(json.dumps(checked,indent=2))
    print("Updated the active paper" if PAPER_ONLY else "Updated the active paper and note",flush=True)


def main(*, activate_on_success=True):
    from render_cemig_note import publish as make_note
    import publish_paper_weight70 as old_publisher

    build_marker = STAGED/"verified_builds.json"
    if build_marker.exists():
        built = json.loads(build_marker.read_text())
        assert built["all_optimizer_targets_met"] and (PAPER_ONLY or built["note_pages"] == 6)
        if activate_on_success and not built.get("activated"):
            activate()
        else:
            print("Verified manuscript builds already present", flush=True)
        return

    checks=json.loads((STUDY/"validation.json").read_text())
    assert checks["passed"] and checks["all_optimizer_targets_met"]
    dense_checks=json.loads((audit.DENSE/"validation.json").read_text())
    assert dense_checks["passed"]
    checks["cost_recovery_curves"]=dense_checks
    rows=json.loads((STUDY/"summary.json").read_text())
    curves=json.loads((audit.DENSE/"curve_summary.json").read_text())
    existing_sources()
    audit.replay(PAPER)
    make_core_figures()
    calibration()
    headline_results(rows,curves,checks)
    checks["new_pv_attachment"]=attachment_results()
    if not PAPER_ONLY:
        make_note(NOTE,rows,curves)
        note_generator()
    paper_readme()
    full_pages=run_build(PAPER, bibliography=True)
    note_pages=None if PAPER_ONLY else run_build(NOTE)
    assert PAPER_ONLY or note_pages==6,(note_pages,"Note must fit six pages")
    old_publisher.OVERLEAF=STAGED/"overleaf"
    old_publisher.overleaf_package(checks, readme=(
        "Compile main.tex using pdfLaTeX and BibTeX.\n"
        + ("This revision multiplies the household exchange penalty by 2.604 in the Cemig calibration.\n"
           if PAPER_ONLY else
           "This revision uses the November 29 Cemig calibration, including the new-PV attachment results.\n")
    ))
    render_review(full_pages,note_pages)
    build_marker.write_text(json.dumps(dict(
        paper_pages=full_pages,note_pages=note_pages,all_optimizer_targets_met=True),indent=2))
    print("Verified staged PDFs",PAPER/"main.pdf",NOTE/"main.pdf",flush=True)
    if activate_on_success:activate()


if __name__=="__main__":
    if "--activate" in sys.argv:
        activate()
    else:
        main(activate_on_success="--stage-only" not in sys.argv)
