"""Regenerate the six-page note's figures and numerical prose from the new study."""

import json
from pathlib import Path
import re

import cemig_recalibration as run
from reporting import average

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.interpolate import PchipInterpolator

np = run.np
P = run.REFERENCE_SHARE
HOURS = np.arange(288)/12
GREEN, COPPER, BLUE, GRAY = "#00675D", "#A94824", "#456C91", "#58696C"
TRANSITIONS = run.WINDOW_STARTS[1:]


def pt(number, digits=2):
    return f"{number:.{digits}f}".replace(".", ",")


def figure(rows, cols, height, sharex=False):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#879497"})
    fig, all_axes = plt.subplots(rows, cols, figsize=(6.35, height), sharex=sharex,
                                 squeeze=False, layout="constrained")
    axes = all_axes.ravel()
    for ax in axes:
        ax.grid(axis="y", color="#d6dedc", linewidth=.5)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    return fig, axes


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=9, fontweight="bold", color="#192e32")


def clock(ax):
    ax.set(xlim=(0, 24), xticks=[0, 6, 12, 18, 24], xticklabels=["0h", "6h", "12h", "18h", "24h"])


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf")
    plt.close(fig)


def tr(pct, method):
    return run.paper.loadcsv(run.path_for(P, pct)/method/"trajectory.csv")


def demand(pct, method):
    a = tr(pct, method)
    return average(a["Q"], a["hour"])


def household(folder):
    case = run.STUDY/"mechanisms/pvowner25pct/small_pv_battery"
    prices = {m: tr(25, m)[field] for m, field in [("mfg","market_price"), ("tou","signal")]}
    hours = tr(25, "mfg")["hour"]
    dt = .024
    samples = np.loadtxt(case/"demand_paths.csv", delimiter=",")[:, :-1]
    solar = run.paper.loadcsv(run.ROOT/"data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv")
    generation = solar["gbar_kw_per_kwp_hourly_mean"]
    pv = 2.9946*np.maximum(0., PchipInterpolator(np.r_[solar["hour"],24],
                np.r_[generation,generation[0]])(hours))
    sample = int(np.argmin(np.abs(pv.sum()/samples.sum(axis=1)-.9)))
    flow = samples[sample] - pv
    power = {m: np.loadtxt(case/m/"sample_power.csv", delimiter=",")[sample] for m in prices}
    state = np.r_[0.,dt*np.cumsum(power["mfg"])]
    price = prices["mfg"]
    bills = [float(dt * (price @ exchange)) for exchange in
             (samples[sample], flow, flow + power["mfg"])]
    savings = [None, bills[0] - bills[1], bills[1] - bills[2]]
    labels = ["Sem painéis e sem bateria", "Com painéis", "Com painéis e bateria"]
    table = []
    for label, bill, saving in zip(labels, bills, savings):
        value = "---" if saving is None else pt(saving)
        table.append(rf"{label} & {pt(bill)} & {value}\\")
    (folder/"conta-residencial.tex").write_text(
        "\\newcommand{\\linhasConta}{%\n"+"\n".join(table)+"}\n", encoding="utf-8")
    assert np.min(state) > -1e-9 and np.max(state) <= 5.9892+1e-9
    fig, (rate, demand_ax, battery) = figure(3, 1, 3.35, sharex=True)
    rate.plot(hours, prices["mfg"], color=GREEN, lw=1.35)
    title(rate, "Preço de equilíbrio (R$/kWh)")
    demand_ax.axhline(0, color="#879497", lw=.65)
    demand_ax.plot(hours, flow, "--", color=GRAY, lw=1, label="Só painéis")
    demand_ax.plot(hours, flow+power["mfg"], color=GREEN, lw=1.15, label="Painéis + bateria")
    demand_ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=8)
    title(demand_ax, "Demanda líquida da residência (kW)")
    battery.plot(np.r_[hours,24], state, color=GREEN, lw=1.25)
    battery.fill_between(np.r_[hours,24], state, color=GREEN, alpha=.12)
    title(battery, "Energia armazenada (kWh)")
    clock(battery)
    save(fig, folder, "operacao-residencial-artigo")
    return {m: (float(prices[m].min()),float(prices[m].max()),-float(dt*prices[m]@power[m]))
            for m in prices}


def aggregate(folder, rows, curves):
    base = rows["baseline"]
    colors = [COPPER, "#C97E3E", "#987151"]
    fig, (ax,) = figure(1,1,1.62)
    for time in TRANSITIONS:
        ax.axvline(time, color="#ccd5d3", lw=.72, zorder=1)
    ax.plot(HOURS,100*demand(100,"baseline"), "--", color=GRAY, lw=1, label="Sem bateria")
    for pct,color in zip((25,50,100), colors[::-1]):
        ax.plot(HOURS,100*demand(pct,"tou"),color=color,lw=1.2,label=f"{pct}%")
    clock(ax)
    ax.legend(loc="lower right",ncol=4,frameon=False,fontsize=7)
    title(ax,"Demanda líquida (MW por 100 mil domicílios)")
    save(fig,folder,"demanda-agregada-cemig")
    fig, (ax,) = figure(1,1,1.35)
    x = [0]+[r["battery_ownership"] for r in curves]
    ramp = [base["maximum_absolute_ramp"]]+[r["maximum_absolute_ramp"] for r in curves]
    ax.plot(x,np.asarray(ramp)*100/60,marker=".",ms=4,color=COPPER)
    ax.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel="Adesão entre casas solares (%)")
    title(ax,"Maior rampa (MW/min por 100 mil domicílios)")
    save(fig,folder,"rampas-e-adesao-cemig")
    fig, axes = figure(1,2,1.53)
    for ax,label,y in zip(axes,["Custo (R$ por domicílio no dia)","Forma da curva (sem baterias = 1)"],
        [[base["common_cost"]]+[r["common_cost"] if r["common_cost"] is not None else np.nan for r in curves],
         [1.]+[r["shape_stress"]/base["shape_stress"] for r in curves]]):
        ax.plot(x,y,marker=".",ms=3,color=COPPER)
        ax.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel="Adesão entre casas solares (%)")
        title(ax,label)
    save(fig,folder,"custo-e-forma")
    fig,(ax,) = figure(1,1,1.30)
    for method,color,label in [("tou",COPPER,"Postos fixos"),("mfg",GREEN,"Equilíbrio")]:
        a = tr(100,method)
        ax.step(a["hour"],a["signal"],where="post",lw=1.12,color=color,label=label)
    clock(ax)
    ax.legend(loc="upper left",ncol=2,frameon=False,fontsize=8)
    title(ax,"Preço para a família (R$/kWh)")
    save(fig,folder,"precos-coordenacao")
    fig,(ax,) = figure(1,1,1.6)
    for method,color,label,style in [("tou",COPPER,"Postos fixos","--"),
             ("mfg",GREEN,"MFG","-")]:
        ax.plot(HOURS,100*demand(100,method),style,color=color,lw=1.22,label=label)
    clock(ax)
    ax.legend(loc="lower right",ncol=4,frameon=False,fontsize=8)
    title(ax,"Demanda líquida (MW por 100 mil domicílios)")
    save(fig,folder,"coordenacao-da-frota-cemig")
    fig,(ax,) = figure(1,1,1.55)
    for method,color,style in [("mfg",GREEN,"-"),("vpp","#917144",":"),("bess",BLUE,"--")]:
        ax.plot(HOURS,100*demand(100,method),style,color=color,lw=1.3,label=method.upper())
    clock(ax)
    ax.legend(loc="lower right",ncol=3,frameon=False,fontsize=8)
    title(ax,"Demanda líquida (MW por 100 mil domicílios)")
    save(fig,folder,"demanda-mfg-vpp-bess")


def render_figures(note, records, all_curves):
    folder = note/"figuras"
    rows = {r["method"]:r for r in records if r["pv_share"]==P and r["battery_ownership"]==100}
    curves = [r for r in all_curves if r["method"]=="tou"]
    prices = household(folder)
    aggregate(folder, rows, curves)
    for name,new in [("02-demanda-agregada","demanda-agregada-cemig"),
            ("03-rampas-e-adesao","rampas-e-adesao-cemig"),("04-coordenacao-da-frota","coordenacao-da-frota-cemig")]:
        (folder/f"{name}.tex").write_text(
            r"{\centering\includegraphics[width=.94\linewidth]{figuras/"+new+r".pdf}\par}"+"\n",encoding="utf-8")
    return rows, prices


def publish(note, records, all_curves):
    rows, prices = render_figures(note, records, all_curves)
    section = note/"secoes/02-economia-residencial.tex"
    text = section.read_text(encoding="utf-8")
    start,end = text.index("Simulamos a mesma"),text.index(r"\begin{center}")
    text = text[:start]+(
        "Simulamos a mesma casa com o preço de equilíbrio da figura e com a tarifa de postos "
        "fixos do artigo. Essa tarifa mantém os horários do experimento e usa os diferenciais "
        "da Tarifa Branca da Cemig. A bateria adapta sua operação a cada sinal. [1, 9]\n\n")+text[end:]
    for method,label,pattern in [("mfg","Preço de equilíbrio do artigo",r"^Curva original do artigo .*"),
             ("tou","Postos fixos com diferenciais da Cemig",r"^Curva do artigo com faixa da Cemig .*")]:
        low,high,saving=prices[method]
        line=f"{label} & {pt(low)} a {pt(high)} & "+r"\din"+pt(saving)+r"\\"
        if method=="tou":line+=r"\bottomrule"
        text,count=re.subn(pattern,lambda _:line,text,flags=re.M)
        assert count==1
    text=text.replace("A referência da Cemig determina somente os extremos da segunda curva.",
                      "Os sinais são experimentais e as contas usam os fluxos do dia simulado.")
    section.write_text(text,encoding="utf-8")
    section=note/"secoes/03-incentivos-a-flexibilidade.tex"
    text=section.read_text(encoding="utf-8")
    text=text.replace("Na simulação da página anterior, ampliar a diferença entre os preços quase triplicou a economia diária da bateria na mesma casa.",
                      "Na simulação da página anterior, a economia da bateria varia com o preço de cada horário.")
    section.write_text(text,encoding="utf-8")
    base,tou,mfg,vpp,bess=[rows[m] for m in ("baseline","tou","mfg","vpp","bess")]
    section=note/"secoes/04-sincronizacao.tex"
    text=section.read_text(encoding="utf-8")
    peak=100*(1-tou["peak_load"]/base["peak_load"])
    text=text.replace("18,1",pt(peak,1)).replace("2,60",pt(tou["maximum_absolute_ramp"]*100/60))
    ratio=tou["maximum_absolute_ramp"]/base["maximum_absolute_ramp"]
    text=text.replace("8,4",pt(ratio,1)).replace("As faixas de preço são experimentais.",
        "A ToU experimental usa os horários do artigo e os diferenciais entre postos da Cemig.")
    gain=tou["cost_saving_percent"]
    flow=demand(100,"tou")
    index=int(np.argmax(np.abs(np.diff(flow))))+1
    hour=f"{index//12}h{5*(index%12):02d}"
    new=f"Com adesão total, a maior rampa ocorre às {hour}. "
    new+=f"O dia tem custo operacional {pt(gain)}\\% menor que sem baterias. [1]" if gain is not None else (
        "O despacho regional não atende a essa trajetória sob as restrições do modelo. [1]")
    text=text[:text.index("Aos 60")]+new+"\n"
    section.write_text(text,encoding="utf-8")
    section=note/"secoes/05-coordenacao.tex"
    text=section.read_text(encoding="utf-8")
    for old,record in [("3,23",mfg),("3,17",vpp),("3,48",bess)]:
        text=text.replace(old,pt(100*(base["common_cost"]-record["common_cost"])))
    fraction=(base["common_cost"]-mfg["common_cost"])/(base["common_cost"]-bess["common_cost"])
    reduction=100*(1-mfg["maximum_absolute_ramp"]/tou["maximum_absolute_ramp"])
    text=text.replace("90\\%",pt(reduction,1)+r"\%").replace("92,6",pt(100*fraction,1))
    section.write_text(text,encoding="utf-8")
