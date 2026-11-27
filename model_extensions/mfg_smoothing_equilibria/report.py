"""Standalone report of the completed coupled MFG experiments; no manuscript edits."""
from pathlib import Path
import csv,hashlib,json
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/simulations/mfg_smoothing_equilibria_20261101';FIG=OUT/'figures'
DEST=ROOT/'output/pdf/mfg_smoothing_equilibria.pdf';DEST.parent.mkdir(exist_ok=True,parents=True)
CASES=['current','original_lp','one_fifth','one_fiftieth']
LABELS=['Current','Original LP','1/5','1/50']
TYPES=['no_solar','small_pv_battery','medium_pv_battery','large_pv_battery']
TLABELS=['No PV, no battery','Small PV + battery','Medium PV + battery','Large PV + battery']
s={c:json.loads((OUT/f'pvowner100pct/{c}/summary.json').read_text()) for c in CASES}
t={c:{r['type']:r for r in csv.DictReader((OUT/f'pvowner100pct/{c}/types.csv').open())} for c in CASES}
d={r['case']:r for r in csv.DictReader((OUT/'distance_to_lp.csv').open())}
v=json.loads((OUT/'validation.json').read_text())
assert v['paper_unchanged'] and v['source_hashes_unchanged']
styles=getSampleStyleSheet()
for name,size,leading in [('Main',22,26),('Heading',16,20),('Body',10.3,14),('Small',8.7,11.5),('Cell',9,11.5)]:
    styles.add(ParagraphStyle(name=name,fontName='Helvetica-Bold' if name in ['Main','Heading'] else 'Helvetica',
        fontSize=size,leading=leading,spaceAfter=7 if name!='Cell' else 0,textColor=colors.HexColor('#17364a') if name in ['Main','Heading'] else colors.HexColor('#202a30')))
story=[]
def p(text,small=False):story.append(Paragraph(text,styles['Small' if small else 'Body']))
def heading(text):story.append(Paragraph(text,styles['Heading']))
def page():story.append(PageBreak())
def figure(name,height):
    path=FIG/(name+'.png');w,h=ImageReader(str(path)).getSize();k=min(758/w,height/h)
    story.append(Image(str(path),width=w*k,height=h*k,hAlign='CENTER'));story.append(Spacer(1,5))
def table(rows,widths):
    tab=Table([[Paragraph(str(x),styles['Cell']) for x in r] for r in rows],colWidths=widths,repeatRows=1)
    tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9f1f5')),
       ('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#a9bdc8')),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#dfe5e9')),
       ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    story.append(tab);story.append(Spacer(1,8))

story.append(Paragraph('MFG equilibria: original LP versus smoothing',styles['Main']))
p('<b>Completed comparison | 1 November 2026 | Original paper calibration and household grid</b>',True)
p('<b>One-fiftieth smoothing is the better tested candidate.</b> One-fifth reduces the discrepancy but still raises battery throughput by 9.86% relative to the LP. '
  'At one-fiftieth, mean price error is R$0.00278/kWh, the population bill differs by 0.091%, and throughput differs by 1.58%.')
p('<b>Scope:</b> all PV owners have batteries; PV owners are 3.63% of the population. All four cases are coupled MFG equilibria of the same numerical discretization. '
  'Household policies and prices are recomputed together. The manuscript is unchanged.',True)
figure('equilibrium_overview',335)
p('Positive battery power means charging; negative means discharging. Power, energy and demand in panels (b)-(d) are population averages. '
  'The original LP admits the constant supporting equilibrium price R$1/kWh here; this price passes the operator and household optimality checks. It is not an externally frozen baseline price.',True)

page();heading('Battery controls: what changes as smoothing shrinks')
p('The broad pattern persists: charge around midday and discharge in the evening. Current smoothing adds an early charge/discharge cycle and deeper evening discharge. '
  'The one-fiftieth curves closely follow the LP on these type averages.')
figure('type_controls',320)
table([['Difference from LP','Current','1/5','1/50'],
       ['Largest type mean-power RMS / power limit',*[f"{float(d[c]['max_type_mean_power_rms_pct_limit']):.3f}%" for c in ['current','one_fifth','one_fiftieth']]],
       ['Expected throughput change',*[f"{v['cycling'][c]['throughput_change_pct']:+.2f}%" for c in ['current','one_fifth','one_fiftieth']]],
       ['Peak population mean SOC change',*[f"{v['cycling'][c]['peak_soc_change_pct']:+.2f}%" for c in ['current','one_fifth','one_fiftieth']]]],[356,134,134,134])
p('RMS compares the complete daily mean-power curves within each battery type, divided by that type\'s power limit; the reported value is the largest across types. '
  'Throughput integrates the expected absolute individual power, not the absolute population mean. Small RMS error does not imply that every pathwise control is uniformly close.',True)

page();heading('Bills: compare each equilibrium at its own settlement price')
table([['Expected daily settlement bill (R$ / household)',*LABELS]]+
      [[label,*[f"{float(t[c][typ]['bill']):.5f}" for c in CASES]] for typ,label in zip(TYPES,TLABELS)]+
      [['Population average',*[f"{s[c]['population_bill']:.5f}" for c in CASES]]], [286,118,118,118,118])
p('Negative bills mean net export revenue under the model\'s symmetric settlement rule. These are electricity bills only; the household objective also includes exchange and battery-use penalties. '
  'A positive difference below means paying more or receiving less export revenue than at the LP equilibrium.',True)
figure('bills_and_cycling',235)
p(f"The current population bill is R${s['original_lp']['population_bill']-s['current']['population_bill']:.5f}/day lower than the LP bill. "
  'That aggregate reduction masks different effects: non-PV households pay less, while PV owners receive less net export revenue. '
  'At one-fiftieth, the largest absolute type-relative bill discrepancy is 0.261%; the large-PV bill differs by about R$0.069/day.',True)
p('The population average includes households without PV or batteries. Type rows use one household of the stated type; they must be weighted by population shares before averaging. '
  'No compensation or transfer scheme is introduced.',True)

page();heading('Matched household examples and quantitative closeness')
p('Each panel reuses the identical demand realization across all four policies. The displayed path is selected by median daily demand from 96 fixed paths for that type, independently of its bill or control differences.',True)
figure('matched_households',235)
rows=[['Difference from LP','Current','1/5','1/50']]
for key,label,fmt in [('price_mae','Mean absolute price error (R$/kWh)','.5f'),('price_max_error','Maximum price error (R$/kWh)','.5f'),
  ('population_bill_error_pct','Population bill error (%)','.3f'),('max_type_bill_error_pct','Largest type bill error (%)','.3f')]:
    rows.append([label,*[format(float(d[c][key]),fmt) for c in ['current','one_fifth','one_fiftieth']]])
table(rows,[356,134,134,134])
p('<b>Practical screen used for this experiment:</b> mean price error at most R$0.01/kWh, population bill error at most 0.5%, type bill error at most 1%, '
  'and type mean-power RMS at most 1% of the power limit. Only one-fiftieth passes all four. These are explicitly chosen numerical diagnostics, not a theorem or universal materiality standard.',True)
p('Bill errors use the absolute LP bill in the denominator, with a R$1/day floor for type bills; that floor is inactive for all four types here. '
  'Matched trajectories illustrate physical replay under the feedback controls. All expected bills and mean curves use the Bellman-adjoint probability law, rather than these 96 sample paths.',True)

page();heading('Numerical certificates and reproducibility')
table([['Check','Current','Original LP','1/5','1/50'],
       ['Actual price consistency residual (R$/kWh)',f"{s['current']['residual']:.2e}",'LP support test',f"{s['one_fifth']['residual']:.2e}",f"{s['one_fiftieth']['residual']:.2e}"],
       ['Largest type private optimality gap (R$/day)',*[f"{s[c]['max_type_regret']:.2e}" for c in CASES]],
       ['Power-balance residual (kW / household)',*[f"{s[c]['balance_error']:.2e}" for c in CASES]],
       ['Number of active complete policies',*[str(s[c]['active_policies']) for c in CASES]]],[286,118,118,118,118])
p('<b>Original LP.</b> A fully corrective LP master combines feasible household policies and original physical dispatch. Its balance dual gives a common price. '
  'A fresh household Bellman solve checks private optimality, and an independent operator certificate checks that the price supports dispatch at the resulting aggregate load. '
  'The reported full-ownership solution uses a single policy; its operator support gap is zero at reported precision.')
p('<b>Smooth cases.</b> The production proximal price iteration with limited-memory Anderson acceleration is retained. '
  'Acceptance requires the actual operator-versus-household price residual to be below 10<super>-6</super> R$/kWh, followed by fresh household optimality checks. '
  'All cases retain 141 SOC nodes, 141 demand nodes and 1,001 time nodes, with the original Bellman-adjoint forward evolution.')
table([['Regularization coefficient','Current','1/5','1/50'],
       ['Generation / renewable entropy width','0.125','0.025','0.0025'],
       ['Capacity barrier coefficient','1e-6','2e-7','2e-8'],
       ['Water transition width','0.002','0.0004','0.00004'],
       ['Reservoir depletion weight','1e-8','2e-9','2e-10']],[356,134,134,134])
p('All four coefficients shrink together; the price multiplier 2.9606004068, physical costs, capacities, water constraints, demand/PV, household penalties and battery constraints remain fixed. '
  'The original LP removes the smoothing terms. The current case reproduces the saved full-ownership aggregate trajectory to better than 10<super>-9</super> kW/household.',True)
p('<b>Scope limit and unsuccessful extra run.</b> An additional 25% PV-owner battery case did not pass the LP equilibrium certificate after 100 iterations: '
  'aggregate private gap 0.00142484 R$/population-household/day versus a 10<super>-8</super> target. It is excluded. '
  'The successful results certify the stated finite-grid full-ownership runs; they do not establish a continuum convergence theorem, a VPP result, or robustness across every ownership level.',True)
p('<b>Files and reproducibility.</b> Code: model_extensions/mfg_smoothing_equilibria/. Data, trajectories, convergence histories, SHA-256 provenance and plotted PNGs: '
  'results/simulations/mfg_smoothing_equilibria_20261101/. Reproduce verified cases with: <font name="Courier">python model_extensions/mfg_smoothing_equilibria/run.py --penetrations 100</font>; '
  'then run analyze.py and report.py (ReportLab required). All 110 manuscript/export files and recorded numerical sources retain their original hashes.',True)

W,H=landscape(A4)
def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#dfe5e9'));canvas.line(38,30,W-38,30)
    canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#516776'))
    canvas.drawString(38,18,'Coupled MFG smoothing comparison | 100% of PV owners have storage | 1 November 2026')
    canvas.drawRightString(W-38,18,str(doc.page))
SimpleDocTemplate(str(DEST),pagesize=(W,H),rightMargin=38,leftMargin=38,topMargin=27,bottomMargin=38,
  title='MFG equilibria: original LP versus smoothing',author='Projeto MFG em energia').build(story,onFirstPage=footer,onLaterPages=footer)
files=[DEST,Path(__file__),Path(__file__).with_name('analyze.py'),*FIG.glob('*.png')]
(OUT/'delivery.json').write_text(json.dumps({'completed':'2026-11-01','files':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}},indent=2))
print(DEST)
