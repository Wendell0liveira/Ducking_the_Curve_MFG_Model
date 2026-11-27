"""Build the completed all-penetration smoothing comparison PDF."""
from pathlib import Path
import csv,json,hashlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/simulations/mfg_smoothing_tight_sweep_20261101';FIG=OUT/'figures'
DEST=ROOT/'output/pdf/mfg_smoothing_penetration_comparison.pdf'
v=json.loads((OUT/'validation.json').read_text());assert v['all_converged'],v
derivatives=json.loads((OUT/'operator_derivative_checks.json').read_text());assert derivatives['passed']
rows=list(csv.DictReader((OUT/'distance_to_lp.csv').open()))
summ={(int(r['penetration']),r['case']):r for r in csv.DictReader((OUT/'equilibrium_summary.csv').open())}
PCTS=[10,25,50,75,100];NAMES={'current':'Former setting','one_fiftieth':'1/50','one_hundredth':'1/100','one_twohundredth':'1/200','original_lp':'LP'}
def val(p,c,k):return float(summ[p,c][k])
def comparison(p,c):return next(r for r in rows if int(r['penetration'])==p and r['case']==c)
styles=getSampleStyleSheet()
for name,size,leading in [('Main',22,26),('Heading',16,20),('Body',10.2,14),('Small',8.6,11.3),('Cell',8.7,10.6)]:
    styles.add(ParagraphStyle(name=name,fontName='Helvetica-Bold' if name in ['Main','Heading'] else 'Helvetica',fontSize=size,leading=leading,
      spaceAfter=7 if name!='Cell' else 0,textColor=colors.HexColor('#17364a') if name in ['Main','Heading'] else colors.HexColor('#202a30')))
story=[]
def p(s,small=False):story.append(Paragraph(s,styles['Small' if small else 'Body']))
def heading(s):story.append(Paragraph(s,styles['Heading']))
def page():story.append(PageBreak())
def table(rows,widths,pad=4):
    t=Table([[Paragraph(str(c),styles['Cell']) for c in r] for r in rows],colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9f1f5')),('LINEBELOW',(0,0),(-1,-1),.3,colors.HexColor('#c4d3dc')),
       ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),pad),('BOTTOMPADDING',(0,0),(-1,-1),pad)]))
    story.append(t);story.append(Spacer(1,8))
def fig(name,height=415):
    f=FIG/(name+'.png');w,h=ImageReader(str(f)).getSize();k=min(756/w,height/h)
    story.append(Image(str(f),width=w*k,height=h*k,hAlign='CENTER'));story.append(Spacer(1,5))

story.append(Paragraph('How close is the smoothed MFG to the LP?',styles['Main']))
p('<b>1/100 and 1/200 smoothing across all five battery-ownership levels | Updated 2 November 2026</b>',True)
p('The original physical calibration, price multiplier, household costs and numerical grids are fixed. Every row compares newly coupled household policies and prices with a certified original-LP equilibrium at the same ownership level.')
tab=[['PV owners with storage','Smoothing','Price MAE<br/>(R$/kWh)','Population bill<br/>error (%)','Largest type bill<br/>error (%)','Largest type power<br/>RMS / limit (%)']]
for pct in PCTS:
    for c in ['one_hundredth','one_twohundredth']:
        r=comparison(pct,c);tab.append([f'{pct}%',NAMES[c],f"{float(r['price_mae']):.6f}",f"{float(r['population_bill_error_pct']):.4f}",
          f"{float(r['max_type_bill_error_pct']):.4f}",f"{float(r['max_type_mean_power_rms_pct_limit']):.4f}"])
table(tab,[126,88,118,135,135,154])
p('The power statistic compares the complete daily expected control curve within each battery type, normalized by that type\'s power limit. It is not a uniform bound on individual sample paths. '
  'Type bill percentages use max(R$1/day, absolute LP bill) as denominator, keeping near-zero bills interpretable.',True)
p('Ownership is the fraction of PV owners with batteries; PV adoption remains 3.628367% of all households. The practical closeness screen uses price MAE <= R$0.01/kWh, population bill error <= 0.5%, type bill error <= 1%, and control RMS <= 1% of the power limit. These are analyst-selected diagnostics.',True)

page();heading('Equilibrium prices at every ownership level')
fig('prices',425)
p('Each curve is the operator price at the load induced by its own household equilibrium. The original LP price is independently checked as a supporting price for dispatch; an arbitrary endpoint dual is not treated as an equilibrium. '
  'A flat LP price where it occurs is an equilibrium outcome, not a frozen-price counterfactual.',True)

page();heading('Battery controls at every ownership level')
fig('aggregate_controls',425)
p('Positive power denotes charging and negative power denotes discharging. Curves average over the entire population. The numerical table on page 1 additionally checks every battery type separately. '
  'Per-type figures, expected charging/discharging energy and all type bills are supplied in the result directory.',True)

page();heading('Bills and battery cycling')
tab=[['PV owners with storage','LP bill','Former-setting bill','1/100 bill','1/200 bill','1/200 throughput<br/>change vs LP (%)']]
for pct in PCTS:
    tab.append([f'{pct}%',*[f'{val(pct,c,"population_bill"):.6f}' for c in ['original_lp','current','one_hundredth','one_twohundredth']],
        f"{float(comparison(pct,'one_twohundredth')['throughput_change_pct']):+.3f}"])
table(tab,[134,118,118,118,118,150])
p('Bills are R$/population-household/day, settled at each case\'s own price. Battery throughput integrates the expected absolute individual power; opposite actions by different households do not cancel.',True)
heading('Distributional detail at full ownership')
tab=[['Household type','LP bill','Former-setting bill','1/100 bill','1/200 bill']]
tt={c:{r['type']:r for r in csv.DictReader((OUT/f'pvowner100pct/{c}/types.csv').open())} for c in ['original_lp','current','one_hundredth','one_twohundredth']}
for typ,label in [('no_solar','No PV, no battery'),('small_pv_battery','Small PV + battery'),('medium_pv_battery','Medium PV + battery'),('large_pv_battery','Large PV + battery')]:
    tab.append([label,*[f"{float(tt[c][typ]['bill']):.5f}" for c in ['original_lp','current','one_hundredth','one_twohundredth']]])
table(tab,[280,119,119,119,119])
p('Type bills are R$/household of that type/day. Negative bills mean net export revenue under the symmetric settlement rule. Household objectives also contain the unchanged exchange and battery-use penalties; those penalties are excluded from these bill columns. '
  'Population averages weight owner and nonowner groups by their shares. No transfer scheme is added.')

page();heading('Convergence: original LP and both new smoothing strengths')
tab=[['Ownership','Model','Iterations','Price / proximal<br/>residual (R$/kWh)','Largest type private<br/>gap (R$/day)','LP supporting-price<br/>gap (R$/household)']]
for pct in PCTS:
    for c in ['original_lp','one_hundredth','one_twohundredth']:
        s=summ[pct,c];tab.append([f'{pct}%',NAMES[c],s['iterations'],f"{float(s['residual']):.2e}",f"{float(s['max_type_regret']):.2e}",
          f"{float(s['price_support_gap']):.2e}" if c=='original_lp' else 'Not applicable'])
table(tab,[76,84,72,170,170,184],pad=3)
p('Smooth cases require the actual operator-versus-household price residual below 10<super>-6</super> R$/kWh. The LP uses its exact proximal price map and an independent supporting-price certificate. '
  'Fresh Bellman solves verify private optimality. LP proximal residuals are algorithmic fixed-point checks, not distances to an arbitrary LP endpoint price.',True)
p(f"Maximum power-balance residual across all 30 cases: {v['maximum_balance_error']:.2e} kW/household. Maximum type private gap: {v['maximum_type_regret']:.2e} R$/day. "
  'These certify the reported finite-grid equilibria; they do not establish continuum convergence or global VPP optimality.',True)

page();heading('Parameters, independent checks and reproducibility')
table([['Coefficient','Former paper setting','1/100','1/200'],
 ['Generation / renewable entropy width','0.125','0.00125','0.000625'],['Capacity barrier coefficient','1e-6','1e-8','5e-9'],
 ['Water transition width','0.002','0.00002','0.00001'],['Reservoir depletion weight','1e-8','1e-10','5e-11']],[330,142,142,142])
p('All four coefficients shrink together. The fixed price multiplier remains 2.9606004068. The original LP has the same capacities, water opportunity cost and power balances, with no smoothing terms. '
  'Every household calculation retains 141 storage nodes, 141 demand nodes and 1,001 time nodes.')
p('Continuation starts from the saved former-setting equilibrium and successively reduces smoothing. LP solves use the exact original-operator proximal map with Anderson acceleration, followed by independent dispatch support and household optimality checks. '
  'This avoids unstable choices of raw endpoint duals at LP kinks. The original full-ownership LP result is reused from the prior certified experiment.')
p('Independent central finite differences check the cost gradient, price derivative and aggregate-bill gradient at both new strengths and all five saved ownership demand profiles. '
  f"All ten checks pass; the largest relative price-derivative error is {max(r['price_derivative_relative_error'] for r in derivatives['checks']):.2e}. "
  'These checks are separate from the equilibrium stopping tests.')
p('<b>Reproduce:</b> run <font name="Courier">model_extensions/mfg_smoothing_equilibria/tight_sweep.py</font>, then '
  '<font name="Courier">check_tight_operator.py</font>, <font name="Courier">analyze_tight.py</font>, and this report builder. '
  'Completed cases are cached. Scientific dependencies are the existing project NumPy/SciPy/Julia setup; the report builder uses ReportLab.')
p('Results: <font name="Courier">results/simulations/mfg_smoothing_tight_sweep_20261101/</font>. '
  'The directory contains per-case trajectories, type bills, matched control paths, iteration histories, independent checks and source hashes. '
  'The common-operator paper sweep is stored separately, so historical former-setting results remain reproducible.',True)
if (OUT/'publication_decision.json').exists():
    decision=json.loads((OUT/'publication_decision.json').read_text())
    if decision.get('shared_parameter_changed'):
        largest=max(float(r['gap_upper']) for r in decision['vpp_final_checks'])
        p('<b>Paper update (2 November 2026):</b> the manuscript now uses common 1/200 smoothing for all six main mechanisms at all five ownership levels. '
          f'Independent fresh-HJB VPP checks pass throughout (largest first-order-gap upper bound {largest:.3e}, target 1e-8), together with both perturbation probes. '
          'MFG and BESS price residuals pass the unchanged 1e-6 tolerance. The price, control, cost, synchronization and distributional comparisons have been regenerated. '
          'These are finite-grid stationarity checks; they do not assert global VPP optimality.',True)
    else:
        p('<b>Paper update:</b> the manuscript now includes the certified MFG sensitivity comparison. The shared parameter for its existing cross-mechanism figures is retained. '
      f"The additional 25% VPP run reached iteration {decision['vpp25_last_iteration']} with first-order gap {decision['vpp25_last_gap']:.3e}, above the 1e-8 target. "
      'It is not published as a converged replacement. The BESS checks at 1/200 pass at all five ownership levels after numerical precision corrections; they do not resolve the outstanding VPP check.',True)

W,H=landscape(A4)
def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#dfe5e9'));canvas.line(38,30,W-38,30);canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#516776'))
    canvas.drawString(38,18,'MFG smoothing and ownership sweep | Original calibration, fixed numerical grid | Updated 2 November 2026');canvas.drawRightString(W-38,18,str(doc.page))
SimpleDocTemplate(str(DEST),pagesize=(W,H),leftMargin=38,rightMargin=38,topMargin=27,bottomMargin=38,title='MFG smoothing and penetration comparison').build(story,onFirstPage=footer,onLaterPages=footer)
(OUT/'report_delivery.json').write_text(json.dumps({'pdf_sha256':hashlib.sha256(DEST.read_bytes()).hexdigest(),'report_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
print(DEST)
