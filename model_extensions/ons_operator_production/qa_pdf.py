"""Render the final manuscript for page-by-page visual review."""
from pathlib import Path
from io import BytesIO
import subprocess,json,shutil
from pypdf import PdfReader
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
POP=Path(shutil.which('pdftoppm') or 'pdftoppm').parent
OUT=ROOT/'tmp/pdfs/regional_operator_final';OUT.mkdir(parents=True,exist_ok=True)
for pattern in ['page-*.png','detail-*.png','detail-*.jpg','contact-*.jpg']:
    for path in OUT.glob(pattern):
        assert path.resolve().is_relative_to((ROOT/'tmp/pdfs').resolve())
        path.unlink()
PDF=ROOT/'output/pdf/ducking_the_curve_regional_operator.pdf'
reader=PdfReader(PDF);texts=[p.extract_text() or '' for p in reader.pages]
assert len(texts)>20 and all('??' not in t for t in texts),'Unresolved PDF references'
assert '0.0125' in '\n'.join(texts), 'Missing current regularization setting'
keywords=['Batteries Required with New PV Installations','New-PV Battery Attachment Experiment',
          'Fixed battery requirements for new PV','Minimum battery requirement for new installations',
          'Five-minute aggregate net demand at',
          'Duck-curve deterioration as battery attachment','New-installation requirements',
          'Operation Under Different Incentives','Decentralized Pricing at Current PV Adoption',
          'Model Exploration','Comparisons at Current PV Penetration',
          'Scenarios with Increasing PV Penetration','Matched household operation across incentives',
          'Conditional mean grid exchange','PV-growth comparison at the 25%',
          'PV-growth method comparison',
          'Capped PV-Growth Results Study',
          'PV-Growth and Battery-Ownership Study','Extended PV-growth study',
          'Australia-Inspired PV and Battery Adoption','Australia-Inspired Adoption Screen',
          'Validated operating outcomes at 10%',
          'PV and Battery Adoption Scenarios','Supporting Simulation Results',
          'Operating outcomes with higher PV','Common operating cost versus duck-curve',
          'ONS Data for the Regional Operator','Operating Cost and Duck-Curve','Net Demand and Settlement',
          'Synchronization and Price Feedback','Private Incentives and Distribution',
          'Bill Effects Without','MFG Performance as PV','Convergence and Dispatch Validation',
          'PV-Adoption Scenarios','Operator marginal prices at the demands',
          'Synchronization at 100','Private incentives and the distribution',
          'Daily bill savings for households','MFG performance under greater',
          'Net demand with greater','Dispatch Sensitivities and VPP']
selected=[i+1 for i,t in enumerate(texts) if any(k.lower() in t.lower() for k in keywords)]
def render_page(page, dpi):
    command = [str(POP/'pdftoppm.exe'), '-f', str(page), '-l', str(page),
               '-r', str(dpi), '-singlefile', '-png', str(PDF)]
    return Image.open(BytesIO(subprocess.check_output(command))).convert('RGB')

for group,start in enumerate(range(0,len(texts),12)):
    canvas=Image.new('RGB',(1500,1800),'#b9bdc2');draw=ImageDraw.Draw(canvas)
    for slot,page in enumerate(range(start+1, min(start+12, len(texts))+1)):
        im=render_page(page, 50);im.thumbnail((475,410))
        x=(slot%3)*500+(500-im.width)//2;y=(slot//3)*450+25
        canvas.paste(im,(x,y));draw.text(((slot%3)*500+12,(slot//3)*450+5),f'Page {start+slot+1}',fill='black')
    canvas.save(OUT/f'contact-{group+1}.jpg',quality=68, optimize=True)
for p in selected:
    render_page(p, 105).save(OUT/f'detail-{p}.jpg',quality=75,optimize=True)
(OUT/'inspection.json').write_text(json.dumps(dict(pages=len(texts),detail_pages=selected,all_pages_rendered=True),indent=2))
print(json.dumps(dict(pages=len(texts),detail_pages=selected,review_folder=str(OUT)),indent=2))
