"""Design and read-only source routing for the seven-figure Results study."""
from pv_growth import *
import hashlib,zipfile

STUDY=ROOT/'results/simulations/results_restructure_20261109'
NEW=STUDY/'growth'
SOLARS=[REFERENCE_SHARE,.05,.075,.10]
PLOT_OWNERSHIP=[5,15,25,50,100]
MFG_OWNERSHIP=sorted(set(PLOT_OWNERSHIP+[75]))
TABLE_OWNERSHIP=25
METHODS=['baseline','tou','mfg','vpp','bess','bmp']
MECHANISMS=ROOT/'results/simulations/mechanism_comparisons_entropy0125_20261103'
REF_BESS=ROOT/'results/simulations/bess_common_cost_20261104'


def case_dir(solar,pct):
    if solar==REFERENCE_SHARE and pct in [10,25,50,75,100]:return OUT/f'pvowner{pct}pct'
    if solar in [.05,.10] and pct in [10,25,50,75,100]:return GROWTH/f'pv{100*solar:g}pct'/f'pvowner{pct}pct'
    return NEW/f'pv{100*solar:g}pct'/f'pvowner{pct}pct'


def location(solar,pct,method):
    if solar==REFERENCE_SHARE and method=='bess' and pct in [10,25,50,75,100]:return REF_BESS/f'pvowner{pct}pct'
    return case_dir(solar,pct)/method


def snapshot():
    STUDY.mkdir(parents=True,exist_ok=True)
    if not (STUDY/'before_paper.zip').exists():
        with zipfile.ZipFile(STUDY/'before_paper.zip','w',zipfile.ZIP_DEFLATED) as z:
            for p in (ROOT/'paper').rglob('*'):
                if p.is_file() and p.suffix in ['.tex','.bib','.pdf']:z.write(p,p.relative_to(ROOT))
            for p in (ROOT/'exports/overleaf').glob('*.tex'):z.write(p,p.relative_to(ROOT))
    if not (STUDY/'before_hashes.json').exists():
        files=list((ROOT/'paper/sections').glob('*.tex'))+[ROOT/'paper/main.tex']
        for s in [REFERENCE_SHARE,.05,.10]:
            for method in METHODS:files+=list(location(s,25,method).glob('*'))
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
        (STUDY/'before_hashes.json').write_text(json.dumps(hashes,indent=2))
    design=dict(pv_shares=SOLARS,battery_cap_among_pv_owners=1.,
        plot_battery_ownership=[pct/100 for pct in PLOT_OWNERSHIP],table_battery_ownership=.25,
        diagnostic_battery_ownership=[pct/100 for pct in MFG_OWNERSHIP],
        ownership_extension='User-requested relaxation of the former 25% cap; fixed per-owner battery sizing',
        recovery_benchmark='BMP at 25% battery ownership, separately at each PV share',
        reference_section_recovery='Unchanged full-ownership BMP at reference PV adoption',
        preferences='Same reference-adoption chi=0.16/(reference_PV_share * ownership)',
        new_pv_share=.075,**configuration())
    (STUDY/'design.json').write_text(json.dumps(design,indent=2))


def loadcsv(path):return np.genfromtxt(path,delimiter=',',names=True,ndmin=1)
