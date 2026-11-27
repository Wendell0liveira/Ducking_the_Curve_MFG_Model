"""One explicit data namespace for the reduced-exchange-weight paper revision."""
from results_study import *
from results_study import location as original_location
from results_study import case_dir as original_case_dir

STUDY=ROOT/'results/simulations/paper_q2_10pct_20261110'
REFERENCE=STUDY/'reference'
GROW=STUDY/'growth'
MECH=STUDY/'mechanisms'
FACTOR=.1
SCALE=.016
PCTS=[10,25,50,75,100]


def location(s,p,m):return case_dir(s,p)/m


def case_dir(s,p):
    return (REFERENCE if s==REFERENCE_SHARE else GROW/f'pv{100*s:g}pct')/f'pvowner{p}pct'


def full_case(s,p):return (s in [REFERENCE_SHARE,.05,.10] and p in PCTS) or (s==.075 and p==25)


def cases():
    result=[]
    for s in SOLARS:
        for p in sorted(set(MFG_OWNERSHIP+(PCTS if s!=.075 else []))):result.append((s,p))
    return result


def save_provenance():
    STUDY.mkdir(parents=True,exist_ok=True)
    archive=STUDY/'before_paper.zip'
    if not archive.exists():
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for folder in ['paper','exports/overleaf']:
                for path in (ROOT/folder).rglob('*'):
                    if path.is_file():z.write(path,path.relative_to(ROOT))
            path=ROOT/'output/pdf/ducking_the_curve_regional_operator.pdf';z.write(path,path.relative_to(ROOT))
    before=STUDY/'before_hashes.json'
    if not before.exists():
        files=[p for folder in ['paper','exports/overleaf'] for p in (ROOT/folder).rglob('*') if p.is_file()]
        before.write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
    design=dict(exchange_weight_factor=FACTOR,exchange_numerator=SCALE,pv_shares=SOLARS,
        cases=[dict(pv_share=s,battery_ownership=p,all_methods=full_case(s,p)) for s,p in cases()],
        price_taking_methods=['mfg','tou','frozen'],coordinated_private_method='vpp',
        reused_objectives=['baseline','bess','bmp'],**configuration())
    (STUDY/'design.json').write_text(json.dumps(design,indent=2))


def clone_method(s,p,method):
    source=original_location(s,p,method);dest=location(s,p,method)
    if not dest.exists():
        assert source.exists(),str(source)
        shutil.copytree(source,dest)
    if method=='bmp':
        diagnostic=source.parent/'bmp_qp_diagnostics.json'
        assert diagnostic.exists(),str(diagnostic)
        shutil.copyfile(diagnostic,dest/'bmp_qp_diagnostics.json')


def gamma_config(s,p):return SCALE/(REFERENCE_SHARE*p/100)
