"""Published scenarios at 0.70 times the original household exchange weight."""
from results_study import *
from results_study import location as original_location
from results_study import case_dir as original_case_dir

STUDY=ROOT/'results/simulations/paper_q2_70pct_20261115'
REFERENCE=STUDY/'reference'
GROW=STUDY/'growth'
MECH=STUDY/'mechanisms'
FACTOR=.7
SCALE=.112
PCTS=[10,25,50,75,100]
TOU_SHIFT=0.4364980492201643

def tou_tariff(edges):
    return core.average_saved(np.array([.45,.70,.45,.70,1.,.70,.45])+TOU_SHIFT,
        np.array([0.,5+40/60,7.,17.,18.,21.,22.]),edges)

def tou_complete(s,p):
    folder=case_dir(s,p)/"tou"
    marker=folder/"tariff_calibration.json"
    return ((folder/"summary.csv").is_file() and marker.is_file()
            and json.loads(marker.read_text()).get("additive_shift_brl_kwh")==TOU_SHIFT)



def location(s,p,m):return case_dir(s,p)/m


def case_dir(s,p):
    return (REFERENCE if s==REFERENCE_SHARE else GROW/f'pv{100*s:g}pct')/f'pvowner{p}pct'


def full_case(s,p):return (s in [REFERENCE_SHARE,.05,.10] and p in PCTS) or (s==.075 and p==25)


def tou_case(s,p):return full_case(s,p) or (s==.075 and p in (50,100))

def case_complete(s,p):
    folder=case_dir(s,p)
    marker=folder/"weight70_complete.json"
    return (marker.is_file() and json.loads(marker.read_text()).get("passed",False)
            and (not tou_case(s,p) or tou_complete(s,p)))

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
            path=ROOT/'src/calibration.jl';z.write(path,path.relative_to(ROOT))
    before=STUDY/'before_hashes.json'
    if not before.exists():
        files=[p for folder in ['paper','exports/overleaf'] for p in (ROOT/folder).rglob('*') if p.is_file()]
        files += [ROOT/'src/calibration.jl']
        before.write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
    design=dict(tou_tariff_shift=TOU_SHIFT,tou_calibration_reference_ownership=25,exchange_weight_factor=FACTOR,exchange_numerator=SCALE,pv_shares=SOLARS,
        cases=[dict(pv_share=s,battery_ownership=p,all_methods=full_case(s,p),tou=tou_case(s,p)) for s,p in cases()],
        price_taking_methods=['mfg','tou'],coordinated_private_method='vpp',
        unchanged_benchmark_objectives=['baseline','bess','bmp'],benchmark_refresh='Fresh dispatches, BESS stationarity solves and BMP QPs',**configuration())
    (STUDY/'design.json').write_text(json.dumps(design,indent=2))
    # Prepare each population law once before parallel case processes start.
    REFERENCE.mkdir(exist_ok=True)
    law=REFERENCE/'initial_distributions.csv'
    if not law.exists():shutil.copy2(OUT/'inputs/initial_distributions.csv',law)
    for s in SOLARS:
        if s==REFERENCE_SHARE:continue
        folder=GROW/f'pv{100*s:g}pct';folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'initial_distributions.csv').exists():
            metadata=initial_law(s,folder/'initial_distributions.csv')
            (folder/'initial_law_checks.json').write_text(json.dumps(metadata,indent=2))
    accepted=[]
    for p in PCTS:
        folder=case_dir(REFERENCE_SHARE,p);folder.mkdir(exist_ok=True)
        tou=ROOT/f'results/simulations/tou_q2_70pct_20261115/pvowner{p}pct'
        vpp=ROOT/f'results/simulations/vpp_q2_70pct_20261115/pvowner{p}pct'
        for source in [tou,vpp]:
            assert json.loads((source/'validation.json').read_text())['passed']
            cfg=np.loadtxt(source/'households_production/household_config.csv',delimiter=',')
            assert abs(cfg[3]-gamma_config(REFERENCE_SHARE,p))<1e-12
        for source,name in [(tou,'households_production'),(tou,'tou'),(vpp,'vpp')]:
            if not (folder/name).exists():shutil.copytree(source/name,folder/name)
        if not (folder/'household_coefficients.csv').exists():
            shutil.copy2(tou/'household_coefficients.csv',folder/'household_coefficients.csv')
        accepted.append(dict(ownership=p,methods=['tou','vpp'],weight_factor=FACTOR,
            tou_source=str(location(REFERENCE_SHARE,p,'tou').relative_to(ROOT)),
            tou_original_source=str(tou.relative_to(ROOT)),tou_tariff_shift=TOU_SHIFT,
            vpp_source=str(vpp.relative_to(ROOT)),
            vpp_solution_sha256=hashlib.sha256((vpp/'vpp/solution.npz').read_bytes()).hexdigest()))
    (STUDY/'accepted_reference_inputs.json').write_text(json.dumps(accepted,indent=2))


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
