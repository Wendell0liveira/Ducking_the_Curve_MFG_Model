"""Record actual regional inputs, code, raw-source hashes and versions."""
from campaign import *
import platform,hashlib,importlib.metadata
sys.path.insert(0,str(ROOT/'src'))
from archived_inputs import stored_path,source_digest

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def main():
    inputs=OUT/'inputs';legacy=inputs/'legacy_reference';legacy.mkdir(exist_ok=True)
    for p in inputs.iterdir():
        if p.is_file() and p.name not in ['initial_distributions.csv','parameters.json','regional.json','pph_2019_powerbi_main_demand_curve.csv','pvgis_rio_model_ready_gbar_hourly_reference.csv','README.md']:
            shutil.move(str(p),str(legacy/p.name))
    actual=[ROOT/'model_extensions/grid_operator_calibration/data/parameters.json',
        ROOT/'model_extensions/ons_fine_dispatch/data/regional.json',
        ROOT/'data/raw/pph/pph_2019_powerbi_main_demand_curve.csv',
        ROOT/'data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv']
    for p in actual:shutil.copyfile(p,inputs/p.name)
    source=list(HERE.glob('*.py'))+list(HERE.glob('*.jl'))+list((ROOT/'src').glob('*.jl'))+[
        ROOT/'model_extensions/ons_fine_dispatch/dispatch.py',ROOT/'model_extensions/ons_fine_dispatch/prepare.py',
        ROOT/'model_extensions/grid_operator_calibration/prepare.py',
        ROOT/'model_extensions/penetration_sweep/solve_bmp.py',ROOT/'model_extensions/penetration_sweep/run_sweep.jl',
        ROOT/'model_extensions/numerical_audit/adjoint_forward.jl',
        ROOT/'model_extensions/mfg_smoothing_equilibria/household_jvp.jl',
        ROOT/'model_extensions/mechanism_comparisons/run.jl',ROOT/'model_extensions/mechanism_comparisons/analyze.py']
    source += [ROOT/'src/archived_inputs.py',ROOT/'model_extensions/brazil_operator_calibration/prepare.py',
        ROOT/'scripts/archive_operator_raw_inputs.py',ROOT/'scripts/archive_historical_matrices.py']
    snapshot=OUT/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for p in source:
        dest=snapshot/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    cfg=json.loads(actual[0].read_text());raw=[]
    manifests=[(cfg['source_manifest'],ROOT/'model_extensions/brazil_operator_calibration/data/raw'),
        (json.loads((ROOT/'model_extensions/ons_fine_dispatch/data/raw/manifest.json').read_text()),ROOT/'model_extensions/ons_fine_dispatch/data/raw')]
    for manifest,base in manifests:
        for row in manifest:
            logical=base/row['file'];p=stored_path(logical);assert source_digest(logical)==row['sha256']
            raw.append(dict(**row,local_path=str(p.relative_to(ROOT)),storage_encoding='gzip' if p.suffix=='.gz' else 'plain',
                stored_sha256=digest(p),
                role='Unused empty API download attempt' if 'verified_load' in row['file'] else 'Archived operator source'))
    versions={name:importlib.metadata.version(name) for name in ['numpy','scipy','matplotlib','casadi']}
    versions.update(python=platform.python_version(),julia='1.12.6',ipopt='3.14.19',mumps='5.8.2')
    design=json.loads((OUT/'design.json').read_text())
    design.update(source_hashes={str(p.relative_to(ROOT)):digest(p) for p in source},
        input_hashes={str(p.relative_to(OUT)):digest(p) for p in inputs.glob('*') if p.is_file()},
        raw_sources=raw,versions=versions,
        physical_inputs='Regional ONS snapshots; inputs/legacy_reference is not used by regional dispatch',
        physical_common_cost='Thermal + hydro utilization + water + individual throughput; excludes regularization and unknown fixed thermal costs',
        operator_resolution='288 intervals; hourly physical inputs reconstructed by cumulative-energy PCHIP',
        household_resolution='141 x 141 states and 1000 time intervals; adjoint price and demand mapping',
        reporting_resolution='288 fixed five-minute averages, identical for all cases and BMP shape objective')
    (OUT/'design.json').write_text(json.dumps(design,indent=2))
    (inputs/'README.md').write_text('parameters.json and regional.json are the actual regional operator inputs.\n'
        'The initial laws, PPH and PVGIS files supply the unchanged household layer.\n'
        'legacy_reference contains historical scalar inputs, not used by regional dispatch.\n'
        'Raw ONS files are retained at the hashed project-relative paths in ../design.json.\n')
    print('Frozen actual regional inputs and source hashes',flush=True)

if __name__=='__main__':main()
