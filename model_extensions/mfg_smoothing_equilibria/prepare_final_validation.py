"""Freeze the completed numerical implementation without replacing initial provenance."""
from pathlib import Path
import csv,hashlib,json,shutil

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/simulations/operator_penetration_smoothing200_20261101'

def main():
    checks=[]
    for pct in [10,25,50,75,100]:
        row=next(csv.DictReader((OUT/f'pvowner{pct}pct/vpp_final_check.csv').open()))
        assert -1e-9<=float(row['gap']) and float(row['gap_upper'])<=1e-8
        assert float(row['minimum_probe_change'])>=-1e-7
        assert (OUT/f'pvowner{pct}pct/complete.csv').exists()
        checks.append(row)
    with (OUT/'vpp_final_checks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=checks[0]);writer.writeheader();writer.writerows(checks)
    paths={ROOT/relative for relative in json.loads((OUT/'source_hashes.json').read_text())}
    for folder in ['model_extensions/mfg_smoothing_equilibria','model_extensions/mechanism_comparisons']:
        paths.update(p for p in (ROOT/folder).iterdir() if p.suffix in ('.py','.jl'))
    paths.update(ROOT/p for p in ['scripts/sync_penetration_paper.py','scripts/plot_penetration_cost_recovery.py',
        'tests/vpp_derivatives.py','tests/central_baseline_invariance.jl'])
    manifest={}
    for source in sorted(paths):
        relative=source.relative_to(ROOT);dest=OUT/'source_snapshot_final'/relative
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
        manifest[str(relative)]=hashlib.sha256(source.read_bytes()).hexdigest()
    (OUT/'final_source_hashes.json').write_text(json.dumps(manifest,indent=2))
    print('All five independent VPP checks passed; final numerical sources frozen.')

if __name__=='__main__':main()
