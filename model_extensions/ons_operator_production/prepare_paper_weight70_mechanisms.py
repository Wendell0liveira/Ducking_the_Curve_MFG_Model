"""Prepare exact reduced-weight signals and re-run the published mechanisms."""
from paper_weight70 import *


def replay_fingerprint(p):
    digest=hashlib.sha256(str(FACTOR).encode())
    folder=case_dir(REFERENCE_SHARE,p)
    for path in [REFERENCE/'initial_distributions.csv',
                 folder/'mfg/solution.npz',folder/'vpp/solution.npz',
                 folder/'tou/trajectory.csv',folder/'baseline/trajectory.csv']:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main(*, paper_dir=None, supplementary_dir="default", ownership=(25,100), publish_figures=True):
    (REFERENCE/'inputs').mkdir(parents=True,exist_ok=True)
    shutil.copyfile(REFERENCE/'initial_distributions.csv',REFERENCE/'inputs/initial_distributions.csv')
    for p in PCTS if publish_figures else ownership:
        folder=case_dir(REFERENCE_SHARE,p);assert (folder/'weight70_complete.json').exists()
        if not (folder/'household_coefficients.csv').exists():
            old=OUT/f'pvowner{p}pct/household_coefficients.csv'
            rows=list(csv.DictReader(old.open()))
            for r in rows:
                r['gamma']=float(r['gamma'])*FACTOR;r['exchange_scale']=float(r['exchange_scale'])*FACTOR
            savecsv(folder/'household_coefficients.csv',rows)
        for method in ['mfg','vpp']:
            sol=np.load(folder/method/'solution.npz')
            edges=np.linspace(0,24,289);full=core.average_saved(sol['signal'],edges[:-1],np.linspace(0,24,1001))
            path=folder/method/'trajectory.csv';rows=list(csv.DictReader(path.open()))
            for r,v in zip(rows,full):r['signal']=float(v)
            savecsv(path,rows)
            if method=='vpp':
                dest=folder/'vpp_solver';dest.mkdir(exist_ok=True)
                np.savetxt(dest/'policy_weights.csv',sol['weights'],delimiter=',')
                signals=np.column_stack([core.average_saved(signal,edges[:-1],np.linspace(0,24,1001)) for signal in sol['policy_signals'].T])
                np.savetxt(dest/'policy_signals.csv',signals,delimiter=',')
    replay_marker=MECH/'replay_inputs.json'
    previous=json.loads(replay_marker.read_text()) if replay_marker.exists() else {}
    current={str(p):replay_fingerprint(p) for p in ownership}
    changed=[p for p in ownership if previous.get(str(p))!=current[str(p)]]
    tariff_marker=MECH/'tou_tariff_calibration.json'
    matched=(tariff_marker.exists() and json.loads(tariff_marker.read_text()).get('additive_shift_brl_kwh')==TOU_SHIFT)
    if not matched:changed=list(ownership)
    demands={}
    for p in changed:
        for typ in ['small_pv_battery','medium_pv_battery','large_pv_battery']:
            folder=MECH/f'pvowner{p}pct'/typ
            old=folder/'demand_paths.csv'
            if not old.exists():old=old.with_suffix('.csv.gz')
            if old.exists():demands[p,typ]=np.loadtxt(old,delimiter=',')
            for summary in folder.glob('*/summary.csv'):
                assert summary.resolve().is_relative_to(MECH.resolve())
                summary.unlink()
    if changed or not (MECH/'validation.json').exists():
        subprocess.run([JULIA,'--startup-file=no','--project='+str(ROOT),'--threads=2',
            str(ROOT/'model_extensions/mechanism_comparisons/run.jl'),str(REFERENCE),str(MECH),
            ','.join(map(str,changed or ownership)),str(FACTOR)],cwd=ROOT,check=True)
        for (p,typ),old in demands.items():
            new=MECH/f'pvowner{p}pct'/typ/'demand_paths.csv'
            assert np.array_equal(old,np.loadtxt(new,delimiter=',')),(p,typ,'Demand paths changed')
    tariff_marker.write_text(json.dumps(dict(additive_shift_brl_kwh=TOU_SHIFT,weight_factor=FACTOR),indent=2))
    replay_marker.write_text(json.dumps({**previous,**current},indent=2))
    if not publish_figures:return
    # Refresh price-dependent reporting after the final baseline dispatch refresh.
    subprocess.run([sys.executable,str(ROOT/'model_extensions/mechanism_comparisons/analyze.py'),str(REFERENCE),str(MECH)],cwd=ROOT,check=True)
    destination=(paper_dir or ROOT/'paper')/'figures/mechanism_comparisons'
    destination.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(MECH/'figures/synchronization.pdf',destination/'synchronization.pdf')
    if supplementary_dir=="default":supplementary_dir=ROOT/'supplementary'
    if supplementary_dir is not None and supplementary_dir.exists():
        shutil.copyfile(MECH/'figures/private_incentives.pdf',supplementary_dir/'private_incentives.pdf')


if __name__=='__main__':main()
