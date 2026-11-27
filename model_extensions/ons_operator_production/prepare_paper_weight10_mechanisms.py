"""Prepare exact reduced-weight signals and re-run the published mechanisms."""
from paper_weight10 import *


def main():
    (REFERENCE/'inputs').mkdir(parents=True,exist_ok=True)
    shutil.copyfile(REFERENCE/'initial_distributions.csv',REFERENCE/'inputs/initial_distributions.csv')
    for p in PCTS:
        folder=case_dir(REFERENCE_SHARE,p);assert (folder/'weight10_complete.json').exists()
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
    if not (MECH/'validation.json').exists():
        subprocess.run([JULIA,'--startup-file=no','--threads=2',str(ROOT/'model_extensions/mechanism_comparisons/run.jl'),
            str(REFERENCE),str(MECH),'25,100',str(FACTOR)],cwd=ROOT,check=True)
        for p in [25,100]:
            for typ in ['small_pv_battery','medium_pv_battery','large_pv_battery']:
                old=MECHANISMS/f'pvowner{p}pct'/typ/'demand_paths.csv'
                if not old.exists():old=old.with_suffix('.csv.gz')
                new=MECH/f'pvowner{p}pct'/typ/'demand_paths.csv'
                assert np.array_equal(np.loadtxt(old,delimiter=','),np.loadtxt(new,delimiter=',')),(p,typ,'Demand paths changed')
        subprocess.run([sys.executable,str(ROOT/'model_extensions/mechanism_comparisons/analyze.py'),str(REFERENCE),str(MECH)],cwd=ROOT,check=True)


if __name__=='__main__':main()
