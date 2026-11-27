"""Reconstruct accepted policy signals exactly for the household-only replays."""
from campaign import *

def main():
    design=json.loads((OUT/'design.json').read_text());n=design['operator_intervals'];edges=np.linspace(0,24,n+1)
    corrections=[]
    for pct in [10,25,50,75,100]:
        folder=OUT/f'pvowner{pct}pct'
        if not (folder/'complete.json').exists():continue
        shutil.copyfile(OLD/f'pvowner{pct}pct/household_coefficients.csv',folder/'household_coefficients.csv')
        for method in ['mfg','vpp','bess']:
            saved=np.load(folder/method/'solution.npz')
            signal=core.average_saved(saved['signal'],edges[:-1],np.linspace(0,24,1001))
            path=folder/method/'trajectory.csv';rows=list(csv.DictReader(path.open()))
            previous=np.array([float(r['signal']) for r in rows])
            for row,value in zip(rows,signal):row['signal']=float(value)
            savecsv(path,rows)
            corrections.append(dict(penetration=pct,method=method,max_reporting_correction=float(max(abs(previous-signal)))))
            if method=='vpp':
                dest=folder/'vpp_solver';dest.mkdir(exist_ok=True)
                weights=saved['weights'] if 'weights' in saved else np.array([1.])
                raw=saved['policy_signals'] if 'policy_signals' in saved else saved['signal'][:,None]
                projected=np.column_stack([core.average_saved(column,edges[:-1],np.linspace(0,24,1001)) for column in raw.T])
                np.savetxt(dest/'policy_weights.csv',weights,delimiter=',')
                np.savetxt(dest/'policy_signals.csv',projected,delimiter=',')
                (dest/'interpretation.json').write_text(json.dumps(dict(active_policies=int(sum(weights>1e-12)),
                    policy='Accepted complete feedback policies; no pointwise feedback averaging',
                    source=str((folder/method/'solution.npz').relative_to(ROOT))),indent=2))
    (OUT/'accepted_signal_reporting.json').write_text(json.dumps(corrections,indent=2))
    print('Prepared accepted-policy signals:',len(corrections),flush=True)

if __name__=='__main__':main()
