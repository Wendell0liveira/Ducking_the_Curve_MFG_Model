"""Final independent accounting/objective checks on all saved comparisons."""
from run import *

def main():
    count=0;models={}
    for name in ['run_metrics.csv','hourly_envelope_metrics.csv']:
        with (OUT/name).open() as f:rows=list(csv.DictReader(f))
        for row in rows:
            label=row['label'];n=int(row['n']);blocks=int(row['hydro_blocks']);regional=int(row['regions'])==4
            ramp='hourly_average' if label.startswith('hramp') else 'per_step'
            mode='held' if label=='single_24_80' else 'reconstructed'
            key=(n,blocks,regional,ramp,mode)
            if key not in models:models[key]=Operator(n=n,blocks=blocks,regional=regional,ramp_mode=ramp,mode=mode)
            op=models[key];pct=int(row['ownership']);method=row['method']
            saved=np.load(OUT/f'{label}_{method}_{pct}.npz')
            r={k:(saved[k].item() if saved[k].ndim==0 else saved[k]) for k in saved.files}
            op.check(r)
            d,b=read(pct,method),read(pct,'baseline')
            q=average_saved(d['Q'],d['hour'],op.edges);q0=average_saved(b['Q'],b['hour'],op.edges)
            assert max(abs(q-saved['household']))<1e-12
            assert np.max(abs(op.household_load(q,q0)-r['load']))<1e-9
            count+=1
    protected=json.loads((PREVIOUS/'summary.json').read_text())['protected_sha256']
    assert all(sha(ROOT/p)==h for p,h in protected.items())
    verification=dict(passed=True,cached_dispatches_checked=count,protected_files_unchanged=len(protected),
        checks='Reconstructed full PWL objective; power, reservoir, minimum/capacity, appropriate ramp scale, reserve, LP gap and omitted cuts; exact saved demand and energy mapping; protected hashes')
    (OUT/'final_verification.json').write_text(json.dumps(verification,indent=2))
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
