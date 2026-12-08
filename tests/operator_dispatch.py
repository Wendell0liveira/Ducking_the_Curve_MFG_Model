"""Original LP certificates validate the proximal solve globally, at 1,000 steps."""
import sys,json,tempfile,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from operator_dispatch import Operator,np

def main():
    op=Operator()
    data=np.genfromtxt(op.cfg and Path(__file__).resolve().parents[1]/'data/processed/operator/profiles.csv',delimiter=',',names=True)
    q=data['net_demand_without_bess_kw'];p=op.dispatch(q)['endpoint_price']
    assert op.n==1000
    assert op.certificate(q,p)['gap']<1e-10
    assert op.certificate(q,p+0.07)['gap']>1e-5
    rng=np.random.default_rng(403)
    worst=0.;count=0
    for eta in (0.5,10.,80.):
        for scale in (0.,0.05,0.5):
            trialq=q+rng.normal(0,scale,op.n)
            trialp=p+rng.normal(0,0.2,op.n)
            prox=op.prox_price(trialq,trialp,eta)
            cert=op.certificate(prox['load'],prox['price'])
            assert cert['feasible'] and cert['gap']<1e-8, cert
            # This equation plus p in partial C(y) is the exact proximal KKT.
            assert np.max(np.abs(prox['price']-trialp-eta*(trialq-prox['load'])))<1e-12
            worst=max(worst,cert['gap']);count+=1
    # Exercise an active reservoir-energy capacity, beyond the calibrated case.
    with tempfile.TemporaryDirectory() as folder:
        folder=Path(folder);cfg=dict(op.cfg,initial_hydro_storage_mwh=0.5)
        (folder/'parameters.json').write_text(json.dumps(cfg))
        import shutil
        shutil.copy2(Path(__file__).resolve().parents[1]/'data/processed/operator/profiles.csv',folder/'profiles.csv')
        limited=Operator(folder)
        prox=limited.prox_price(q,np.full(op.n,2.),20.)
        cert=limited.certificate(prox['load'],prox['price'])
        assert prox['hydro_release']<=0.5+1e-10
        assert cert['gap']<1e-8,cert
        worst=max(worst,cert['gap']);count+=1
    # Conservative transfer of all four source profiles preserves daily energy.
    source=Path(__file__).resolve().parents[1]/'model_extensions/ons_bess_feedback/output/input_snapshot.csv'
    old=np.genfromtxt(source,delimiter=',',names=True)
    olddt=np.diff(np.r_[old['hour_start'],24.])
    for col in ['net_demand_without_bess_kw','wind_profile_kw','utility_solar_profile_kw','fixed_thermal_kw']:
        assert abs(olddt@old[col]-op.dt@data[col])<1e-12
    result=dict(passed=True,operator_steps=op.n,proximal_kkt_cases=count,
                worst_original_lp_support_gap_brl=worst,
                conservative_profile_transfer_passed=True)
    dest=Path(__file__).resolve().parents[1]/'results/checks/operator_dispatch.json'
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
