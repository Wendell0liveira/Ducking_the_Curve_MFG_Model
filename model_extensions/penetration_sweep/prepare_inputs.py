"""Fixed, analytically integrated initial type distributions; no resampling by penetration."""
import sys,json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from operator_dispatch import np
from scipy.special import ndtr

def main():
    out=Path(sys.argv[1]).resolve()
    if (out/'design.json').exists():raise FileExistsError('Choose a fresh experiment directory; inputs must not be overwritten.')
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'inputs';dest.mkdir(exist_ok=True)
    for name in ('parameters.json','profiles.csv','regularization.csv'):
        shutil.copyfile(ROOT/'data/processed/operator'/name,dest/name)
    x=np.linspace(.01,1.2,141);sigma=.5807636963970636
    means=np.array([5.532587452388542,10.530289219750081,15.224614820715566,23.353738632575208])/32.21400087145404
    columns=[]
    for mean in means:
        mu=np.log(mean)-sigma*sigma/2
        cdf=ndtr((np.log(x)-mu)/sigma)
        moment=mean*ndtr((np.log(x)-mu-sigma*sigma)/sigma)
        w=np.zeros(len(x));w[0]=cdf[0];w[-1]=1-cdf[-1]
        prob=np.diff(cdf);first=np.diff(moment);dx=np.diff(x)
        w[:-1]+=(x[1:]*prob-first)/dx
        w[1:]+=(first-x[:-1]*prob)/dx
        assert w.min()>-1e-13 and abs(w.sum()-1)<1e-12
        columns.append(w)
    np.savetxt(dest/'initial_distributions.csv',np.column_stack([x,*columns]),delimiter=',',
        header='demand_kw,no_solar,small_pv,medium_pv,large_pv',comments='')
    paper={}
    for directory in (ROOT/'paper',ROOT/'exports/overleaf'):
        for path in directory.rglob('*'):
            if path.is_file():paper[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'paper_before.json').write_text(json.dumps(paper,indent=2))
    metadata=dict(household_cost_version='exchange_only_v2',household_beta=0.0,
        household_exchange_scale='0.16 / battery-owner population share; gamma_k = exchange_scale / P_k^2',
        household_exchange_weights_preserved_from='operator_penetration_sweep_20261006',central_control_weight=0.16,alpha=2,penetrations=[.1,.25,.5,.75,1.],time_intervals=1000,state_nodes=141,
        initial_distribution='Exact linear projection of calibrated type-specific clipped lognormal laws; identical with/without batteries',
        mean_initial_demand_by_type=[float(x@w) for w in columns],
        cost='unscaled physical thermal + original water opportunity cost + 0.003 * population-mean absolute battery power integrated over time',
        common_reference='no battery = 0%; 100% PV-owner BMP = 100%',
        regularization='Frozen copy of the shared data/processed/operator/regularization.csv')
    source=out/'source_snapshot';source.mkdir(exist_ok=True);hashes={}
    sources=list((ROOT/'src').glob('*.jl'))+list((ROOT/'src').glob('*.py'))+list(Path(__file__).parent.glob('*.jl'))+list(Path(__file__).parent.glob('*.py'))+[ROOT/'model_extensions/numerical_audit/adjoint_forward.jl']
    helpers=ROOT/'model_extensions/mfg_smoothing_equilibria'
    sources += [helpers/name for name in ['run.py','household_worker.jl','household_jvp.jl',
        'vpp_resume.py','vpp_track.py','vpp_newton.py','vpp_tracking_newton.py','vpp_refinement_master.py','export_vpp.py']]
    for path in sources:
        relative=path.relative_to(ROOT);dest=source/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest);hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
    (out/'design.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2))
if __name__=='__main__':main()
