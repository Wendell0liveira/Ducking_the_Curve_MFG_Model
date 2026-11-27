"""Try a fresh signal solve near an accepted VPP policy mixture."""
from campaign import *
from run_all import export

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pct',type=int,required=True);args=parser.parse_args()
    folder=OUT/f'pvowner{args.pct}pct';target=folder/'vpp_polish';op=SmoothOperator(n=288);op.retain_sensitivity=False
    cp=np.load(folder/'vpp/hull_checkpoint.npz');weights=cp['weights'];q=cp['Q']@weights
    baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
    reference=float(cp['F']@weights+op.solve(q,baseline)['bill']);signal=cp['signals']@weights
    worker=None
    try:
        worker=Worker(folder/'vpp_polish_households',args.pct/100,op.edges)
        r,d,cert=equilibrium(worker,op,'vpp',target,maxiter=20,initial_signal=signal,relaxation=.005)
        assert r['local']+d['bill']<=reference+1e-9,'Stationary candidate did not improve the current VPP objective'
        cert['reference_mixture_objective']=reference
        cert['algorithm']='Fresh Anderson signal solve initialized by complete-policy correction'
        shutil.copyfile(target/'solution.npz',folder/'vpp/solution.npz')
        (folder/'vpp/summary.json').write_text(json.dumps(cert,indent=2))
        E,P,_,_=worker.config;export(folder,'vpp',r,d,op,d['signal'],E,P,cert)
        print('VPP POLISH ACCEPTED',args.pct,cert,flush=True)
    finally:
        if worker:worker.close()

if __name__=='__main__':main()
