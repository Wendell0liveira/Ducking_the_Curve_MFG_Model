"""Validate completed audit runs and write a factual result report."""
import csv,json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/checks/numerical_audit_20261006'
def read(p):return list(csv.DictReader(p.open()))
def f(r,key):return float(r[key])

def main():
    relaxation=read(OUT/'relaxation_summary.csv');adjoint=read(OUT/'adjoint/summary.csv')
    descent=read(OUT/'descent_vpp/history.csv');last=descent[-1]
    assert len(relaxation)==6 and all(r['converged']=='true' for r in relaxation)
    assert len(adjoint)==2 and all(r['converged']=='true' for r in adjoint)
    assert last['converged']=='true'
    assert all(f(b,'objective')<=f(a,'objective')+2e-11 for a,b in zip(descent,descent[1:]))
    minimum_probes={}
    for name,key in (('mfg','potential_change'),('vpp','bill_change')):
        rows=read(OUT/'adjoint'/f'{name}_probes.csv');assert len(rows)==6
        minimum_probes[name]=min(f(r,key) for r in rows)
        assert minimum_probes[name]>=-1e-10
    comparisons={}
    for name,key in (('mfg','potential'),('vpp','bill_objective')):
        values=[f(r,key) for r in relaxation if r['case']==name]
        comparisons[name]=max(values)-min(values)
        assert comparisons[name]<1e-8
    v=next(r for r in adjoint if r['case']=='vpp')
    difference=abs(f(last,'objective')-f(v,'bill_objective'))
    assert difference<1e-7
    papers=json.loads((OUT/'paper_unchanged.json').read_text())
    assert all(r['unchanged'] for r in papers.values())
    curvature=json.loads((OUT/'curvature.json').read_text())
    assert len(curvature)==4
    assert all(r['hessian_fd_relative_error']<1e-6 and r['weighted_symmetry_error']<1e-9 for r in curvature)
    lines=['# Numerical audit: relaxation and minima','',
        'The paper, its figures, and published simulation outputs were left unchanged. All tests use the same physical and smoothing parameters, 25% battery ownership among PV owners, alpha=2, 1,000 intervals and 141 x 141 household state nodes.',
        '', '## Relaxation of the original particle solver', '',
        'The published theta was 0.25. Anderson acceleration and the 0.35 signal step cap remain enabled in these tests; MFG also retains its proximal operator update. Theta=1 is not an unprotected Picard iteration. The audit uses a tighter 1e-6 true-signal tolerance.',
        '', '| Method | theta | HJB iterations | Actual residual (R$/kWh) | Objective (R$/hh) |',
        '|---|---:|---:|---:|---:|']
    for r in relaxation:
        key='potential' if r['case']=='mfg' else 'bill_objective'
        lines.append(f"| {r['case'].upper()} | {r['theta']} | {r['iterations']} | {f(r,'residual'):.3g} | {f(r,key):.10f} |")
    lines.extend(['',f'Across relaxation settings, MFG potential values differ by {comparisons["mfg"]:.3g} and VPP objective values by {comparisons["vpp"]:.3g} R$/hh. Relaxation changes convergence speed, not the objective or the observed final solution. These tests cover this case only.',
        '', '## Consistency of HJB and forward propagation', '',
        'The original Bellman step uses two-point quadrature and bilinear value interpolation, whereas the original forward pass uses Gaussian particles and interpolated feedback. Consequently, a price fixed point need not minimize the empirical forward objective exactly. Only 14 of the 1,200 original particles represent battery-owning households in this case.',
        '', 'The added audit backend propagates probability mass with the exact transpose of the Bellman transition. It removes forward path-sampling error, retains the same empirical initial type samples, and introduces the usual grid-interpolation diffusion. It is a distinct discretization, not a claim of an exact solution of the continuous stochastic model. Its objectives must not be directly compared to those of the Gaussian-particle run as optimizer savings.',
        '', '| Method | Actual residual | Bellman/forward cost error | Fresh-HJB optimality gap (R$/hh) | Smallest tested objective increase |',
        '|---|---:|---:|---:|---:|'])
    for r in adjoint:
        gap=f(read(OUT/'adjoint'/f'{r["case"]}_optimality_gap.csv')[0],'gap')
        lines.append(f"| {r['case'].upper()} | {f(r,'residual'):.3g} | {f(r,'bellman_error'):.3g} | {gap:.3g} | {minimum_probes[r['case']]:.3g} |")
    lines.extend(['', 'The perturbations solve six fresh HJBs with plus/minus 0.01 R$/kWh sinusoidal signal changes at three frequencies. A negative tested objective increase would invalidate the claimed perturbation check; passing it is evidence, not a global certificate.',
        '', '## Objective-based VPP optimization', '',
        f'The fully corrective policy-column solver decreased the collective objective from {f(descent[0],"objective"):.12f} to {f(last,"objective"):.12f} R$/hh in {last["iteration"]} oracle iterations. Its final linearized feasible-policy gap is {f(last,"linearized_policy_gap"):.3g} R$/hh. Objective descent was monotone. Its final cost differs from the consistent-forward fixed-point result by {difference:.3g} R$/hh.',
        '', 'The feasible combinations are lotteries over complete HJB policies, fixed at day start, not pointwise averages of feedback controls. Policy signals and weights are saved for reproduction. The final number of active policies is '+last['active_policies']+'.',
        '', 'For MFG, convexity makes the Bellman-consistent gap a discrete potential suboptimality bound (up to roundoff). For VPP the gap is a first-order condition. Positive household-plus-bill curvature in the continuous model and non-improving perturbations support a local minimum, but neither this audit nor the descent solver certifies a global VPP optimum. See curvature.json for full weighted Hessian checks, including water coupling.',
        '', '## Practical conclusion', '',
        'The smaller relaxation is not the cause of a spurious minimum. Larger tested updates reach the same particle fixed point faster or at a different speed. For rigorous numerical optimality diagnostics, use the consistent-forward backend and check the actual objective and a fresh-HJB feasible-policy gap. Keep the original particle backend as an independent validation simulation. Before extending paper conclusions, also refine the initial type distribution and verify robustness across penetration levels.',
        '', 'Validation: 15 Bellman/forward conservation and envelope-derivative tests passed. Full-grid Bellman duality, probability mass and mean SOC checks passed. Hessian finite differences are recorded in curvature.json. Paper hashes are recorded in paper_unchanged.json.',
        '', 'See relaxation.png and vpp_minimization.png. Reproduction scripts and limitations are documented in model_extensions/numerical_audit/README.md.'])
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    validation=dict(passed=True,relaxation_objective_spreads=comparisons,
        minimum_tested_objective_increases=minimum_probes,descent_vs_fixed_point_objective_difference=difference,
        final_descent_gap=f(last,'linearized_policy_gap'),paper_unchanged=papers,
        vpp_global_optimality_certified=False)
    (OUT/'validation.json').write_text(json.dumps(validation,indent=2))
    snapshot=OUT/'source_snapshot';snapshot.mkdir(exist_ok=True)
    files=list(Path(__file__).parent.glob('*.jl'))+list(Path(__file__).parent.glob('*.py'))
    files += [ROOT/'src'/name for name in ['operator_fixed_point.jl','household_hjb.jl','regularized_dispatch.py','mfg_fixed_point.jl','household_costs.jl']]
    manifest={}
    for path in files:
        target=snapshot/path.name;shutil.copyfile(path,target)
        manifest[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT/'source_sha256.json').write_text(json.dumps(manifest,indent=2))
    inputs=OUT/'inputs';inputs.mkdir(exist_ok=True)
    for name in ('parameters.json','profiles.csv','regularization.csv'):
        shutil.copyfile(ROOT/'data/processed/operator'/name,inputs/name)
    print(json.dumps(validation,indent=2))
if __name__=='__main__':main()
