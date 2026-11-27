"""Isolated VPP signal audit; never changes accepted simulations or manuscript."""
from smooth_dispatch import *
import argparse, csv

SOURCE = ROOT / 'results/simulations/ons_regional_operator_20261102'
DEST = ROOT / 'results/diagnostics/vpp_signal_20261103'


def table(path):
    return np.genfromtxt(path, delimiter=',', names=True, ndmin=1)


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def shape(q, a, dt):
    flat = float(dt * np.sum((q - a.mean())**2))
    ramp = float(2 / dt * np.sum(np.diff(np.r_[a[0], q])**2))
    return flat, ramp


def metrics():
    rows = []
    for steps in [1000, 288, 96]:
        edges = np.linspace(0, 24, steps + 1); dt = 24 / steps
        a0 = table(SOURCE / 'pvowner10pct/baseline/trajectory.csv')
        a = core.average_saved(a0['Q'], a0['hour'], edges)
        b0 = table(SOURCE / 'pvowner100pct/bmp/trajectory.csv')
        b = core.average_saved(b0['Q'], b0['hour'], edges)
        sa = sum(shape(a, a, dt)); sb = sum(shape(b, a, dt))
        for pct in [10, 25, 50, 75, 100]:
            for method in ['baseline', 'tou', 'mfg', 'vpp', 'bess', 'bmp']:
                d = table(SOURCE / f'pvowner{pct}pct/{method}/trajectory.csv')
                q = core.average_saved(d['Q'], d['hour'], edges)
                flat, ramp = shape(q, a, dt)
                rows.append(dict(steps=steps, minutes=60*dt, penetration=pct,
                    method=method, flat=flat, ramp=ramp, shape=flat+ramp,
                    recovery=100*(sa-flat-ramp)/(sa-sb),
                    max_ramp=float(max(abs(np.diff(q)))/dt), peak=float(max(q))))
    write_rows(DEST / 'shape_grid_comparison.csv', rows)
    print('FIXED GRID METRICS', json.dumps([r for r in rows if r['method'] in ['mfg', 'vpp'] and r['steps'] in [1000, 288]]), flush=True)


def roughness(y):
    delta = np.diff(y)
    return dict(min=float(min(y)), max=float(max(y)),
        largest_drop=float(-min(delta)), largest_jump=float(max(abs(delta))),
        total_variation=float(sum(abs(delta))),
        second_difference_rms=float(np.sqrt(np.mean(np.diff(y, n=2)**2))))


def evaluate(pct, n, ef, bf, derivative=False):
    name = f'p{pct}_n{n}_e{ef:g}_b{bf:g}'
    path = DEST / (name + '.json')
    if path.exists():
        print('EXISTING', name, flush=True); return
    op = SmoothOperator(n=n, entropy=.000625*ef, barrier=5e-9*bf)
    op.cache_path = DEST / f'warm_{pct}_{n}.npz'
    if not op.cache_path.exists() and (DEST / f'warm_{n}.npz').exists():
        with np.load(DEST / f'warm_{n}.npz') as warm:
            op.previous = dict(v=warm['v'].copy(), b=warm['b'].copy())
    if op.cache_path.exists():
        with np.load(op.cache_path) as warm:
            op.previous = dict(v=warm['v'].copy(), b=warm['b'].copy())
    f = SOURCE / f'pvowner{pct}pct'
    d = table(f / 'vpp/trajectory.csv'); a = table(f / 'baseline/trajectory.csv')
    q = core.average_saved(d['Q'], d['hour'], op.edges)
    baseline = core.average_saved(a['Q'], a['hour'], op.edges)
    state = op.solve(q, baseline)
    v = op.previous['v'].copy(); rhs = op.previous['b'].copy()
    _, g, h = op.objective(v, op.barrier)
    _, schur, _ = op.factor(h)
    adjoint = schur(op.D @ q)
    label_effect = {}
    for label in sorted(set(op.op.labels[op.urows])):
        ids = np.flatnonzero(op.op.labels[op.urows] == label) + op.ne
        component = np.zeros(len(adjoint)); component[ids] = adjoint[ids]
        effect = np.asarray(op.D.T @ component).ravel() / op.dt
        label_effect[label] = roughness(effect)
    j = int(np.argmax(abs(np.diff(state['signal']))) + 1)
    J = None; checks = []
    if derivative:
        J = np.column_stack([state['jacobian_action'](e) for e in np.eye(n)])
        for coordinate in sorted(set([j, max(0, j-1)])):
            direction = np.zeros(n); direction[coordinate] = 1
            for eps in [2e-5, 2e-6, 2e-7]:
                op.previous = dict(v=v.copy(), b=rhs.copy())
                up = op.solve(q+eps*direction, baseline)
                op.previous = dict(v=v.copy(), b=rhs.copy())
                dn = op.solve(q-eps*direction, baseline)
                numerical = (up['price']-dn['price'])/(2*eps)
                numerical_signal = (up['bill']-dn['bill'])/(2*eps*op.dt)
                checks.append(dict(coordinate=coordinate, hour=coordinate*op.dt, eps=eps,
                    jacobian_max_error=float(max(abs(numerical-J[:, coordinate]))),
                    jacobian_relative_error=float(np.linalg.norm(numerical-J[:, coordinate])/max(np.linalg.norm(J[:,coordinate]), 1e-12)),
                    analytic_signal=float(state['signal'][coordinate]),
                    numerical_signal=float(numerical_signal),
                    signal_error=float(abs(numerical_signal-state['signal'][coordinate]))))
                print('LOCAL DERIVATIVE', name, checks[-1], flush=True)
    resources = np.vstack([state['hydro'], state['thermal']])
    cap_dist = op.op.caps - resources; floor_dist = resources-op.op.lower
    events = []
    for k in np.argsort(abs(np.diff(state['signal'])))[-12:][::-1]+1:
        events.append(dict(hour=float(k*op.dt), signal_before=float(state['signal'][k-1]),
            signal_after=float(state['signal'][k]), price_change=float(state['price'][k]-state['price'][k-1]),
            q_change=float(q[k]-q[k-1]),
            capped_before=int(np.sum(cap_dist[:,k-1]<1e-4)), capped_after=int(np.sum(cap_dist[:,k]<1e-4)),
            floor_before=int(np.sum(floor_dist[:,k-1]<1e-4)), floor_after=int(np.sum(floor_dist[:,k]<1e-4))))
    result = dict(name=name, penetration=pct, n=n, entropy_factor=ef, barrier_factor=bf,
        balance=state['balance_error'], stationarity=state['stationarity'],
        price=roughness(state['price']), signal=roughness(state['signal']),
        sensitivity_term=roughness(state['signal']-state['price']),
        bill=state['bill'], physical_cost=state['physical_cost'], elapsed=state['elapsed'],
        label_effect=label_effect, events=events, derivatives=checks)
    if J is not None:
        result.update(jacobian_symmetry=float(np.max(abs(J-J.T))),
            jacobian_min_eigenvalue=float(np.linalg.eigvalsh((J+J.T)/2).min()))
    payload = dict(hour=op.edges[:-1], q=q, baseline=baseline, price=state['price'],
        signal=state['signal'], hydro=state['hydro'], thermal=state['thermal'],
        v=v, rhs=rhs, cap_dist=cap_dist, floor_dist=floor_dist)
    if J is not None: payload['jacobian'] = J
    np.savez_compressed(DEST/(name+'.npz'), **payload)
    path.write_text(json.dumps(result, indent=2))
    print('COMPLETED AUDIT', json.dumps({k:result[k] for k in ['name', 'balance', 'stationarity', 'price', 'signal', 'elapsed']}), flush=True)


def targeted_drops():
    rows = []
    for pct, coordinate in [(25, 198), (100, 248)]:
        with np.load(DEST/f'p{pct}_n288_e1_b1.npz') as saved:
            q=saved['q'].copy(); baseline=saved['baseline'].copy()
            v=saved['v'].copy(); b=saved['rhs'].copy(); J=saved['jacobian'].copy()
        op=SmoothOperator(n=288); op.cache_path=DEST/f'warm_targeted_{pct}.npz'
        op.previous=dict(v=v.copy(), b=b.copy()); state=op.solve(q, baseline)
        direction=np.eye(288)[coordinate]
        for eps in [2e-6, 2e-7]:
            op.previous=dict(v=v.copy(), b=b.copy()); up=op.solve(q+eps*direction, baseline)
            op.previous=dict(v=v.copy(), b=b.copy()); dn=op.solve(q-eps*direction, baseline)
            numerical=(up['bill']-dn['bill'])/(2*eps*op.dt)
            row=dict(penetration=pct, hour=coordinate/12, eps=eps,
                analytic=float(state['signal'][coordinate]), numerical=float(numerical),
                signal_error=float(abs(numerical-state['signal'][coordinate])),
                price_jacobian_max_error=float(max(abs((up['price']-dn['price'])/(2*eps)-J[:,coordinate]))))
            rows.append(row); print('TARGETED_DROP', json.dumps(row), flush=True)
    (DEST/'targeted_drop_derivatives.json').write_text(json.dumps(rows, indent=2))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--metrics', action='store_true')
    p.add_argument('--targeted-drops', action='store_true')
    p.add_argument('--pct', type=int, default=25); p.add_argument('--n', type=int, default=288)
    p.add_argument('--entropy-factor', type=float, default=1); p.add_argument('--barrier-factor', type=float, default=1)
    p.add_argument('--derivative', action='store_true'); args=p.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.metrics: metrics()
    elif args.targeted_drops: targeted_drops()
    else: evaluate(args.pct, args.n, args.entropy_factor, args.barrier_factor, args.derivative)


if __name__ == '__main__': main()
