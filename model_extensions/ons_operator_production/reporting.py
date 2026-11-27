"""Common fixed-five-minute net-demand shape and ramp reporting."""
from smooth_dispatch import np,core
from settings import REPORT_STEPS,REPORT_DT
EDGES=np.linspace(0,24,REPORT_STEPS+1)

def average(values,starts):
    return core.average_saved(np.asarray(values),np.asarray(starts),EDGES)

def terms(q,baseline):
    assert len(q)==len(baseline)==REPORT_STEPS
    flat=float(REPORT_DT*np.sum((q-baseline.mean())**2))
    ramp=float(2/REPORT_DT*np.sum(np.diff(np.r_[baseline[0],q])**2))
    return dict(shape_stress=flat+ramp,shape_flatness=flat,shape_ramp=ramp,
        peak_load=float(max(q)),minimum_load=float(min(q)),
        maximum_absolute_ramp=float(max(abs(np.diff(q)))/REPORT_DT))
