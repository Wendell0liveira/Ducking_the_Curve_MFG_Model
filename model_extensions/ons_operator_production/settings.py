"""Single configuration for every current-paper method and ownership level."""
import hashlib,json
ENTROPY=.0125
PAPER_ENTROPY=.025
BARRIER=5e-9
OPERATOR_STEPS=288
HOUSEHOLD_STEPS=1000
NB=141
ND=141
PENETRATIONS=[10,25,50,75,100]
REPORT_STEPS=288
REPORT_DT=24/REPORT_STEPS
EXPERIMENT='ons_regional_operator_entropy0125_20261103'
MECHANISMS='mechanism_comparisons_entropy0125_20261103'

def configuration():
    return dict(entropy=ENTROPY,barrier=BARRIER,operator_intervals=OPERATOR_STEPS,
        household_intervals=HOUSEHOLD_STEPS,Nb=NB,Nd=ND,reporting_intervals=REPORT_STEPS,
        reporting_minutes=60*REPORT_DT,shape_source='exact five-minute mean aggregate net demand',
        bmp_objective_grid='same fixed five-minute grid',coupling='energy-preserving averages and weighted adjoints')

def signature():return hashlib.sha256(json.dumps(configuration(),sort_keys=True).encode()).hexdigest()
