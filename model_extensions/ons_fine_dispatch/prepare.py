"""Build four-subsystem data from public ONS archives; no paper changes."""
from pathlib import Path
import sys, csv, json, hashlib
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from archived_inputs import open_source,source_digest
sys.path.insert(0,str(ROOT/'.local/python/ons_bess_dependencies'))
import numpy as np
HERE=Path(__file__).resolve().parent
RAW=ROOT/'model_extensions/brazil_operator_calibration/data/raw'
SUBS=['N','NE','SE','S']
LINKS=[('N','NE'),('N','SE'),('NE','SE'),('SE','S')]

def rows(path):
    with open_source(path,encoding='utf-8-sig',newline='') as f: yield from csv.DictReader(f,delimiter=';')

def main():
    cfg=json.loads((ROOT/'model_extensions/grid_operator_calibration/data/parameters.json').read_text())
    archive=json.loads((ROOT/'model_extensions/grid_operator_calibration/data/days.json').read_text())
    for manifest,folder in [(cfg['source_manifest'],RAW),(json.loads((HERE/'data/raw/manifest.json').read_text()),HERE/'data/raw')]:
        for item in manifest:
            assert source_digest(folder/item['file'])==item['sha256']
    bal=defaultdict(lambda:np.zeros((4,24,6)))
    for row in rows(RAW/'balance.csv'):
        day=row['din_instante'][:10]; sub=row['id_subsistema'].strip()
        if day not in archive or sub not in SUBS:continue
        bal[day][SUBS.index(sub),int(row['din_instante'][11:13])]=[float(row[k]) for k in
            ['val_gerhidraulica','val_gertermica','val_gereolica','val_gersolar','val_carga','val_intercambio']]
    hcap=defaultdict(lambda:np.zeros((4,24)))
    for row in rows(RAW/'availability.csv'):
        day=row['din_instante'][:10]
        if day in archive and row['id_tipousina']=='UHE':
            hcap[day][SUBS.index(row['id_subsistema'].strip()),int(row['din_instante'][11:13])]+=float(row['val_dispoperacional'])
    plant_region={}; mmgd=defaultdict(lambda:np.zeros((4,24)))
    wanted={p['ons_id'] for p in cfg['plants']}
    for row in rows(RAW/'generation.csv'):
        day=row['din_instante'][:10]
        if day not in archive:continue
        region=SUBS.index(row['id_subsistema'].strip())
        if row['id_ons'] in wanted:plant_region[row['id_ons']]=region
        if 'MMGD' in row['cod_modalidadeoperacao'] and row['nom_tipousina']=='FOTOVOLTAICA':
            mmgd[day][region,int(row['din_instante'][11:13])]+=float(row['val_geracao'] or 0)
    plant_subs=np.array([plant_region[p['ons_id']] for p in cfg['plants']])
    flows=defaultdict(lambda:np.zeros((4,24)))
    for row in rows(HERE/'data/raw/interchange.csv'):
        day=row['din_instante'][:10]
        if day not in archive:continue
        pair=(row['id_subsistema_origem'].strip(),row['id_subsistema_destino'].strip())
        flows[day][LINKS.index(pair),int(row['din_instante'][11:13])]=float(row['val_intercambiomwmed'])
    storage=defaultdict(lambda:np.zeros((4,2)))
    for row in rows(HERE/'data/raw/storage_subsystems.csv'):
        storage[row['ear_data']][SUBS.index(row['id_subsistema'].strip())]=[
            float(row['ear_verif_subsistema_mwmes'])*720,float(row['ear_max_subsistema'])*720]
    cm=defaultdict(lambda:np.zeros((4,48)))
    for row in rows(RAW/'cmo.csv'):
        day=row['din_instante'][:10]
        if day not in archive:continue
        t=int(row['din_instante'][11:13])*2+int(row['din_instante'][14:16])//30
        cm[day][SUBS.index(row['id_subsistema'].strip()),t]=float(row['val_cmo'])
    train=cfg['training_dates']; hs=np.concatenate([bal[d][:,:,0] for d in train],axis=1)
    dh=np.diff(hs,axis=1)
    envelopes=[dict(minimum_mw=float(np.quantile(hs[r],.01))*.9,
        ramp_up_mw_h=float(max(dh[r]))*1.1,ramp_down_mw_h=float(max(-dh[r]))*1.1) for r in range(4)]
    # Observed flows identify a working envelope, not engineering line ratings.
    flow_train=np.concatenate([flows[d] for d in train],axis=1)
    line_cap=np.max(abs(flow_train),axis=1)*1.1
    weights=np.sum([bal[d][:,:,4].sum(axis=1) for d in train],axis=0);weights/=weights.sum()
    incidence=np.zeros((4,4))
    for j,(origin,dest) in enumerate(LINKS):
        incidence[SUBS.index(origin),j]=-1;incidence[SUBS.index(dest),j]=1
    from datetime import date,timedelta
    days={}
    for day in archive:
        d=archive[day]; prev=(date.fromisoformat(day)-timedelta(days=1)).isoformat()
        if prev not in bal:continue
        b=bal[day]; th=np.array(d['thermal_observed_mw'])
        fixed=np.array([b[r,:,1]-th[plant_subs==r].sum(axis=0) for r in range(4)])
        solar=b[:,:,3]-mmgd[day]
        assert min(fixed.min(),solar.min())>-1e-4
        generation=b[:,:,:4].sum(axis=2)-mmgd[day]
        requirement=generation+incidence@flows[day]
        assert requirement.min()>0
        assert max(abs(requirement.sum(axis=0)-np.array(d['central_requirement_mw'])))<.1
        days[day]=dict(hydro_mw=b[:,:,0].tolist(),hydro_capacity_mw=hcap[day].tolist(),
            fixed_thermal_mw=np.maximum(fixed,0).tolist(),wind_mw=b[:,:,2].tolist(),solar_mw=np.maximum(solar,0).tolist(),
            central_requirement_mw=requirement.tolist(),initial_hydro_mw=bal[prev][:,-1,0].tolist(),
            initial_storage_mwh=storage[prev][:,0].tolist(),storage_capacity_mwh=storage[prev][:,1].tolist(),
            thermal_capacity_mw=d['thermal_capacity_mw'],thermal_cost_brl_mwh=d['thermal_cost_brl_mwh'],
            initial_thermal_mw=d['initial_thermal_mw'],cmo_brl_mwh=cm[day].tolist(),
            observed_interchange_mw=flows[day].tolist())
    out=dict(subsystems=SUBS,links=LINKS,incidence=incidence.tolist(),plant_regions=plant_subs.tolist(),
        household_region_weights=weights.tolist(),line_capacity_mw=line_cap.tolist(),
        line_capacity_status='1.1 times maximum absolute training flow; empirical scenario envelope, not ONS rated limits',
        hydro_envelopes=envelopes,days=days)
    (HERE/'data/regional.json').write_text(json.dumps(out),encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k!='days'},indent=2))

if __name__=='__main__':main()
