"""Replay and verify all household mechanisms, compressing generated samples."""
from campaign import *
import gzip
MOUT=ROOT/'results/simulations'/MECHANISMS

def compact():
    for case in MOUT.glob('pvowner*pct/*/*/summary.csv'):
        sample=case.parent/'sample_power.csv'
        if sample.exists():
            target=sample.with_suffix('.csv.gz');raw=sample.read_bytes()
            with gzip.open(target,'wb',compresslevel=6) as f:f.write(raw)
            with gzip.open(target,'rb') as f:assert f.read()==raw
            sample.unlink()
    for demand in MOUT.glob('pvowner*pct/*/demand_paths.csv'):
        target=demand.with_suffix('.csv.gz');raw=demand.read_bytes()
        with gzip.open(target,'wb',compresslevel=6) as f:f.write(raw)
        with gzip.open(target,'rb') as f:assert f.read()==raw
        demand.unlink()

def main():
    assert all((OUT/f'pvowner{p}pct/complete.json').exists() for p in [10,25,50,75,100])
    subprocess.run(['C:/Python312/python.exe',str(HERE/'prepare_mechanisms.py')],check=True)
    MOUT.mkdir(exist_ok=True)
    proc=subprocess.Popen([JULIA,'--startup-file=no','--threads=2',str(ROOT/'model_extensions/mechanism_comparisons/run.jl'),
        str(OUT),str(MOUT)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    try:
        for line in proc.stdout:
            print(line,end='',flush=True)
            if line.startswith('DONE '):compact()
        assert proc.wait()==0,'Household mechanism replay failed'
    finally:
        if proc.poll() is None:proc.terminate()
    compact()
    subprocess.run(['C:/Python312/python.exe',str(ROOT/'model_extensions/mechanism_comparisons/analyze.py'),str(OUT),str(MOUT)],check=True)

if __name__=='__main__':main()
