"""Losslessly compress unused per-type trial exports from completed cases."""
from pathlib import Path
import gzip,json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/simulations/ons_regional_operator_20261102'

def main():
    count=0;saved=0
    for pct in [10,25,50,75,100]:
        folder=OUT/f'pvowner{pct}pct'
        if not (folder/'complete.json').exists():continue
        for name in ['households_production','vpp_hull_households','vpp_probe_households','vpp_polish_households']:
            paths=[]
            for pattern in ['type_*.csv','response_*.csv','full_response_*.csv','request_*.csv','checks_*.csv']:
                paths.extend((folder/name).glob(pattern))
            for p in paths:
                assert p.resolve().is_relative_to(OUT.resolve()) and p.is_file()
                raw=p.read_bytes();target=p.with_suffix('.csv.gz')
                with gzip.open(target,'wb',compresslevel=6) as f:f.write(raw)
                with gzip.open(target,'rb') as f:assert f.read()==raw
                saved+=p.stat().st_size-target.stat().st_size;count+=1
                p.unlink()
    print(json.dumps(dict(lossless=True,compressed_files=count,saved_bytes=saved)),flush=True)

if __name__=='__main__':main()
