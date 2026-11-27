"""Solve independent BMP benchmarks while household solves run."""
import sys,subprocess,shutil
from pathlib import Path
def main():
    out=Path(sys.argv[1]).resolve()
    baseline=out/'pvowner10pct/baseline_input.csv'
    for percent in (10,25,50,75,100):
        folder=out/f'pvowner{percent}pct';folder.mkdir(exist_ok=True)
        if percent!=10:shutil.copyfile(baseline,folder/'baseline_input.csv')
        if (folder/'bmp_qp.csv').exists():continue
        energy=.4514143095272578*percent/100
        subprocess.run([sys.executable,str(Path(__file__).with_name('solve_bmp.py')),str(folder),str(energy),str(.5*energy)],check=True)
if __name__=='__main__':main()
