"""Run the published PV-adoption scenarios; the 15% exploration is optional."""
from pathlib import Path
import subprocess,sys
HERE=Path(__file__).resolve().parent
for solar in ([5,10,15] if '--include-15' in sys.argv else [5,10]):
    subprocess.run([sys.executable,'-u',str(HERE/'pv_growth.py'),'--solar',str(solar)],check=True)
