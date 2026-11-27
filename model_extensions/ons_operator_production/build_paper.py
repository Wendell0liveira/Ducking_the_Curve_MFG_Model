"""Compile the manuscript with explicit arguments and retained build logs."""
from pathlib import Path
import argparse,os,subprocess,shutil,json
ROOT=Path(__file__).resolve().parents[2];PAPER=ROOT/'paper'
TEX=Path('C:/Program Files/MiKTeX/miktex/bin/x64')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preview',action='store_true');args=parser.parse_args()
    env=os.environ.copy();env['PATH']=os.pathsep.join(p for p in env.get('PATH','').split(os.pathsep) if Path(p.strip('"')).is_dir())
    out=ROOT/'tmp/pdfs/results_layout_preview' if args.preview else PAPER
    source=out/'preview.tex' if args.preview else PAPER/'main.tex'
    job=source.stem
    latex=[str(TEX/'pdflatex.exe'),'--disable-installer','-interaction=nonstopmode','-halt-on-error',
        '-output-directory='+str(out),str(source)]
    commands=[latex,latex] if args.preview else [latex,[str(TEX/'bibtex.exe'),'main'],latex,latex]
    logs=ROOT/'tmp/pdfs'/('results_preview_build' if args.preview else 'results_final_build');logs.mkdir(parents=True,exist_ok=True)
    for index,command in enumerate(commands):
        with (logs/f'pass_{index}.log').open('w') as log:
            subprocess.run(command,cwd=PAPER,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    dest=out/(job+'.pdf')
    if not args.preview:
        dest=ROOT/'output/pdf/ducking_the_curve_regional_operator.pdf'
        shutil.copyfile(PAPER/'main.pdf',dest)
    print(json.dumps(dict(pdf=str(dest),preview=args.preview,logs=str(logs))))

if __name__=='__main__':main()
