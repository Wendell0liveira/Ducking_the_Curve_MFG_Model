"""Read byte-identical archived inputs stored either plain or gzip-compressed."""
from pathlib import Path
import gzip,hashlib

def stored_path(path):
    path=Path(path)
    if path.exists():return path
    packed=path.with_suffix(path.suffix+'.gz')
    if packed.exists():return packed
    raise FileNotFoundError(path)

def open_source(path,mode='rt',**kwargs):
    path=stored_path(path)
    return gzip.open(path,mode,**kwargs) if path.suffix=='.gz' else path.open(mode,**kwargs)

def source_digest(path):
    digest=hashlib.sha256()
    with open_source(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()
