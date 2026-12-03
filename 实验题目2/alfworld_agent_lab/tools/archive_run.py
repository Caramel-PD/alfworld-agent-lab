"""Archive actual source used by a run, refusing hash mismatches."""
from pathlib import Path
import hashlib,zipfile

def archive_run(metadata,target):
    target=Path(target)
    if target.exists(): return
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,sha in metadata['identity']['source_hashes'].items():
            p=Path(name)
            if hashlib.sha256(p.read_bytes()).hexdigest()!=sha: raise ValueError(f'Source changed: {name}')
            archive.write(p,str(p))
        args=metadata['identity']['args']
        archive.write(args['config'])
        if args.get('manifest'): archive.write(args['manifest'])
