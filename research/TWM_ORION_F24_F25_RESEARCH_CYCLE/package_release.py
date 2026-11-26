#!/usr/bin/env python3
"""Rebuild checksums and the single TWM ORION F24–F25 research ZIP."""
from pathlib import Path
import hashlib,zipfile
R=Path(__file__).resolve().parent
OUT=R.parent/(R.name+'_2026-11-06.zip')
def paths():
    return sorted((p for p in R.rglob('*') if p.is_file() and not ({'dependency','__pycache__'} & set(p.relative_to(R).parts)) and p.name!='MANIFEST_SHA256.txt' and not p.name.endswith('.pid') and not p.name.endswith('.pyc')),key=lambda p:str(p.relative_to(R)))
items=paths()
manifest=R/'MANIFEST_SHA256.txt'
manifest.write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(R))+'\n' for p in items))
with zipfile.ZipFile(OUT,'w') as z:
    for p in items+[manifest]:
        kind=zipfile.ZIP_STORED if p.suffix=='.zip' else zipfile.ZIP_DEFLATED
        z.write(p,arcname=str(Path(R.name)/p.relative_to(R)),compress_type=kind,compresslevel=4 if kind==zipfile.ZIP_DEFLATED else None)
with zipfile.ZipFile(OUT) as z:
    issue=z.testzip()
    assert issue is None,issue
    assert len(z.namelist())==len(items)+1
print('ZIP CREATED',OUT,'files',len(items)+1,'bytes',OUT.stat().st_size)
