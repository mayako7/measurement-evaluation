"""Check publication metadata, required data integrity and browser-safe file sizes."""
from pathlib import Path
import hashlib
import json
import sys

root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'DATA_MANIFEST.json').read_text())
errors=[]
pending=[]
for f in manifest['files']:
    p=(root/f['path']).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        errors.append('Missing or invalid data path: '+f['path']);continue
    h=hashlib.sha256()
    with p.open('rb') as source:
        for chunk in iter(lambda:source.read(4*1024*1024),b''):
            h.update(chunk)
    if p.stat().st_size!=f['bytes'] or h.hexdigest()!=f['sha256']:
        errors.append('Data checksum mismatch: '+f['path'])
for filename, marker in [('LICENSE','[COPYRIGHT HOLDERS]'),('CITATION.cff','REPLACE_WITH_AUTHOR_')]:
    if marker in (root/filename).read_text(encoding='utf-8'):
        pending.append('Fill author/copyright metadata in '+filename)
optional={f['path'] for f in manifest['optional_files']}
excluded={'.git','.venv','venv','results','build','dist','wheelhouse','__pycache__'}
for p in root.rglob('*'):
    rel=p.relative_to(root)
    if set(rel.parts)&excluded or not p.is_file() or rel.as_posix() in optional:
        continue
    if p.stat().st_size>=25*1024**2:
        errors.append('Move large file out of source upload: '+rel.as_posix())
result={'status':'FAIL' if errors else 'AUTHOR_METADATA_PENDING' if pending else 'PASS',
        'required_data_files_checked':len(manifest['files']),'errors':errors,'author_actions':pending}
print(json.dumps(result,indent=2))
sys.exit(1 if errors else 2 if pending else 0)
