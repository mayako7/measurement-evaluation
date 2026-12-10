"""Install verified optional inputs from the separately distributed data ZIP."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def install(archive, root):
    expected = {f['path']: f for f in json.loads((root / 'DATA_MANIFEST.json').read_text())['optional_files']}
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        names = [i.filename for i in entries]
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise ValueError('Archive entries differ from the declared optional-data manifest.')
        for i in entries:
            rel = PurePosixPath(i.filename)
            if rel.is_absolute() or '..' in rel.parts or '\\' in i.filename or (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Unsafe archive entry: ' + i.filename)
            f = expected[i.filename]
            dest = (root / str(rel)).resolve()
            if not dest.is_relative_to(root) or i.file_size != f['bytes']:
                raise ValueError('Invalid destination or file size: ' + i.filename)
            if dest.exists():
                if not dest.is_file() or dest.stat().st_size != f['bytes'] or digest(dest) != f['sha256']:
                    raise FileExistsError('Refusing to replace different existing file: ' + str(dest))
                print('Verified existing ' + i.filename, flush=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=dest.name + '.', suffix='.part', dir=dest.parent)
            tmp = Path(temporary)
            try:
                with os.fdopen(fd, 'wb') as stream, z.open(i) as source:
                    shutil.copyfileobj(source, stream, 4 * 1024 * 1024)
                if tmp.stat().st_size != f['bytes'] or digest(tmp) != f['sha256']:
                    raise ValueError('Checksum mismatch: ' + i.filename)
                # Exclusive creation also protects against a concurrent writer.
                with dest.open('xb') as stream, tmp.open('rb') as source:
                    shutil.copyfileobj(source, stream, 4 * 1024 * 1024)
            finally:
                tmp.unlink(missing_ok=True)
            print('Installed ' + i.filename, flush=True)
    print('PASS: all optional data files installed and verified.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--repository', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    install(args.archive.resolve(), args.repository.resolve())

if __name__ == '__main__':
    main()
