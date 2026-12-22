"""Download only pinned Coralscapes core files; resumable and SHA-256 checked."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
REPO = 'EPFL-ECEO/coralscapes'
REVISION = 'acd72c757c59db055b800dc054a2291487e4566f'
DEST = ROOT / 'data' / 'coralscapes'


def request(url, **headers):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    url = f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}?recursive=true'
    with request(url) as response:
        entries = json.load(response)
    selected = [e for e in entries if e['type'] == 'file' and
                (e['path'].startswith('data/') or e['path'] in
                 ('README.md', 'id2label.json', 'label2color.json'))]
    shards = [e for e in selected if e['path'].endswith('.parquet')]
    if len(shards) != 13:
        raise RuntimeError('Unexpected dataset layout; review before downloading')
    manifest = {'repo': REPO, 'revision': REVISION, 'license': 'Apache-2.0',
                'official_counts': {'train': 1517, 'validation': 166, 'test': 392},
                'files': []}
    for entry in selected:
        target = DEST / entry['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = entry.get('lfs', {}).get('oid')
        if target.exists() and target.stat().st_size == entry['size'] and (
                not expected or sha256(target) == expected):
            print(f"Verified existing {entry['path']}", flush=True)
        else:
            partial = target.with_suffix(target.suffix + '.partial')
            for attempt in range(6):
                try:
                    offset = partial.stat().st_size if partial.exists() else 0
                    if offset == entry['size']:
                        break
                    download_url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{entry['path']}?download=true"
                    with request(download_url, **({'Range': f'bytes={offset}-'} if offset else {})) as response:
                        append = offset > 0 and response.status == 206
                        if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                            raise RuntimeError('Unexpected range response')
                        with partial.open('ab' if append else 'wb') as output:
                            for chunk in iter(lambda: response.read(4 * 1024 * 1024), b''):
                                output.write(chunk)
                    break
                except Exception as exc:
                    print(f"Retry {attempt + 1}: {entry['path']}: {exc}", flush=True)
                    if attempt == 5:
                        raise
                    time.sleep(min(2 ** attempt, 20))
            if partial.stat().st_size != entry['size']:
                raise RuntimeError(f'Wrong size: {partial}')
            if expected and sha256(partial) != expected:
                raise RuntimeError(f'Checksum mismatch: {partial}; remove partial before retry')
            partial.replace(target)
            print(f"Downloaded and verified {entry['path']} ({entry['size']:,} bytes)", flush=True)
        manifest['files'].append({'path': entry['path'], 'size': entry['size'],
                                  'sha256': sha256(target)})
        (ROOT / 'download-manifest.partial.json').write_text(json.dumps(manifest, indent=2))
    (ROOT / 'download-manifest.partial.json').replace(ROOT / 'download-manifest.json')
    print('Core dataset download complete.', flush=True)


if __name__ == '__main__':
    main()
