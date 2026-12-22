"""Exercise final-manifest promotion offline, including a resumed shard."""
import hashlib
import io
import json

import download_dataset


def test_download_resume_and_completed_manifest(monkeypatch, tmp_path):
    payload = b'example-shard-bytes'
    entries = [{'type': 'file', 'path': f'data/train-{i:05d}.parquet',
                'size': len(payload), 'lfs': {'oid': hashlib.sha256(payload).hexdigest()}}
               for i in range(13)]
    destination = tmp_path / 'dataset'
    (destination / 'data').mkdir(parents=True)
    (destination / 'data/train-00000.parquet.partial').write_bytes(payload[:5])
    ranges = []

    def request(url, **headers):
        if '/tree/' in url:
            return io.BytesIO(json.dumps(entries).encode())
        offset = int(headers.get('Range', 'bytes=0-').split('=')[1].rstrip('-'))
        ranges.append(offset)
        response = io.BytesIO(payload[offset:])
        response.status = 206 if offset else 200
        response.headers = {'Content-Range': f'bytes {offset}-{len(payload) - 1}/{len(payload)}'}
        return response

    monkeypatch.setattr(download_dataset, 'ROOT', tmp_path)
    monkeypatch.setattr(download_dataset, 'DEST', destination)
    monkeypatch.setattr(download_dataset, 'request', request)
    download_dataset.main()
    assert ranges[0] == 5
    manifest = json.loads((tmp_path / 'download-manifest.json').read_text())
    assert len(manifest['files']) == 13
    assert not (tmp_path / 'download-manifest.partial.json').exists()
    assert not list(destination.rglob('*.partial'))
    assert all((destination / e['path']).read_bytes() == payload for e in entries)
    ranges.clear()
    download_dataset.main()
    assert ranges == []  # Verified existing shards are reused.
    assert not (tmp_path / 'download-manifest.partial.json').exists()
