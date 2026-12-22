"""Cloud backend: Clerk token verification, Supabase store (against an in-memory fake), API permissions."""
import io
import json
import time
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import numpy as np
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from PIL import Image

from cloud.app import create_cloud_app
from cloud.clerk_auth import ClerkAuth
from cloud.supabase_store import SupabaseStore

ORIGIN = 'https://coralspotter.example'
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PUBLIC_PEM = KEY.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()


def token(sub='user_a', azp=ORIGIN, role=None, exp_in=300, key=KEY):
    claims = {'sub': sub, 'azp': azp, 'exp': int(time.time()) + exp_in, 'nbf': int(time.time()) - 5, 'iat': int(time.time())}
    if role:
        claims['role'] = role
    return jwt.encode(claims, key, algorithm='RS256')


# ----------------------------------------------------------------------------- fake Supabase
class FakeSupabase:
    def __init__(self):
        self.rows, self.objects, self.calls = [], {}, []

    def handler(self, request):
        self.calls.append((request.method, request.url.path))
        assert request.headers['apikey'] == 'service-key' and request.headers['authorization'] == 'Bearer service-key'
        path, query = request.url.path, parse_qs(urlparse(str(request.url)).query)
        if path == '/rest/v1/contributions':
            return self.table(request, query)
        if path == '/rest/v1/rpc/contributions_today':
            user = json.loads(request.content)['user_id']
            return httpx.Response(200, json=sum(r['contributor_id'] == user for r in self.rows))
        if path == '/rest/v1/rpc/contribution_stats':
            return httpx.Response(200, json=self.stats())   # same shape as contribution_stats() in schema.sql
        if path == '/storage/v1/object/sign/contributions':
            paths = json.loads(request.content)['paths']
            return httpx.Response(200, json=[{'path': p, 'signedURL': f'/object/sign/contributions/{p}?token=t'} for p in paths if p in self.objects])
        if path.startswith('/storage/v1/object/contributions'):
            return self.storage(request, path[len('/storage/v1/object/contributions'):].lstrip('/'))
        return httpx.Response(404)

    def stats(self):
        count = lambda key, value: sum(r.get(key) == value for r in self.rows)
        covers = [r['coral_cover'] for r in self.rows if r.get('coral_cover') is not None]
        days = {}
        for r in self.rows:
            days[r['created_at'][:10]] = days.get(r['created_at'][:10], 0) + 1
        return {'schema_version': 1, 'total': len(self.rows),
                'by_status': {k: count('status', k) for k in ('unreviewed', 'accepted', 'rejected')},
                'by_rating': {k: count('rating', k) for k in ('correct', 'partly', 'wrong')},
                'by_label_source': {k: count('label_source', k) for k in ('model_pseudo_label', 'human_corrected')},
                'with_feedback': sum(r.get('rating') is not None for r in self.rows),
                'mean_coral_cover': sum(covers) / len(covers) if covers else None,
                'submissions': sum(r['times_submitted'] for r in self.rows),
                'daily': [{'day': d, 'count': c} for d, c in sorted(days.items())],
                'label_source': 'model pseudo-labels unless corrected by a person (human_corrected)'}

    def match(self, query):
        out = self.rows
        for key, values in query.items():
            if key in ('select', 'order', 'limit', 'offset'):
                continue
            op, _, value = values[0].partition('.')
            assert op == 'eq'
            out = [r for r in out if str(r.get(key)) == value]
        return out

    def table(self, request, query):
        if request.method == 'GET':
            rows = sorted(self.match(query), key=lambda r: r['created_at'], reverse='created_at.desc' in query.get('order', [''])[0])
            offset, limit = int(query.get('offset', ['0'])[0]), int(query.get('limit', ['1000'])[0])
            return httpx.Response(200, json=rows[offset:offset + limit])
        if request.method == 'POST':
            row = json.loads(request.content)
            if any(r['pixel_sha256'] == row['pixel_sha256'] for r in self.rows):
                return httpx.Response(409, json={'code': '23505'})
            self.rows.append({'created_at': f'2026-11-27T00:00:{len(self.rows):02d}Z', 'status': 'unreviewed', 'rating': None,
                              'wrong_category_ids': [], 'times_submitted': 1, 'label_source': 'model_pseudo_label', **row})
            return httpx.Response(201)
        if request.method == 'PATCH':
            rows = self.match(query)
            for r in rows:
                r.update(json.loads(request.content))
            return httpx.Response(200, json=rows)
        return httpx.Response(405)

    def storage(self, request, key):
        if request.method == 'POST':
            if key in self.objects and request.headers.get('x-upsert') != 'true':
                return httpx.Response(409)
            self.objects[key] = (request.content, request.headers['content-type'])
            return httpx.Response(200, json={'Key': key})
        if request.method == 'GET':
            return httpx.Response(200, content=self.objects[key][0]) if key in self.objects else httpx.Response(404)
        if request.method == 'DELETE':
            for prefix in json.loads(request.content)['prefixes']:
                self.objects.pop(prefix, None)
            return httpx.Response(200, json=[])
        return httpx.Response(405)


@pytest.fixture
def fake():
    return FakeSupabase()


@pytest.fixture
def store(fake):
    return SupabaseStore('https://proj.supabase.co', 'service-key', http=httpx.Client(transport=httpx.MockTransport(fake.handler)))


@pytest.fixture
def auth():
    return ClerkAuth(jwt_key=PUBLIC_PEM, authorized_parties=[ORIGIN, 'http://localhost:8780'], secret_key='')


def jpeg_with_gps(seed=0, size=(3000, 1500)):
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x8825] = {2: (1.0, 2.0, 3.0)}
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', exif=exif, quality=70)
    return buffer.getvalue()


def png(array, mode=None):
    buffer = io.BytesIO()
    Image.fromarray(array, mode).save(buffer, format='PNG')
    return buffer.getvalue()


def upload(client, user='user_a', seed=0, labels=None, role=None):
    labels = labels if labels is not None else np.full((128, 256), 5, np.uint8)
    files = {'photo': ('p.jpg', jpeg_with_gps(seed), 'image/jpeg'), 'labels': ('l.png', png(labels), 'image/png'),
             'confidence': ('c.png', png(np.full(labels.shape, 200, np.uint8)), 'image/png')}
    summary = json.dumps({'model': {'model_version': 'm1', 'onnx_sha256': 'abc'}, 'runtime': 'onnxruntime-web',
                          'coral_cover_fraction': 0.2, 'mean_confidence': 0.7})
    return client.post('/api/contributions', files=files, data={'summary': summary},
                       headers={'Authorization': f'Bearer {token(user, role=role)}'})


def bearer(user='user_a', role=None):
    return {'Authorization': f'Bearer {token(user, role=role)}'}


# ----------------------------------------------------------------------------- auth
def test_token_verification_and_roles(auth):
    assert auth.verify(token()).role == 'contributor'
    assert auth.verify(token(role='reviewer')).is_reviewer
    assert auth.verify(token(azp='http://localhost:8780/')).id == 'user_a'      # trailing slash tolerated
    for bad in (token(azp='https://evil.example'), token(exp_in=-60),
                token(key=rsa.generate_private_key(public_exponent=65537, key_size=2048)),
                jwt.encode({'sub': 'x', 'exp': int(time.time()) + 60, 'nbf': 0}, KEY, algorithm='RS256')):   # no azp
        with pytest.raises(Exception) as error:
            auth.verify(bad)
        assert getattr(error.value, 'status_code', None) == 401
    with pytest.raises(RuntimeError):
        ClerkAuth(jwt_key=PUBLIC_PEM, authorized_parties=[])                      # never accept any origin


def test_role_lookup_falls_back_to_clerk_api_and_caches():
    seen = []

    def clerk(request):
        seen.append(request.url.path)
        assert request.headers['authorization'] == 'Bearer sk_test'
        return httpx.Response(200, json={'public_metadata': {'role': 'reviewer'}})
    auth = ClerkAuth(jwt_key=PUBLIC_PEM, authorized_parties=[ORIGIN], secret_key='sk_test', http=httpx.Client(transport=httpx.MockTransport(clerk)))
    assert auth.verify(token('user_r')).is_reviewer and auth.verify(token('user_r')).is_reviewer
    assert seen == ['/v1/users/user_r']


# ----------------------------------------------------------------------------- store + API
def test_contribute_strips_metadata_dedupes_and_signs_urls(store, auth, fake):
    client = TestClient(create_cloud_app(store, auth))
    assert client.post('/api/contributions').status_code == 401
    first = upload(client)
    assert first.status_code == 200 and first.json()['created'] is True
    item_id = first.json()['id']
    assert upload(client, user='user_b').json() == {'id': item_id, 'created': False}            # same pixels, other user
    photo = Image.open(io.BytesIO(fake.objects[f'{item_id}/photo.jpg'][0]))
    assert max(photo.size) == 2048 and not photo.getexif() and 'exif' not in photo.info
    assert {k.split('/')[1] for k in fake.objects} == {'photo.jpg', 'pseudo_label.png', 'confidence.png', 'overlay.jpg', 'thumb.jpg'}
    row = fake.rows[0]
    assert row['contributor_id'] == 'user_a' and row['times_submitted'] == 2 and (row['label_width'], row['label_height']) == (256, 128)
    items = client.get('/api/contributions', headers=bearer()).json()['items']
    assert items[0]['thumb_url'].startswith('https://proj.supabase.co/storage/v1/object/sign/contributions/')
    assert 'pixel_sha256' not in items[0]
    assert client.get('/api/contributions/stats', headers=bearer()).json()['total'] == 1
    me = client.get('/api/me', headers=bearer()).json()
    assert me['role'] == 'contributor' and me['contributions_today'] == 1


def test_upload_validation_quota_and_size(store, auth):
    client = TestClient(create_cloud_app(store, auth, max_per_day=1))
    assert upload(client, labels=np.full((128, 256), 40, np.uint8)).status_code == 422          # bad label ID
    assert upload(client, labels=np.zeros((128, 256), np.uint8)).status_code == 422             # 0 not allowed in predictions
    assert upload(client).status_code == 200
    assert upload(client, seed=1).status_code == 429                                           # daily quota
    big = client.post('/api/contributions', headers={**bearer('user_c'), 'Content-Length': str(5 * 1024 * 1024)},
                      files={'photo': ('p.jpg', b'x', 'image/jpeg'), 'labels': ('l.png', b'x', 'image/png'),
                             'confidence': ('c.png', b'x', 'image/png')}, data={'summary': '{}'})
    assert big.status_code in (413, 422)


def test_permissions_feedback_review_and_correction(store, auth, fake):
    client = TestClient(create_cloud_app(store, auth))
    item_id = upload(client).json()['id']
    body = {'rating': 'partly', 'wrong_category_ids': [5], 'site': 'Reef A'}
    assert client.post(f'/api/contributions/{item_id}/feedback', json=body, headers=bearer('user_b')).status_code == 403
    assert client.post(f'/api/contributions/{item_id}/feedback', json=body, headers=bearer()).json()['site'] == 'Reef A'
    assert client.post(f'/api/contributions/{item_id}/feedback', json={'rating': 'great'}, headers=bearer()).status_code == 422
    assert client.post(f'/api/contributions/{item_id}/review', json={'status': 'accepted'}, headers=bearer()).status_code == 403
    reviewed = client.post(f'/api/contributions/{item_id}/review', json={'status': 'accepted'}, headers=bearer('user_r', 'reviewer')).json()
    assert reviewed['status'] == 'accepted' and reviewed['reviewed_by'] == 'user_r'
    corrected = np.full((128, 256), 10, np.uint8)
    corrected[:8] = 0
    bad = client.post(f'/api/contributions/{item_id}/label', content=png(np.zeros((5, 5), np.uint8)), headers=bearer())
    assert bad.status_code == 422
    rgba = np.dstack([corrected, corrected, corrected, np.full(corrected.shape, 255, np.uint8)])      # browser canvas output
    saved = client.post(f'/api/contributions/{item_id}/label', content=png(rgba), headers=bearer('user_r', 'reviewer'))
    assert saved.status_code == 200 and saved.json()['label_source'] == 'human_corrected'
    stored = np.asarray(Image.open(io.BytesIO(fake.objects[f'{item_id}/corrected_label.png'][0])))
    assert set(np.unique(stored)) == {0, 10}
    assert client.get('/api/contributions/' + 'f' * 32, headers=bearer()).status_code == 404
    assert client.get('/api/contributions/../etc', headers=bearer()).status_code == 404
    assert [r['id'] for r in store.accepted()] == [item_id]


def test_storage_outage_is_reported_without_details(auth):
    broken = SupabaseStore('https://proj.supabase.co', 'service-key', http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    response = TestClient(create_cloud_app(broken, auth)).get('/api/contributions/stats', headers=bearer())
    assert response.status_code == 502 and 'supabase' not in response.text.lower()


def test_export_accepted_feeds_training_and_prefers_corrections(store, auth, fake, tmp_path):
    from cloud.export_accepted import export
    from contributions import DatasetIndex
    import train
    client = TestClient(create_cloud_app(store, auth))
    first = upload(client, seed=0, labels=np.full((128, 256), 10, np.uint8)).json()['id']
    second = upload(client, seed=1).json()['id']
    third = upload(client, seed=2).json()['id']                                   # never accepted
    client.post(f'/api/contributions/{first}/feedback', json={'wrong_category_ids': [10]}, headers=bearer())
    corrected = np.full((128, 256), 5, np.uint8)
    corrected[:4] = 0
    client.post(f'/api/contributions/{second}/label', content=png(corrected), headers=bearer())
    for item in (first, second):
        client.post(f'/api/contributions/{item}/review', json={'status': 'accepted'}, headers=bearer('rev', 'reviewer'))
    index = DatasetIndex({'validation': set()}, {'validation': np.zeros((0, 32, 32, 3), np.float32)})
    manifest = export(store, tmp_path / 'out', dataset_index=index)
    assert manifest['items'] == 2 and manifest['items_by_label_source'] == {'model_pseudo_label': 1, 'human_corrected': 1}
    assert manifest['wrong_category_pixels_set_unlabelled'] > 0
    rows, provenance = train.load_extra_training([tmp_path / 'out'])
    labels = [np.asarray(Image.open(io.BytesIO(r['label']['bytes']))) for r in rows]
    images = [Image.open(io.BytesIO(r['image']['bytes'])) for r in rows]
    assert all(l.shape == (img.height, img.width) for l, img in zip(labels, images))
    assert set(np.unique(labels[0])) == {0}                                        # every pixel was a "wrong" category
    assert set(np.unique(labels[1])) == {0, 5}                                     # human correction kept as drawn
    assert provenance[0]['label_source'] == 'mixed'
    import pyarrow.parquet as pq
    exported = {r['contribution_id'] for r in pq.read_table(tmp_path / 'out' / 'data' / 'contributed-00000-of-00001.parquet', columns=['contribution_id']).to_pylist()}
    assert exported == {first, second} and third not in exported              # unreviewed items never exported
    exact = DatasetIndex({'validation': {fake.rows[0]['pixel_sha256']}}, {'validation': np.zeros((0, 32, 32, 3), np.float32)})
    assert export(store, tmp_path / 'dup', dataset_index=exact)['dataset_duplicate_check']['excluded']['validation_exact'] == 1
