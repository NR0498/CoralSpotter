"""Contribution store on Supabase (Postgres via PostgREST + a private Storage bucket), using httpx only.

Environment:
  SUPABASE_URL                 https://<project>.supabase.co
  SUPABASE_SERVICE_ROLE_KEY    server-only key (never expose to the browser)
  SUPABASE_BUCKET              optional, default "contributions"

Objects per contribution, under <id>/: photo.jpg, pseudo_label.png, confidence.png, overlay.jpg,
thumb.jpg and (after a human correction) corrected_label.png.
"""
import json
import os
import time
import uuid

import httpx

from .media import MediaError, clean_photo, label_map, open_image, overlay_bytes, png_bytes, thumbnail_bytes

FILES = {'photo.jpg': 'image/jpeg', 'pseudo_label.png': 'image/png', 'confidence.png': 'image/png',
         'overlay.jpg': 'image/jpeg', 'thumb.jpg': 'image/jpeg', 'corrected_label.png': 'image/png'}
STATUSES = ('unreviewed', 'accepted', 'rejected')
RATINGS = ('correct', 'partly', 'wrong')
SIGNED_URL_SECONDS = 600


class StoreError(RuntimeError):
    """Upstream storage failure (reported as 502)."""


def check_id(item_id):
    if not isinstance(item_id, str) or len(item_id) != 32 or any(c not in '0123456789abcdef' for c in item_id):
        raise KeyError(item_id)
    return item_id


def now_iso():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


class SupabaseStore:
    def __init__(self, url=None, service_key=None, bucket=None, http=None):
        self.url = (url or os.environ.get('SUPABASE_URL', '')).rstrip('/')
        key = service_key or os.environ.get('SUPABASE_SERVICE_ROLE_KEY', '')
        if not self.url or not key:
            raise RuntimeError('SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set')
        self.bucket = bucket or os.environ.get('SUPABASE_BUCKET', 'contributions')
        self.http = http or httpx.Client(timeout=30)
        self.headers = {'apikey': key, 'Authorization': f'Bearer {key}'}

    # ---- low-level helpers -------------------------------------------------------------------
    def _request(self, method, path, expect=(200, 201, 204), **kwargs):
        headers = {**self.headers, **kwargs.pop('headers', {})}
        response = self.http.request(method, f'{self.url}{path}', headers=headers, **kwargs)
        if response.status_code not in expect:
            raise StoreError(f'Supabase {method} {path.split("?")[0]} failed with {response.status_code}')
        return response

    def _rows(self, query):
        return self._request('GET', f'/rest/v1/contributions?{query}').json()

    def _patch(self, item_id, fields):
        rows = self._request('PATCH', f'/rest/v1/contributions?id=eq.{check_id(item_id)}',
                             headers={'Prefer': 'return=representation'}, json={**fields, 'updated_at': now_iso()}).json()
        if not rows:
            raise KeyError(item_id)
        return self._public(rows[0])

    def _upload(self, item_id, name, data, upsert=False):
        self._request('POST', f'/storage/v1/object/{self.bucket}/{item_id}/{name}', content=data,
                      headers={'Content-Type': FILES[name], 'x-upsert': 'true' if upsert else 'false'})

    def download(self, item_id, name):
        if name not in FILES:
            raise KeyError(name)
        return self._request('GET', f'/storage/v1/object/{self.bucket}/{check_id(item_id)}/{name}').content

    def signed_urls(self, paths):
        if not paths:
            return {}
        signed = self._request('POST', f'/storage/v1/object/sign/{self.bucket}',
                               json={'expiresIn': SIGNED_URL_SECONDS, 'paths': paths}).json()
        return {entry['path']: f'{self.url}/storage/v1{entry["signedURL"]}' for entry in signed if entry.get('signedURL')}

    @staticmethod
    def _public(row):
        item = {k: v for k, v in row.items() if k != 'pixel_sha256'}
        if isinstance(item.get('wrong_category_ids'), str):
            item['wrong_category_ids'] = json.loads(item['wrong_category_ids'])
        return item

    # ---- operations ----------------------------------------------------------------------------
    def today_count(self, user_id):
        return int(self._request('POST', '/rest/v1/rpc/contributions_today', json={'user_id': user_id}).json())

    def add(self, user_id, photo_bytes, labels_bytes, confidence_bytes, summary):
        photo, digest, photo_jpeg = clean_photo(photo_bytes)
        labels = label_map(labels_bytes)
        confidence = open_image(confidence_bytes, 'Confidence map')
        if confidence.size != labels.size:
            raise MediaError('Confidence map must match the label map size')
        existing = self._rows(f'pixel_sha256=eq.{digest}&select=id,times_submitted')
        if existing:
            self._patch(existing[0]['id'], {'times_submitted': existing[0]['times_submitted'] + 1})
            return existing[0]['id'], False
        item_id = uuid.uuid4().hex
        files = {'photo.jpg': photo_jpeg, 'pseudo_label.png': png_bytes(labels),
                 'confidence.png': png_bytes(confidence.convert('L')), 'overlay.jpg': overlay_bytes(photo, labels),
                 'thumb.jpg': thumbnail_bytes(photo)}
        for name, data in files.items():
            self._upload(item_id, name, data)
        model = summary.get('model') or {}
        row = {'id': item_id, 'contributor_id': user_id, 'pixel_sha256': digest, 'width': photo.width, 'height': photo.height,
               'label_width': labels.width, 'label_height': labels.height, 'model_version': model.get('model_version'),
               'model_sha256': model.get('onnx_sha256') or model.get('checkpoint_sha256'), 'runtime': summary.get('runtime'),
               'coral_cover': summary.get('coral_cover_fraction'), 'mean_confidence': summary.get('mean_confidence')}
        response = self._request('POST', '/rest/v1/contributions', expect=(201, 409),
                                 headers={'Prefer': 'return=minimal'}, json=row)
        if response.status_code == 409:   # the same photo was stored concurrently: keep that one
            self._request('DELETE', f'/storage/v1/object/{self.bucket}', json={'prefixes': [f'{item_id}/{n}' for n in files]})
            winner = self._rows(f'pixel_sha256=eq.{digest}&select=id')
            return winner[0]['id'], False
        return item_id, True

    def get(self, item_id):
        rows = self._rows(f'id=eq.{check_id(item_id)}&select=*')
        if not rows:
            raise KeyError(item_id)
        return self._public(rows[0])

    def list(self, limit=50, offset=0, status=None):
        limit, offset = max(1, min(int(limit), 200)), max(0, int(offset))
        if status is not None and status not in STATUSES:
            raise ValueError(f'status must be one of {STATUSES}')
        query = f'select=*&order=created_at.desc,id.asc&limit={limit}&offset={offset}' + (f'&status=eq.{status}' if status else '')
        items = [self._public(row) for row in self._rows(query)]
        urls = self.signed_urls([f'{i["id"]}/{n}' for i in items for n in ('thumb.jpg', 'overlay.jpg')])
        for item in items:
            item['thumb_url'] = urls.get(f'{item["id"]}/thumb.jpg')
            item['overlay_url'] = urls.get(f'{item["id"]}/overlay.jpg')
        return items

    def stats(self):
        return self._request('POST', '/rest/v1/rpc/contribution_stats', json={}).json()

    def feedback(self, item_id, rating=None, wrong_category_ids=None, notes=None, site=None, depth_m=None, captured_on=None):
        if rating is not None and rating not in RATINGS:
            raise ValueError(f'rating must be one of {RATINGS}')
        wrong = sorted({int(i) for i in (wrong_category_ids or [])})
        if any(not 1 <= i <= 39 for i in wrong):
            raise ValueError('wrong_category_ids must be raw IDs 1-39')
        if depth_m is not None and not 0 <= float(depth_m) <= 200:
            raise ValueError('depth_m must be between 0 and 200')
        return self._patch(item_id, {'rating': rating, 'wrong_category_ids': wrong, 'notes': (notes or '')[:2000] or None,
                                     'site': (site or '')[:200] or None, 'depth_m': None if depth_m is None else float(depth_m),
                                     'captured_on': (captured_on or '')[:32] or None})

    def review(self, item_id, status, reviewer_id):
        if status not in STATUSES:
            raise ValueError(f'status must be one of {STATUSES}')
        return self._patch(item_id, {'status': status, 'reviewed_by': reviewer_id, 'reviewed_at': now_iso()})

    def save_correction(self, item_id, png_data):
        item = self.get(item_id)
        labels = label_map(png_data, size=(item['label_width'], item['label_height']), allow_zero=True)
        photo = open_image(self.download(item_id, 'photo.jpg'), 'Photo').convert('RGB')
        self._upload(item_id, 'corrected_label.png', png_bytes(labels), upsert=True)
        self._upload(item_id, 'overlay.jpg', overlay_bytes(photo, labels), upsert=True)
        return self._patch(item_id, {'label_source': 'human_corrected', 'corrected_at': now_iso()})

    def accepted(self):
        """Accepted rows (oldest first) for exporting a training set. Server-side only: unlike API
        responses, rows keep pixel_sha256 so the export can detect exact Coralscapes duplicates."""
        rows = self._rows('select=*&status=eq.accepted&order=created_at.asc,id.asc')
        return [{**self._public(r), 'pixel_sha256': r.get('pixel_sha256')} for r in rows]
