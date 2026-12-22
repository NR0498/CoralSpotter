"""CoralSpotter cloud API (FastAPI on a Vercel Python function), mounted at /api.

Inference runs in the visitor's browser. Signed-in users (Clerk) may contribute an analysed photo,
rate it and correct its mask; users with the Clerk role "reviewer" may accept or reject any item.
Files live in a private Supabase bucket and reach the browser only through short-lived signed URLs.

Environment: see clerk_auth.py and supabase_store.py, plus
  MAX_CONTRIBUTIONS_PER_DAY   per user, default 30
"""
import json
import os
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from .media import MediaError
from .supabase_store import StoreError

MAX_UPLOAD_BYTES = 4 * 1024 * 1024      # Vercel Functions reject request bodies above ~4.5 MB
MAX_LABEL_BYTES = 2 * 1024 * 1024


class Feedback(BaseModel):
    rating: Optional[str] = None
    wrong_category_ids: List[int] = Field(default_factory=list)
    notes: Optional[str] = None
    site: Optional[str] = None
    depth_m: Optional[float] = None
    captured_on: Optional[str] = None


class Review(BaseModel):
    status: str


def create_cloud_app(store, auth, max_per_day=None):
    max_per_day = int(max_per_day or os.environ.get('MAX_CONTRIBUTIONS_PER_DAY', 30))
    app = FastAPI(title='CoralSpotter cloud API', version='1', docs_url=None, redoc_url=None, openapi_url=None)
    signed_in = Depends(auth.current_user)
    reviewer = Depends(auth.reviewer)

    def call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except KeyError as error:
            raise HTTPException(404, 'Unknown contribution') from error
        except (ValueError, MediaError) as error:
            raise HTTPException(422, str(error)) from error
        except StoreError as error:
            raise HTTPException(502, 'Storage is temporarily unavailable') from error

    def editable(item_id, user):
        item = call(store.get, item_id)
        if item['contributor_id'] != user.id and not user.is_reviewer:
            raise HTTPException(403, 'Only the contributor or a reviewer can change this item')
        return item

    @app.get('/api/health')
    def health():
        return {'status': 'ok'}

    @app.get('/api/me')
    def me(user=signed_in):
        return {'id': user.id, 'role': user.role, 'can_review': user.is_reviewer,
                'contributions_today': call(store.today_count, user.id), 'daily_limit': max_per_day}

    @app.post('/api/contributions')
    async def contribute(request: Request, photo: UploadFile = File(...), labels: UploadFile = File(...),
                         confidence: UploadFile = File(...), summary: str = Form(...), user=signed_in):
        if int(request.headers.get('content-length') or 0) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, 'Upload exceeds 4 MB; the photo should be sent downscaled')
        if call(store.today_count, user.id) >= max_per_day:
            raise HTTPException(429, f'Daily limit of {max_per_day} contributions reached')
        try:
            meta = json.loads(summary)
        except json.JSONDecodeError as error:
            raise HTTPException(422, 'summary must be JSON') from error
        if not isinstance(meta, dict):
            raise HTTPException(422, 'summary must be a JSON object')
        data = [await f.read(MAX_UPLOAD_BYTES + 1) for f in (photo, labels, confidence)]
        if sum(len(d) for d in data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, 'Upload exceeds 4 MB')
        item_id, created = call(store.add, user.id, *data, meta)
        return {'id': item_id, 'created': created}

    @app.get('/api/contributions/stats')
    def stats(user=signed_in):
        return call(store.stats)

    @app.get('/api/contributions')
    def listing(limit: int = 24, offset: int = 0, status: Optional[str] = None, user=signed_in):
        return {'items': call(store.list, limit, offset, status)}

    @app.get('/api/contributions/{item_id}')
    def item(item_id: str, user=signed_in):
        return call(store.get, item_id)

    @app.post('/api/contributions/{item_id}/feedback')
    def feedback(item_id: str, body: Feedback, user=signed_in):
        editable(item_id, user)
        return call(store.feedback, item_id, **body.model_dump())

    @app.post('/api/contributions/{item_id}/label')
    async def label(item_id: str, request: Request, user=signed_in):
        editable(item_id, user)
        data = await request.body()
        if len(data) > MAX_LABEL_BYTES:
            raise HTTPException(413, 'Label upload too large')
        return call(store.save_correction, item_id, data)

    @app.post('/api/contributions/{item_id}/review')
    def review(item_id: str, body: Review, user=reviewer):
        return call(store.review, item_id, body.status, user.id)

    return app
