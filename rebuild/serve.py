"""HTTP API for the dashboard: model info, single-image prediction, exported run data.

  python rebuild/serve.py --checkpoint rebuild/artifacts/<run>/best.pt [--port 8000]
  python rebuild/serve.py --onnx rebuild/onnx/<run>          # torch-free, CPU
  python rebuild/serve.py                                     # production bundle + dashboard

Model choice: --onnx, --checkpoint, $CORALSPOTTER_CHECKPOINT, then rebuild/production/model
(written by promote.py), then the candidate run in dashboard-data/runs.json. The dashboard is
served at / and consented analyses are added to rebuild/contributions/ (see contributions.py).
Review endpoints accept loopback clients only; add authentication before exposing the server.
"""
import argparse
import base64
import io
import json
import os
import threading
from pathlib import Path

from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from inference_core import InputError, load_image

ROOT = Path(__file__).resolve().parent

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
DEFAULT_DASHBOARD = ROOT / 'dashboard-data'
DEFAULT_STATIC = ROOT / 'dashboard'
DEFAULT_PRODUCTION = ROOT / 'production'
MAX_LABEL_BYTES = 10 * 1024 * 1024
ITEM_FILES = {'thumb.jpg': 'image/jpeg', 'overlay.jpg': 'image/jpeg', 'photo.png': 'image/png', 'corrected_label.png': 'image/png',
              'pseudo_label.png': 'image/png', 'confidence.png': 'image/png'}


class Feedback(BaseModel):
    rating: Optional[str] = None
    wrong_category_ids: List[int] = Field(default_factory=list)
    notes: Optional[str] = None
    site: Optional[str] = None
    depth_m: Optional[float] = None
    captured_on: Optional[str] = None


class Review(BaseModel):
    status: str


def encode(image, fmt):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **({'quality': 88} if fmt == 'JPEG' else {}))
    mime = 'image/jpeg' if fmt == 'JPEG' else 'image/png'
    return f'data:{mime};base64,{base64.b64encode(buffer.getvalue()).decode()}'


def create_app(predictor, dashboard_dir=None, cors_origins=('http://localhost:3000', 'http://localhost:5173'),
               store=None, static_dir=None, production_dir=None):
    app = FastAPI(title='CoralSpotter API', version='1')
    app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins), allow_methods=['GET', 'POST'], allow_headers=['*'])
    lock = threading.Lock()  # One inference at a time; the model is shared GPU state.

    @app.middleware('http')
    async def revalidate_dashboard(request, call_next):
        response = await call_next(request)
        if request.url.path == '/' or request.url.path.endswith(('.html', '.js', '.css', '.json')):
            response.headers['Cache-Control'] = 'no-cache'   # dashboard updates show up on reload
        return response

    @app.get('/health')
    def health():
        return {'status': 'ok', 'device': predictor.device.type, 'model_version': predictor.metadata.get('model_version')}

    @app.get('/model')
    def model():
        return {**predictor.model_info(), 'labels': predictor.labels}

    @app.post('/predict')
    def predict(file: UploadFile = File(...), images: bool = True, output_max_side: int = 2048, contribute: bool = False):
        if not 64 <= output_max_side <= 4096:
            raise HTTPException(422, 'output_max_side must be between 64 and 4096')
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f'Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB')
        try:
            image = load_image(data)
        except InputError as error:
            raise HTTPException(422, str(error)) from error
        with lock:
            prediction = predictor.predict(image, output_max_side)
        body = {**prediction.summary, 'filename': file.filename, 'contribution': None}
        if contribute and store is not None:
            item_id, created = store.add(image, prediction, predictor.palette)
            body['contribution'] = {'id': item_id, 'created': created}
        if images:
            body['images'] = {'mask': encode(prediction.color_mask(predictor.palette), 'PNG'),
                              'overlay': encode(prediction.overlay(image, predictor.palette), 'JPEG'),
                              'confidence': encode(Image.fromarray((prediction.confidence * 255).astype('uint8')), 'PNG'),
                              # Raw greyscale label IDs (1-39) for client-side annotation and editing.
                              'labels': encode(Image.fromarray(prediction.label_map), 'PNG')}
        return body

    def require_store():
        if store is None:
            raise HTTPException(404, 'Contribution store is disabled')
        return store

    def lookup(call, *args):
        try:
            return call(*args)
        except KeyError as error:
            raise HTTPException(404, 'Unknown contribution') from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get('/contributions/stats')
    def contribution_stats():
        return require_store().stats()

    @app.get('/contributions')
    def contribution_list(limit: int = 50, offset: int = 0, status: Optional[str] = None):
        return {'items': require_store().list(limit, offset, status)}

    @app.get('/contributions/{item_id}')
    def contribution(item_id: str):
        return lookup(require_store().get, item_id)

    @app.get('/contributions/{item_id}/{name}')
    def contribution_file(item_id: str, name: str):
        if name not in ITEM_FILES:
            raise HTTPException(404, 'Unknown file')
        folder = lookup(require_store().folder, item_id)
        if not (folder / name).is_file():
            raise HTTPException(404, 'Unknown contribution')
        return FileResponse(folder / name, media_type=ITEM_FILES[name])

    @app.post('/contributions/{item_id}/feedback')
    def contribution_feedback(item_id: str, feedback: Feedback):
        return lookup(lambda: require_store().feedback(item_id, **feedback.model_dump()))

    @app.post('/contributions/{item_id}/label')
    async def contribution_label(item_id: str, request: Request):
        data = await request.body()
        if len(data) > MAX_LABEL_BYTES:
            raise HTTPException(413, 'Label upload too large')
        return lookup(require_store().save_correction, item_id, data, predictor.palette)

    @app.post('/contributions/{item_id}/review')
    def contribution_review(item_id: str, review: Review, request: Request):
        if request.client is None or request.client.host not in ('127.0.0.1', '::1', 'testclient'):
            raise HTTPException(403, 'Review is limited to the local machine')
        return lookup(require_store().review, item_id, review.status)

    @app.get('/production')
    def production():
        record = Path(production_dir) / 'production.json' if production_dir else None
        if not record or not record.is_file():
            raise HTTPException(404, 'No promoted production model yet; run promote.py')
        return json.loads(record.read_text())

    if dashboard_dir and Path(dashboard_dir).is_dir():
        app.mount('/dashboard-data', StaticFiles(directory=dashboard_dir), name='dashboard-data')
    if static_dir and Path(static_dir).is_dir():
        app.mount('/', StaticFiles(directory=static_dir, html=True), name='dashboard')
    return app


def default_checkpoint(dashboard_dir):
    if os.environ.get('CORALSPOTTER_CHECKPOINT'):
        return Path(os.environ['CORALSPOTTER_CHECKPOINT'])
    runs = Path(dashboard_dir) / 'runs.json'
    if runs.is_file() and (candidate := json.loads(runs.read_text()).get('candidate_run')):
        return ROOT / 'artifacts' / candidate / 'best.pt'
    raise SystemExit('No checkpoint: pass --checkpoint, set CORALSPOTTER_CHECKPOINT, or run export_dashboard_data.py')


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--onnx', type=Path, help='export_onnx.py bundle directory; runs without PyTorch')
    parser.add_argument('--dashboard-data', type=Path, default=DEFAULT_DASHBOARD)
    parser.add_argument('--production', type=Path, default=DEFAULT_PRODUCTION)
    parser.add_argument('--contributions', type=Path, default=None, help='Store directory (default rebuild/contributions)')
    parser.add_argument('--no-contributions', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--cors-origin', action='append', help='Allowed browser origin; repeatable')
    args = parser.parse_args()
    production_bundle = args.production / 'model'
    if args.onnx or (not args.checkpoint and not os.environ.get('CORALSPOTTER_CHECKPOINT')
                     and (production_bundle / 'model.onnx').is_file()):
        from onnx_predict import OnnxPredictor
        source = args.onnx or production_bundle
        predictor = OnnxPredictor(source)
    else:
        from predict import Predictor
        source = args.checkpoint or default_checkpoint(args.dashboard_data)
        predictor = Predictor(source, args.device)
    print(f'Serving {source} on {predictor.device.type}', flush=True)
    store = None
    if not args.no_contributions:
        from contributions import ContributionStore, DEFAULT_STORE
        store = ContributionStore(args.contributions or DEFAULT_STORE)
    origins = args.cors_origin or ('http://localhost:3000', 'http://localhost:5173')
    app = create_app(predictor, args.dashboard_data, origins, store=store, static_dir=DEFAULT_STATIC,
                     production_dir=args.production)
    print(f'Dashboard: http://{args.host}:{args.port}/', flush=True)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
