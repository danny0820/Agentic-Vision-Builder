"""Inspection workstation API; network browsers connect through the frontend."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
import hashlib
import io
import json
import os
import sqlite3
import sys
import threading
import time
import uuid
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field
from .contracts import Project, Workspace, template, validate_flow, LABELS, align_supervised_inference_drafts
from .patchcore import NotReady as PatchCoreNotReady

ROOT = Path(os.getenv('INSPECTFLOW_DATA', Path(__file__).resolve().parents[1]/'data')).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
Image.MAX_IMAGE_PIXELS = 16_000_000
lock = threading.RLock()
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='inspection')
app = FastAPI(title='Agentic Vision Builder', version='0.4.0')
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1','localhost','testserver'])


@contextmanager
def db():
    with lock:
        con = sqlite3.connect(ROOT/'inspectflow.sqlite')
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()


with db() as c:
    c.executescript('''
        CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS images(id TEXT PRIMARY KEY, project_id TEXT NOT NULL,
          name TEXT NOT NULL, sha TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
          annotation TEXT NOT NULL, removed INTEGER NOT NULL DEFAULT 0);
        CREATE INDEX IF NOT EXISTS idx_images_project ON images(project_id,removed);
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, project_id TEXT NOT NULL, body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS artifacts(id TEXT PRIMARY KEY, project_id TEXT NOT NULL, body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY, project_id TEXT NOT NULL, body TEXT NOT NULL);
    ''')
    for row in c.execute('SELECT id,body FROM jobs').fetchall():
        job = json.loads(row['body'])
        if job['status'] in ('queued','running'):
            from .processes import recover_worker
            # Do not reopen the heavy-work slot until verified orphan children
            # have stopped. A cleanup failure aborts startup with an explanation.
            recover_worker(ROOT/job['project_id']/job['id'], job)
            job.update(status='failed', interrupted=True, error='服務已重新啟動，請重新執行；未完成的產物不會啟用')
            c.execute('UPDATE jobs SET body=? WHERE id=?', (json.dumps(job),row['id']))


@app.middleware('http')
async def allowed_browser_origin(request: Request, call_next):
    origin = request.headers.get('origin')
    allowed_origins = {'http://127.0.0.1:5173', 'http://localhost:5173'}
    allowed_origins.update(value.strip() for value in
                           os.getenv('INSPECTFLOW_ALLOWED_ORIGINS', '').split(',') if value.strip())
    if request.method not in ('GET','HEAD','OPTIONS') and origin and origin not in allowed_origins:
        return JSONResponse({'detail':'此瀏覽器來源未獲允許，請使用已設定的工作站網址'}, status_code=403)
    return await call_next(request)


@app.exception_handler(ValueError)
@app.exception_handler(PatchCoreNotReady)
async def value_error(request, exc):
    return JSONResponse({'detail':str(exc)}, status_code=422)


def uid():
    return uuid.uuid4().hex


def load_project(pid):
    with db() as c:
        row = c.execute('SELECT body FROM projects WHERE id=?',(pid,)).fetchone()
    if row is None:
        raise HTTPException(404,'找不到專案')
    raw = json.loads(row['body'])
    if raw.get('deleted_at'):
        raise HTTPException(404,'此專案已刪除')
    kinds = [n['data']['kind'] for n in raw.get('workflow',{}).get('nodes',[])]
    if 'dinov3' in kinds:
        raw.update(method='patchcore', mode='train', migration_required=True, calibration=None,
                   workflow=template('patchcore','align' in kinds,'train').model_dump(),threshold=1.,pixel_threshold=1.)
        old_align = next((n['data'] for n in json.loads(row['body']).get('workflow',{}).get('nodes',[]) if n['data']['kind']=='align'),None)
        if old_align:
            next(n for n in raw['workflow']['nodes'] if n['data']['kind']=='align')['data']['match_threshold'] = old_align.get('match_threshold',.7)
        raw['workspaces'] = {}
    elif 'method' not in raw:
        method = next((k for k in kinds if k in ('classifier','detector','pixel_compare')), 'patchcore')
        raw.update(method=method,mode='inference')
        if method == 'pixel_compare' and 'threshold' in kinds or method in ('classifier','detector') and 'preprocess' not in kinds:
            raw['workflow'] = template(method,'align' in kinds).model_dump()
            raw['calibration'] = None
    project = Project.model_validate(raw)
    if project.calibration and project.calibration.get('artifact_id'):
        calibration_method = project.calibration.get('method',project.method)
        project.calibrations.setdefault(calibration_method,project.calibration)
    project.calibration = project.calibrations.get(project.method)
    for method in ('patchcore','classifier','detector'):
        for mode in ('train','inference'):
            key = f'{method}:{mode}'
            if key not in project.workspaces:
                workspace = Workspace(workflow=template(method,False,mode))
                workspace.training.size = 224 if method == 'classifier' else 640 if method == 'detector' else 256
                project.workspaces[key] = workspace
    project.workspaces[f'{project.method}:{project.mode}'] = Workspace.model_validate(project.model_dump())
    align_supervised_inference_drafts(project)
    return project


def store_project(pid, project):
    with db() as c:
        c.execute('UPDATE projects SET body=? WHERE id=?',(project.model_dump_json(),pid))


def project_dir(pid):
    load_project(pid)
    directory = ROOT/pid
    directory.mkdir(exist_ok=True)
    return directory


def image_row(pid,iid,include_removed=False):
    with db() as c:
        row = c.execute('SELECT * FROM images WHERE project_id=? AND id=?',(pid,iid)).fetchone()
    if row is None or (row['removed'] and not include_removed):
        raise HTTPException(404,'找不到圖片')
    return dict(row)


def list_images(pid):
    with db() as c:
        rows = c.execute('SELECT * FROM images WHERE project_id=? AND removed=0 ORDER BY rowid',(pid,)).fetchall()
    return [{**{key:r[key] for key in r.keys() if key!='annotation'},
             'url':f'/api/projects/{pid}/images/{r["id"]}/file'} for r in rows]


def put_job(job):
    job['updated_at'] = time.time()
    with db() as c:
        old = c.execute('SELECT body FROM jobs WHERE id=?',(job['id'],)).fetchone()
        if old and json.loads(old['body']).get('cancel_requested'):
            job['cancel_requested'] = True
        c.execute('INSERT OR REPLACE INTO jobs VALUES(?,?,?)',(job['id'],job['project_id'],json.dumps(job,ensure_ascii=False,allow_nan=False)))


def get_job(jid):
    with db() as c:
        row = c.execute('SELECT body FROM jobs WHERE id=?',(jid,)).fetchone()
    if row is None:
        raise HTTPException(404,'找不到工作')
    job = json.loads(row['body'])
    # Internal recovery can inspect orphan jobs; only explicitly deleted
    # projects must lose access to their existing job records.
    with db() as c:
        owner = c.execute('SELECT body FROM projects WHERE id=?',(job['project_id'],)).fetchone()
    if owner and json.loads(owner['body']).get('deleted_at'):
        raise HTTPException(404,'此專案已刪除')
    return job


@app.get('/api/projects')
def projects():
    with db() as c:
        ids = [r['id'] for r in c.execute("SELECT id FROM projects WHERE json_extract(body,'$.deleted_at') IS NULL ORDER BY rowid DESC")]
    return [{'id':pid,**load_project(pid).model_dump()} for pid in ids]


class Name(BaseModel):
    name: str = Field(min_length=1,max_length=100)


@app.post('/api/projects')
def create_project(body: Name):
    pid = uid()
    project = Project(name=body.name,workflow=template('patchcore',False,'train'))
    with db() as c:
        c.execute('INSERT INTO projects VALUES(?,?)',(pid,project.model_dump_json()))
    return detail(pid)


@app.delete('/api/projects/{pid}')
def delete_project(pid):
    with lock:
        load_project(pid)
        from .realtime import require_idle as require_realtime_idle
        require_realtime_idle()
        with db() as c:
            jobs = [json.loads(row['body']) for row in c.execute(
                'SELECT body FROM jobs WHERE project_id=?',(pid,))]
            if any(job['status'] in ('queued','running') for job in jobs):
                raise HTTPException(409,'此專案仍有工作執行中，請等待完成或取消工作後再刪除')
            # Preserve local data while removing access through the workstation.
            raw = json.loads(c.execute('SELECT body FROM projects WHERE id=?',(pid,)).fetchone()['body'])
            raw['deleted_at'] = time.time()
            c.execute('UPDATE projects SET body=? WHERE id=?',(json.dumps(raw,ensure_ascii=False),pid))
        return {'id':pid,'deleted':True}


@app.get('/api/projects/{pid}')
def detail(pid):
    project = load_project(pid)
    with db() as c:
        # Previews must not evict the jobs needed to resume a trained artifact.
        saved_jobs = [value['job_id'] for value in project.calibrations.values() if value.get('job_id')]
        jobs = [json.loads(r['body']) for r in c.execute('''
            SELECT body FROM jobs WHERE project_id=? AND (
                rowid IN (SELECT rowid FROM jobs WHERE project_id=? ORDER BY rowid DESC LIMIT 20)
                OR rowid IN (
                    SELECT MAX(rowid) FROM jobs WHERE project_id=?
                    AND json_extract(body,'$.kind') IN ('training','calibration')
                    AND json_extract(body,'$.artifact_id') IS NOT NULL
                    GROUP BY json_extract(body,'$.kind'),json_extract(body,'$.artifact_id')
                )
                OR id IN (SELECT value FROM json_each(?))
            ) ORDER BY rowid DESC
        ''',(pid,pid,pid,json.dumps(saved_jobs)))]
    return {'id':pid,**project.model_dump(),'images':list_images(pid),'jobs':jobs}


@app.put('/api/projects/{pid}')
def save_project(pid, body: Project):
    with lock:
        old = load_project(pid)
        if body.revision != old.revision:
            raise HTTPException(409,'專案已變更，請重新載入再儲存')
        if body.golden_id:
            image_row(pid,body.golden_id)
        for selection in body.image_sets.model_dump().values():
            for iid in selection:
                image_row(pid,iid)
        if body.image_collections is not None:
            for collection in body.image_collections.model_dump().values():
                for iid in collection:
                    image_row(pid,iid)
        body.active_versions = old.active_versions
        body.calibrations = old.calibrations
        body.calibration = old.calibrations.get(body.method)
        body.workspaces = {**old.workspaces,**body.workspaces}
        body.workspaces[f'{body.method}:{body.mode}'] = Workspace.model_validate(body.model_dump())
        body.migration_required = False
        body.revision += 1
        store_project(pid,body)
    return detail(pid)


def prune_calibrations(pid,project,iid):
    for method,calibration in list(project.calibrations.items()):
        sources = list(calibration.get('sources',[]))
        with db() as c:
            row = c.execute('SELECT body FROM artifacts WHERE project_id=? AND id=?',(pid,calibration.get('artifact_id'))).fetchone()
        if row:
            sources += json.loads(row['body']).get('sources',[])
        if not row or any(source['id']==iid for source in sources):
            del project.calibrations[method]
    project.calibration = project.calibrations.get(project.method)


def invalidate_calibration(pid,iid=None):
    with lock:
        project = load_project(pid)
        if iid is None:
            project.calibrations = {}
            project.calibration = None
        else:
            prune_calibrations(pid,project,iid)
        project.revision += 1
        store_project(pid,project)


def add_image(pid,name,image,legacy_metadata=None,preserve_calibration=False):
    ok,encoded = cv2.imencode('.png',image)
    if not ok:
        raise ValueError('無法轉換圖片')
    content = encoded.tobytes()
    sha = hashlib.sha256(content).hexdigest()
    with lock:
        with db() as c:
            if c.execute('SELECT id FROM images WHERE project_id=? AND sha=? AND removed=0',(pid,sha)).fetchone():
                raise ValueError('同一張圖片已存在；避免重複資料混入不同切分')
        iid = uid()
        from .storage import ContentStore
        directory = project_dir(pid)
        store = ContentStore(directory)
        store.materialize(store.put_bytes(content),directory/f'{iid}.png')
        with db() as c:
            # Retain the legacy column for existing databases; workflows never read it.
            c.execute('INSERT INTO images VALUES(?,?,?,?,?,?,?,0)',(iid,pid,name,sha,image.shape[1],image.shape[0],'{}'))
        project = load_project(pid)
        project.revision += 1
        store_project(pid,project)
    return iid


@app.post('/api/projects/{pid}/images')
async def upload(pid,file:UploadFile=File(...)):
    load_project(pid)
    image = await decode_upload(file)
    return {'id':add_image(pid,Path(file.filename or 'image').name[:150],image)}


async def decode_upload(file):
    return decode_image(await file.read(12*1024*1024+1))


def decode_image(content):
    if len(content)>12*1024*1024:
        raise HTTPException(413,'圖片上限 12 MB')
    try:
        source = Image.open(io.BytesIO(content))
        if source.width*source.height > 16_000_000:
            raise ValueError('影像上限 1600 萬像素')
        image = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(source).convert('RGB')),cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError) as exc:
        raise ValueError('請上傳有效的 PNG、JPEG 或 WebP 圖片') from exc
    return image


@app.get('/api/projects/{pid}/images/{iid}/file')
def image_file(pid,iid):
    image_row(pid,iid)
    return FileResponse(project_dir(pid)/f'{iid}.png',media_type='image/png')


@app.delete('/api/projects/{pid}/images/{iid}')
def remove_image(pid,iid):
    remove_images(pid,[iid])
    return {'removed':True,'recoverable':True}


class RemoveImagesRequest(BaseModel):
    image_ids: list[str] = Field(min_length=1,max_length=10000)


@app.post('/api/projects/{pid}/images/remove-batch')
def remove_images_batch(pid,body:RemoveImagesRequest):
    return remove_images(pid,body.image_ids)


def remove_images(pid,image_ids):
    with lock:
        ids = set(image_ids)
        for iid in ids:
            image_row(pid,iid)
        project = load_project(pid)
        for workspace in [project,*project.workspaces.values()]:
            if workspace.golden_id in ids:
                workspace.golden_id = None
            for split,values in workspace.image_sets.model_dump().items():
                setattr(workspace.image_sets,split,[value for value in values if value not in ids])
            if workspace.image_collections is not None:
                for split,values in workspace.image_collections.model_dump().items():
                    setattr(workspace.image_collections,split,[value for value in values if value not in ids])
        for iid in ids:
            prune_calibrations(pid,project,iid)
        project.revision += 1
        with db() as c:
            c.executemany('UPDATE images SET removed=1 WHERE project_id=? AND id=?',[(pid,iid) for iid in ids])
            c.execute('UPDATE projects SET body=? WHERE id=?',(project.model_dump_json(),pid))
    return {'removed':len(ids),'recoverable':True}


@app.get('/api/templates/{method}')
def workflow_template(method:Literal['patchcore','classifier','detector'],mode:Literal['train','inference']='inference',align:bool=False):
    return template(method,align,mode).model_dump()


@app.get('/api/nodes')
def nodes():
    return [{'kind':k,'label':v,'implemented':True,'requires_model':k in ('patchcore','detector','classifier','train_patchcore','train_classifier','train_detector')} for k,v in LABELS.items() if k not in ('feature_extract','coreset','reference','pixel_compare')]


class ValidateRequest(BaseModel):
    workflow: dict


@app.post('/api/validate')
def validate(body:ValidateRequest):
    from .contracts import Workflow
    workflow = Workflow.model_validate(body.workflow)
    order = validate_flow(workflow)
    return {'valid':True,'order':[n.id for n in order],'workflow':workflow.model_dump()}


@app.post('/api/projects/{pid}/demo')
def demo(pid):
    if list_images(pid):
        raise ValueError('請在空白專案載入練習資料，避免混入真實資料')
    rng = np.random.default_rng(17)
    base = np.full((320,480,3),45,np.uint8)
    cv2.rectangle(base,(60,40),(420,280),(150,155,160),-1)
    for pt in [(90,70),(390,70),(90,250),(390,250)]:
        cv2.circle(base,pt,12,(35,35,35),-1)
    ids = []
    for i in range(7):
        image = np.clip(base.astype(np.int16)+rng.integers(-2,3,base.shape),0,255).astype(np.uint8)
        defect = i in (2,4,6)
        if defect:
            cv2.line(image,(180,140+i*2),(300,180+i*2),(30,30,30),4+i)
        label = 'NG' if defect else 'OK'
        ids.append(add_image(pid,f'合成練習_{i}_{label}.png',image))
    project = load_project(pid)
    project.golden_id,project.method,project.mode = ids[0],'pixel_compare','inference'
    project.image_sets.calibration = ids[1:5]
    project.image_sets.test = ids[5:]
    project.workflow = template('pixel_compare')
    project.revision += 1
    store_project(pid,project)
    return detail(pid)


@app.get('/api/projects/{pid}/export')
def export(pid):
    project = load_project(pid)
    images = list_images(pid)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('project.json',project.model_dump_json())
        archive.writestr('images.json',json.dumps(images,ensure_ascii=False))
        for image in images:
            archive.write(project_dir(pid)/f'{image["id"]}.png',f'images/{image["id"]}.png')
    return Response(buffer.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="agentic-vision-builder-images.zip"'})


from .lifecycle import register
register(app, sys.modules[__name__])

from .labeling import register as register_labeling
register_labeling(app, sys.modules[__name__])

from .agent_provider import register as register_agent_provider
from .workflow_agent import register as register_workflow_agent
register_agent_provider(app, sys.modules[__name__])
register_workflow_agent(app, sys.modules[__name__])

from .classification_datasets import register as register_classification_datasets
register_classification_datasets(app, sys.modules[__name__])

from .training_datasets import register as register_training_datasets
register_training_datasets(app, sys.modules[__name__])

from .custom_nodes import register as register_custom_nodes
from .custom_node_agent import register as register_custom_node_agent
from .pipelines import register as register_pipelines
from .realtime import register as register_realtime
register_custom_nodes(app, sys.modules[__name__])
register_custom_node_agent(app, sys.modules[__name__])
register_pipelines(app, sys.modules[__name__])
register_realtime(app, sys.modules[__name__])

from .agent_tasks import register as register_agent_tasks
register_agent_tasks(app, sys.modules[__name__])

from .agent_context import register as register_agent_context
from .agent_results import register as register_agent_results
from .agent_capabilities import register as register_agent_capabilities
register_agent_context(app, sys.modules[__name__])
register_agent_results(app, sys.modules[__name__])
register_agent_capabilities(app, sys.modules[__name__])

from .agent_runs import register as register_agent_runs
register_agent_runs(app, sys.modules[__name__])
