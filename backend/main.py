"""Single-user localhost inspection workstation and persistent datasets."""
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
from .contracts import Annotation, Project, Workspace, template, validate_flow, LABELS
from .patchcore import NotReady as PatchCoreNotReady

ROOT = Path(os.getenv('INSPECTFLOW_DATA', Path(__file__).resolve().parents[1]/'data')).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
Image.MAX_IMAGE_PIXELS = 16_000_000
lock = threading.RLock()
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='inspection')
app = FastAPI(title='InspectFlow AI', version='0.4.0')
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
            job.update(status='failed', error='服務已重新啟動，請重新執行；未完成的產物不會啟用')
            c.execute('UPDATE jobs SET body=? WHERE id=?', (json.dumps(job),row['id']))


@app.middleware('http')
async def local_only(request: Request, call_next):
    origin = request.headers.get('origin')
    if request.method not in ('GET','HEAD','OPTIONS') and origin and origin not in ('http://127.0.0.1:5173','http://localhost:5173'):
        return JSONResponse({'detail':'僅接受本機工作站操作'}, status_code=403)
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
    return [{**dict(r),'annotation':Annotation.model_validate_json(r['annotation']).model_dump(),
             'url':f'/api/projects/{pid}/images/{r["id"]}/file'} for r in rows]


def put_job(job):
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
    return json.loads(row['body'])


@app.get('/api/projects')
def projects():
    with db() as c:
        ids = [r['id'] for r in c.execute('SELECT id FROM projects ORDER BY rowid DESC')]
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


@app.get('/api/projects/{pid}')
def detail(pid):
    project = load_project(pid)
    with db() as c:
        jobs = [json.loads(r['body']) for r in c.execute('SELECT body FROM jobs WHERE project_id=? ORDER BY rowid DESC LIMIT 20',(pid,))]
    return {'id':pid,**project.model_dump(),'images':list_images(pid),'jobs':jobs}


@app.put('/api/projects/{pid}')
def save_project(pid, body: Project):
    with lock:
        old = load_project(pid)
        if body.revision != old.revision:
            raise HTTPException(409,'專案已變更，請重新載入再儲存')
        if body.golden_id:
            ann = json.loads(image_row(pid,body.golden_id)['annotation'])
            if ann['split'] != 'reference' or ann['label'] != 'OK':
                raise ValueError('定位基準必須是 reference 分組的正常圖片')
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


def add_image(pid,name,image,annotation=None,preserve_calibration=False):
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
        (project_dir(pid)/f'{iid}.png').write_bytes(content)
        ann = annotation or Annotation()
        with db() as c:
            c.execute('INSERT INTO images VALUES(?,?,?,?,?,?,?,0)',(iid,pid,name,sha,image.shape[1],image.shape[0],ann.model_dump_json()))
        project = load_project(pid)
        project.revision += 1
        store_project(pid,project)
    return iid


@app.post('/api/projects/{pid}/images')
async def upload(pid,file:UploadFile=File(...),split:Literal['reference','train','validation','calibration','test']='calibration'):
    load_project(pid)
    content = await file.read(12*1024*1024+1)
    if len(content)>12*1024*1024:
        raise HTTPException(413,'圖片上限 12 MB')
    try:
        source = Image.open(io.BytesIO(content))
        if source.width*source.height > 16_000_000:
            raise ValueError('影像上限 1600 萬像素')
        image = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(source).convert('RGB')),cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError) as exc:
        raise ValueError('請上傳有效的 PNG、JPEG 或 WebP 圖片') from exc
    return {'id':add_image(pid,Path(file.filename or 'image').name[:150],image,Annotation(split=split))}


@app.get('/api/projects/{pid}/images/{iid}/file')
def image_file(pid,iid):
    image_row(pid,iid)
    return FileResponse(project_dir(pid)/f'{iid}.png',media_type='image/png')


@app.put('/api/projects/{pid}/images/{iid}')
def annotate(pid,iid,body:Annotation):
    with lock:
        previous = Annotation.model_validate_json(image_row(pid,iid)['annotation'])
        project = load_project(pid)
        if iid == project.golden_id and (body.split != 'reference' or body.label != 'OK'):
            raise ValueError('目前定位基準必須保留為正常參考圖；請先更換基準')
        if body.group:
            for img in list_images(pid):
                if img['id'] != iid and img['annotation']['group'] == body.group and img['annotation']['split'] != body.split:
                    raise ValueError('同一零件／批次群組不可跨資料切分')
        with db() as c:
            c.execute('UPDATE images SET annotation=? WHERE project_id=? AND id=?',(body.model_dump_json(),pid,iid))
        if previous.model_dump()!=body.model_dump():
            invalidate_calibration(pid,iid)
    return {'saved':True}


@app.delete('/api/projects/{pid}/images/{iid}')
def remove_image(pid,iid):
    with lock:
        image_row(pid,iid)
        project = load_project(pid)
        if project.golden_id == iid:
            project.golden_id = None
        for workspace in project.workspaces.values():
            if workspace.golden_id == iid:
                workspace.golden_id = None
        prune_calibrations(pid,project,iid)
        project.revision += 1
        with db() as c:
            c.execute('UPDATE images SET removed=1 WHERE project_id=? AND id=?',(pid,iid))
        store_project(pid,project)
    return {'removed':True,'recoverable':True}


@app.get('/api/templates/{method}')
def workflow_template(method:Literal['patchcore','classifier','detector'],mode:Literal['train','inference']='inference',align:bool=False):
    return template(method,align,mode).model_dump()


@app.get('/api/nodes')
def nodes():
    return [{'kind':k,'label':v,'implemented':True,'requires_model':k in ('patchcore','detector','classifier','feature_extract','train_classifier','train_detector')} for k,v in LABELS.items()]


class ValidateRequest(BaseModel):
    workflow: dict


@app.post('/api/validate')
def validate(body:ValidateRequest):
    from .contracts import Workflow
    order = validate_flow(Workflow.model_validate(body.workflow))
    return {'valid':True,'order':[n.id for n in order]}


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
        ann = Annotation(label='NG' if defect else 'OK',split='reference' if i==0 else 'calibration' if i<5 else 'test',group=f'fixture-{i}')
        ids.append(add_image(pid,f'合成練習_{i}_{ann.label}.png',image,ann))
    project = load_project(pid)
    project.golden_id,project.method,project.mode = ids[0],'pixel_compare','inference'
    project.workflow = template('pixel_compare')
    project.revision += 1
    store_project(pid,project)
    return detail(pid)


@app.get('/api/projects/{pid}/export')
def export(pid):
    project = load_project(pid)
    images = list_images(pid)
    labels = sorted({b['label'] for i in images for b in i['annotation']['boxes']})
    coco = {'images':[],'annotations':[],'categories':[{'id':i+1,'name':name} for i,name in enumerate(labels)]}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('project.json',project.model_dump_json())
        archive.writestr('dataset.json',json.dumps(images,ensure_ascii=False))
        for index,img in enumerate(images,1):
            source = project_dir(pid)/f'{img["id"]}.png'
            filename = f'images/{img["id"]}.png'
            archive.write(source,filename)
            coco['images'].append({'id':index,'file_name':filename,'width':img['width'],'height':img['height'],'split':img['annotation']['split']})
            ann = img['annotation']
            for box in ann['boxes']:
                x,y,w,h = box['x']*img['width'],box['y']*img['height'],box['w']*img['width'],box['h']*img['height']
                coco['annotations'].append({'id':len(coco['annotations'])+1,'image_id':index,'category_id':labels.index(box['label'])+1,'bbox':[x,y,w,h],'area':w*h,'iscrowd':0})
            split = {'train':'train','validation':'val','test':'test','calibration':'calibration'}.get(ann['split'])
            if split and ann['detection_reviewed']:
                archive.write(source,f'yolo/images/{split}/{img["id"]}.png')
                lines = [f'{labels.index(b["label"])} {b["x"]+b["w"]/2:.8f} {b["y"]+b["h"]/2:.8f} {b["w"]:.8f} {b["h"]:.8f}' for b in ann['boxes']]
                archive.writestr(f'yolo/labels/{split}/{img["id"]}.txt','\n'.join(lines))
        archive.writestr('coco.json',json.dumps(coco,ensure_ascii=False))
        archive.writestr('yolo/data.yaml','train: images/train\nval: images/val\ntest: images/test\nnames: '+json.dumps(labels,ensure_ascii=False)+'\n')
        archive.writestr('yolo/README.txt','Only reviewed detection labels exported. validation maps to val. calibration is never used as training validation.\n')
    return Response(buffer.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="inspectflow-dataset.zip"'})


@app.get('/api/projects/{pid}/review-export')
def export_review(pid):
    images = list_images(pid)
    if not images or any(i['annotation']['label']=='unknown' for i in images):
        raise HTTPException(409,'請先完成所有圖片的正常／異常審核')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('正常/',b'')
        archive.writestr('異常/',b'')
        for img in images:
            folder = '正常' if img['annotation']['label']=='OK' else '異常'
            stem = Path(img['name'].replace('\\','/')).stem
            stem = ''.join(c if c.isalnum() or c in '-_ ' else '_' for c in stem).strip()[:80] or 'image'
            archive.write(project_dir(pid)/f'{img["id"]}.png',f'{folder}/{stem}_{img["id"]}.png')
    return Response(buffer.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="inspectflow-reviewed.zip"','Cache-Control':'no-store'})


from .lifecycle import register
register(app, sys.modules[__name__])
