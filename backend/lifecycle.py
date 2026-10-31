"""Training, immutable artifacts, calibration and version-pinned inference."""
from pathlib import Path
from typing import Literal
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from .contracts import (AUGMENTATION_KINDS, IMAGE_PROCESSING_KINDS, Project, TrainingConfig, Workspace, Node, NodeData, Edge,
                        template, validate_flow, digest, fingerprint)
from .vision import NotReady, prepare_image, run_image, render, apply_quality
from .flow_data import selected_images, external_training_samples
from .storage import ContentStore, link_immutable
from .runtime_io import read_json

router = APIRouter()
api = None


def register(app, module):
    global api
    api = module
    app.include_router(router)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def sha(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def record(table,pid,rid):
    if table not in ('artifacts','versions'):
        raise ValueError('未知資料類型')
    api.load_project(pid)
    with api.db() as c:
        row = c.execute(f'SELECT body FROM {table} WHERE project_id=? AND id=?',(pid,rid)).fetchone()
    if row is None:
        raise HTTPException(404,'找不到此專案的模型產物／版本')
    return json.loads(row['body'])


def save_record(table,pid,value):
    if table not in ('artifacts','versions'):
        raise ValueError('未知資料類型')
    with api.db() as c:
        c.execute(f'INSERT OR REPLACE INTO {table} VALUES(?,?,?)',(value['id'],pid,json.dumps(value,ensure_ascii=False,allow_nan=False)))


def records(table,pid):
    api.load_project(pid)
    with api.db() as c:
        return [json.loads(r['body']) for r in c.execute(f'SELECT body FROM {table} WHERE project_id=? ORDER BY rowid DESC',(pid,))]


def source_snapshot(img):
    return {k:copy.deepcopy(img[k]) for k in ('id','sha','width','height','name','external_path','split','target','group_id') if k in img}


def check_sources(pid,sources):
    current = {i['id']:i for i in api.list_images(pid)}
    for src in sources:
        item = current.get(src['id'])
        if not src.get('external_path') and (item is None or item['sha'] != src['sha']):
            raise ValueError('模型或校準來源圖片已移除／變更，請重新訓練或校準')
        file = Path(src['external_path']) if src.get('external_path') else api.project_dir(pid)/f'{src["id"]}.png'
        if not file.is_file() or sha(file) != src['sha']:
            raise ValueError('來源影像內容已變更，請重新加入資料並建立版本')


def no_leakage(sources,targets):
    hashes = {i['sha'] for i in sources}
    groups = {i['group_id'] for i in sources if i.get('group_id')}
    if any(i['sha'] in hashes or i.get('group_id') and i['group_id'] in groups for i in targets):
        raise ValueError('建庫／訓練／驗證／校準／測試資料重複或群組重疊')


def artifact_resource(pid,artifact,check=True):
    directory = api.project_dir(pid)/artifact['job_id']/'artifact'
    if check:
        check_sources(pid,artifact['sources'])
        if artifact['method'] == 'patchcore':
            from .patchcore import validate_bank
            validate_bank(directory,artifact['config'])
        else:
            weight = directory/'model.pt'
            if not weight.is_file() or sha(weight) != artifact['metadata']['checkpoint_sha256']:
                raise ValueError('模型權重遺失或內容變更，版本不可使用')
    return {**artifact,'directory':directory,'model_path':str(directory/'model.pt'),
            'config':{**artifact['config'],**({'model_signature':artifact['metadata']['model_signature']} if artifact['method']=='patchcore' else {})}}


def version_valid(pid,version,allow_deleted=False):
    if version.get('deleted_at') and not allow_deleted:
        return False,'此檢測版本已刪除，請選擇其他版本'
    try:
        artifact = record('artifacts',pid,version['artifact_id'])
        artifact_resource(pid,artifact)
        check_sources(pid,version.get('calibration_sources',[]))
        return True,None
    except (ValueError,RuntimeError,HTTPException,OSError) as exc:
        return False,str(getattr(exc,'detail',exc))


def require_idle():
    from .realtime import require_idle as require_realtime_idle
    require_realtime_idle()
    with api.db() as c:
        rows = c.execute('SELECT body FROM jobs').fetchall()
    if any(json.loads(r['body'])['status'] in ('queued','running') for r in rows):
        raise HTTPException(409,'已有訓練或檢測工作執行中，請等待完成或取消')


def workspace_project(project,method,mode):
    if project.method == method and project.mode == mode:
        return project.model_copy(deep=True)
    workspace = project.workspaces.get(f'{method}:{mode}')
    if workspace is None:
        workspace = Workspace(workflow=template(method,False,mode))
    return Project.model_validate({**project.model_dump(),**workspace.model_dump(),'method':method,'mode':mode})


def inference_recipe(project,method,config):
    processing = [n for n in validate_flow(project.workflow) if n.data.kind in IMAGE_PROCESSING_KINDS]
    flow = template(method,any(n.data.kind=='align' for n in project.workflow.nodes),'inference',
                    crop=any(n.data.kind=='crop' for n in project.workflow.nodes))
    by_kind = {n.data.kind:n.data for n in project.workflow.nodes}
    inference_draft = project.workspaces.get(f'{method}:inference')
    draft_rules = {n.data.kind:n.data for n in inference_draft.workflow.nodes} if inference_draft else {}
    rule_fields = {'classification_decision': ('normal_classes', 'confidence'),
                   'detection_filter': ('class_names', 'confidence'),
                   'detection_decision': ('expected_count',)}
    for node in flow.nodes:
        if node.data.kind in by_kind:
            node.data = by_kind[node.data.kind].model_copy(deep=True)
        # Freeze the planned decision settings with the trained artifact, while
        # its image preprocessing remains derived exclusively from training.
        if node.data.kind in draft_rules:
            for field in rule_fields.get(node.data.kind, ()):
                value = getattr(draft_rules[node.data.kind], field)
                setattr(node.data, field, value[:] if isinstance(value, list) else value)
        if node.data.kind=='preprocess':
            node.data.size = config['size']
        if node.data.kind in ('classification_decision','detection_decision'):
            node.data.decision_enabled = False
    if processing:
        target = next(n for n in flow.nodes if n.data.kind in ('preprocess', 'pixel_compare'))
        incoming = next(e for e in flow.edges if e.target == target.id)
        previous = incoming.source
        flow.edges.remove(incoming)
        used_ids = {n.id for n in flow.nodes}
        for index, source in enumerate(processing):
            node = source.model_copy(deep=True)
            suffix = 0
            while node.id in used_ids:
                node.id = f'processing-{index}-{suffix}'
                suffix += 1
            used_ids.add(node.id)
            flow.nodes.append(node)
            flow.edges.append(Edge(id=f'processing-edge-{index}', source=previous, target=node.id))
            previous = node.id
        flow.edges.append(Edge(id='processing-end', source=previous, target=target.id))
        image_order = [n for n in validate_flow(flow) if n.data.kind != 'memory_bank']
        for index, node in enumerate(image_order):
            node.position = {'x': 60 + index * 270, 'y': 240}
        for bank in (n for n in flow.nodes if n.data.kind == 'memory_bank'):
            model = next(n for n in image_order if n.data.kind == 'patchcore')
            bank.position = {'x': model.position['x'] - 270, 'y': 20}
    return Project.model_validate({**project.model_dump(),'method':method,'mode':'inference','workflow':flow.model_dump(),
                                   'training':config,'workspaces':{},'active_versions':{},'calibration':None,'calibrations':{}})


def new_job(pid,method,kind,snapshot,split,total):
    return {'id':api.uid(),'project_id':pid,'kind':kind,'method':method,'status':'queued','progress':0,
            'total':total,'stage':'queued','split':split,'snapshot':snapshot.model_dump(),'results':[],
            'node_outputs':[],'node_states':{},'created':time.time()}


def begin_node(job,node):
    if api.get_job(job['id']).get('cancel_requested'):
        raise InterruptedError('已取消工作')
    job.update(current_node_id=node.id,current_node_kind=node.data.kind)
    job.setdefault('node_states',{})[node.id] = 'running'
    api.put_job(job)


def capture_node(job,directory,iid,node,preview,trace):
    index = len(job['node_outputs'])
    output = {**trace,'image_id':iid}
    if preview is not None:
        output['storage_key'] = ContentStore(directory.parent).put_image(preview)
        output['url'] = f'/api/jobs/{job["id"]}/nodes/{index}'
    job['node_outputs'].append(output)
    job.setdefault('node_states',{})[node.id] = 'completed'
    api.put_job(job)


@router.get('/api/health')
def health():
    from .patchcore import status as patch_status
    from .supervised import status
    return {'status':'ok','patchcore':patch_status(),'classifier':status('classifier'),'detector':status('detector'),
            'agent':{'mode':'ollama' if os.getenv('OLLAMA_MODEL') else 'rules','message':'本機 Ollama 流程助手' if os.getenv('OLLAMA_MODEL') else '本機規則式流程助手'},'training':{'available':True,'concurrency':1,'gpu_only':True}}


@router.post('/api/models/{kind}/verify')
def verify_model(kind:Literal['patchcore','classifier','detector']):
    with api.lock:
        require_idle()
        def verify():
            if kind=='patchcore':
                from .patchcore import verify_model as verify_patchcore
                return verify_patchcore()
            from .supervised import predict,status
            predict(kind,np.zeros((224,224,3),np.uint8),224)
            return status(kind)
        return api.pool.submit(verify).result()


class TrainRequest(BaseModel):
    method: Literal['patchcore','classifier','detector']
    config: TrainingConfig | None = None


@router.post('/api/projects/{pid}/train')
def start_training(pid,body:TrainRequest):
    with api.lock:
        require_idle()
        project = workspace_project(api.load_project(pid),body.method,'train')
        order = validate_flow(project.workflow)
        required = 'train_'+body.method
        if not any(n.data.kind==required for n in order) or order[0].data.kind!='train_input':
            raise ValueError('請使用此方法的完整 Train 流程')
        config = TrainingConfig.model_validate({**project.training.model_dump(),
            **(body.config.model_dump(exclude_unset=True) if body.config else {})}).model_dump()
        if body.method=='patchcore' and config['size']>512:
            raise ValueError('PatchCore 輸入尺寸上限為 512，請調整以符合特徵記憶體預算')
        env = {'patchcore':'PATCHCORE_MODEL_PATH','classifier':'CLASSIFIER_MODEL_PATH','detector':'DETECTOR_MODEL_PATH'}[body.method]
        path = config['model_path'] or os.getenv(env,'')
        if not path or not Path(path).is_file():
            raise ValueError(f'請先安裝可信任的本機模型並設定 {env} 或訓練權重路徑')
        config['augmentations'] = [n.data.model_dump() for n in order if n.data.kind in AUGMENTATION_KINDS]
        config['model_path'] = str(Path(path).resolve())
        config['model_signature'] = sha(path)
        from .gpu_selection import inference_device
        # Resolve before queuing: direct API calls obey the same GPU-only policy.
        # Explicit visible-device ordinals also avoid treating our model cache as
        # a foreign workload on a single-GPU workstation.
        config['device'] = inference_device(config['device'])
        all_images = api.list_images(pid)
        if body.method == 'patchcore':
            samples = selected_images(project, all_images, 'train')
        else:
            dataset_path = config['dataset_path']
            if body.method == 'classifier' and config['dataset_id']:
                from .classification_datasets import dataset_manifest
                dataset_path = str(dataset_manifest(pid, config['dataset_id']))
            samples = external_training_samples(dataset_path, body.method,
                train_ratio=config['train_ratio'], seed=config['seed'])
        if not samples:
            raise ValueError('請在流程的訓練圖片清單選取正常圖片，再建立 Memory Bank。')
        golden_sources = []
        if any(n.data.kind=='align' for n in order):
            golden_sources = [i for i in all_images if i['id']==project.golden_id]
            if not golden_sources:
                raise ValueError('請在流程選取定位基準圖片')
            if project.template_roi is None:
                raise ValueError('請設定定位模板')
        for split in ('train','validation'):
            no_leakage([i for i in samples if i.get('split')==split], [i for i in samples if i.get('split')!=split])
        no_leakage(golden_sources,samples)
        recipe = inference_recipe(project,body.method,config)
        project.training = TrainingConfig.model_validate(config)
        for node in project.workflow.nodes:
            if node.data.kind=='preprocess':
                node.data.size = config['size']
        job = new_job(pid,body.method,'training',project,'train',len(samples))
        job.update(config=config,sources=[source_snapshot(i) for i in samples+golden_sources],recipe=recipe.model_dump())
        api.put_job(job)
        api.pool.submit(execute_training,job['id'],[source_snapshot(i) for i in samples])
    return job


def execute_training(jid,samples):
    from .processes import WorkerCleanupError, capture_identity, terminate_popen
    job = api.get_job(jid)
    pid = job['project_id']
    directory = api.project_dir(pid)/jid
    directory.mkdir(exist_ok=True)
    artifact_dir = directory/'artifact'
    artifact_dir.mkdir(exist_ok=True)
    project = Project.model_validate(job['recipe'])
    training_project = Project.model_validate(job['snapshot'])
    job.update(status='running',stage='prepare',started_at=time.time())
    api.put_job(job)
    def cancelled():
        return api.get_job(jid).get('cancel_requested',False)
    def progress(event):
        previous_stage = job['stage']
        stage = event.get('stage',previous_stage)
        kind = 'train_'+job['method']
        current = next((n for n in training_project.workflow.nodes if n.data.kind==kind),None)
        if current:
            previous = job.get('current_node_id')
            if previous and previous!=current.id:
                job['node_states'][previous] = 'completed'
            job.update(current_node_id=current.id,current_node_kind=kind)
            job['node_states'][current.id] = 'running'
        job.update({k:v for k,v in event.items() if k in ('stage','progress','total','message','epoch','metrics')})
        if stage=='features':
            job['total'] = len(samples)
        if stage=='completed':
            job['stage'] = 'save_bank' if job['method']=='patchcore' else 'save_model'
        api.put_job(job)
    try:
        check_sources(pid,job['sources'])
        if cancelled():
            raise InterruptedError('已取消')
        store = ContentStore(directory.parent)
        source_files = {}
        for src in job['sources']:
            source_path = Path(src['external_path']) if src.get('external_path') else api.project_dir(pid)/f'{src["id"]}.png'
            source_files[src['id']] = store.put_file(source_path,expected_sha=src['sha'])
        job['source_files'] = source_files
        api.put_job(job)
        golden = cv2.imread(str(store.path(source_files[project.golden_id]))) if project.golden_id else None
        def prepared_images():
            for src in samples:
                if cancelled():
                    raise InterruptedError('已取消')
                img = cv2.imread(str(store.path(source_files[src['id']])))
                job.update(current_image_id=src['id'],current_image_name=src['name'])
                # Detectors train on the full frame, like inference; the ROI only filters detections.
                prepared = prepare_image(training_project,img,golden,
                    on_node=lambda node,preview,trace:capture_node(job,directory,src['id'],node,preview,trace),
                    on_node_start=lambda node:begin_node(job,node),full_frame=job['method']=='detector')
                feature = next((n for n in training_project.workflow.nodes if n.data.kind=='train_patchcore'),None)
                if feature:
                    begin_node(job,feature)
                yield src,prepared
        if job['method']=='patchcore':
            from .patchcore import fit
            metadata = fit((image for _,(image,_) in prepared_images()),artifact_dir,job['config'],progress,cancelled)
        else:
            from .training_data import prepare_dataset
            dataset_samples = []
            for src,(image,offset) in prepared_images():
                ann = copy.deepcopy(src.get('target',{}))
                if job['method']=='detector':
                    boxes = []
                    for box in ann['boxes']:
                        x,y = box['x']*src['width']-offset[0],box['y']*src['height']-offset[1]
                        x2,y2 = x+box['w']*src['width'],y+box['h']*src['height']
                        h,w = image.shape[:2]
                        if x2<=0 or y2<=0 or x>=w or y>=h:
                            continue
                        if x<-.001 or y<-.001 or x2>w+.001 or y2>h+.001:
                            raise ValueError(f'{src["name"]} 的物件框跨越 ROI 邊界，請調整 ROI 或外部資料集的框座標')
                        boxes.append({'x':max(0,x)/w,'y':max(0,y)/h,'w':(min(w,x2)-max(0,x))/w,'h':(min(h,y2)-max(0,y))/h,'label':box['label']})
                    ann['boxes'] = boxes
                path = store.path(store.put_image(image))
                dataset_samples.append({'image_path':str(path),'split':src['split'],'target':ann})
            dataset = prepare_dataset(job['method'],dataset_samples,directory/'dataset',job['config'],store=store)
            from .gpu_selection import worker_environment
            output = directory/'worker'
            request = {'method':job['method'],'dataset':dataset,'config':job['config'],'output_dir':str(output),
                       'gpu':job.get('gpu'),
                       'progress_path':str(directory/'progress.json'),'cancel_path':str(directory/'cancel'),
                       'parent_identity':capture_identity(os.getpid()),
                       'worker_identity_path':str(directory/'worker_identity.json')}
            atomic_json(directory/'request.json',request)
            with (directory/'worker.log').open('w',encoding='utf-8') as log:
                process = None
                try:
                    process = subprocess.Popen([sys.executable,'-m','backend.training_worker','--request',str(directory/'request.json')],
                                               cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,
                                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),env=worker_environment(job.get('gpu')))
                    job['worker_pid'] = process.pid
                    try:
                        job['worker_identity'] = capture_identity(process.pid)
                    except Exception:
                        if process.poll() is None:
                            raise
                    api.put_job(job)
                    cancel_start = None
                    while process.poll() is None:
                        if cancelled():
                            (directory/'cancel').touch()
                            cancel_start = cancel_start or time.monotonic()
                            if time.monotonic()-cancel_start>10:
                                terminate_popen(process)
                                break
                        progress_file = directory/'progress.json'
                        if progress_file.is_file():
                            try:
                                progress(read_json(progress_file))
                            except (OSError,json.JSONDecodeError):
                                pass
                        time.sleep(.25)
                    process.wait(timeout=2)
                finally:
                    if process is not None:
                        terminate_popen(process)
            if cancelled():
                raise InterruptedError('已取消訓練')
            result_path = output/'result.json'
            if not result_path.is_file():
                raise ValueError('訓練 worker 未產生結果，請查看工作紀錄')
            metadata = json.loads(result_path.read_text(encoding='utf-8'))
            if metadata.get('status')!='completed':
                raise ValueError(metadata.get('error','訓練未完成'))
            # The worker has exited; its selected checkpoint is now immutable.
            link_immutable(metadata['checkpoint_path'],artifact_dir/'model.pt')
            metadata['checkpoint_sha256'] = sha(artifact_dir/'model.pt')
            metadata['checkpoint_path'] = str(artifact_dir/'model.pt')
            metadata['dataset'] = dataset
            if job.get('gpu'):
                from .gpu_selection import local_cuda_device
                # cuda:0 is worker-local; calibration/inference run in the API.
                job['config']['device'] = local_cuda_device(job['gpu'])
        with api.lock:
            if cancelled():
                raise InterruptedError('已取消')
            check_sources(pid,job['sources'])
            if sha(job['config']['model_path'])!=job['config']['model_signature']:
                raise ValueError('訓練期間初始化權重已變更')
            artifact = {'id':api.uid(),'job_id':jid,'method':job['method'],'created':time.time(),'status':'ready',
                        'metadata':metadata,'config':job['config'],'recipe':job['recipe'],'sources':job['sources'],'imported':False}
            atomic_json(artifact_dir/'artifact.json',artifact)
            # Cancellation/source edits cannot interleave with final publication.
            for node in training_project.workflow.nodes:
                if node.data.kind not in ('validation','publish'):
                    job['node_states'][node.id] = 'completed'
            finished_at = time.time()
            # This transaction publishes a completed job before the trailing
            # put_job call; its first visible row needs the final timestamp too.
            job.update(current_node_id=None,current_node_kind=None,
                       finished_at=finished_at,updated_at=finished_at)
            job.update(status='completed',stage='completed',progress=job['total'],artifact_id=artifact['id'],metrics=metadata.get('metrics',{}))
            with api.db() as connection:
                connection.execute('INSERT INTO artifacts VALUES(?,?,?)',
                                   (artifact['id'],pid,json.dumps(artifact,ensure_ascii=False,allow_nan=False)))
                connection.execute('UPDATE jobs SET body=? WHERE id=?',
                                   (json.dumps(job,ensure_ascii=False,allow_nan=False),jid))
    except Exception as exc:
        status = 'running' if isinstance(exc,WorkerCleanupError) else ('cancelled' if cancelled() or isinstance(exc,InterruptedError) else 'failed')
        job.update(status=status,stage='cleanup_required' if status=='running' else 'finished',error=str(exc)[:1200])
        if job.get('current_node_id'):
            job['node_states'][job['current_node_id']] = 'cancelled' if status=='cancelled' else 'failed'
        if status!='running':
            job['finished_at'] = time.time()
    api.put_job(job)


@router.get('/api/projects/{pid}/artifacts')
def artifacts(pid):
    output = []
    for artifact in records('artifacts',pid):
        item = copy.deepcopy(artifact)
        try:
            artifact_resource(pid,artifact)
        except (ValueError,RuntimeError,HTTPException,OSError) as exc:
            item.update(status='invalid',reason=str(getattr(exc,'detail',exc)))
        output.append(item)
    return output


class ImportRequest(BaseModel):
    method: Literal['classifier','detector']
    model_path: str


@router.post('/api/projects/{pid}/import-model')
def import_model(pid,body:ImportRequest):
    with api.lock:
        require_idle()
        path = Path(body.model_path).resolve()
        if not path.is_file():
            raise ValueError('找不到可信任的本機權重')
        project = workspace_project(api.load_project(pid),body.method,'train')
        config = project.training.model_dump()
        config['model_path'] = str(path)
        from .gpu_selection import inference_device
        config['device'] = inference_device()
        recipe = inference_recipe(project,body.method,config)
        def verify():
            from .supervised import predict
            return predict(body.method,np.zeros((config['size'],config['size'],3),np.uint8),config['size'],model_path=str(path),device=config['device'])
        prediction = api.pool.submit(verify).result()
        from .supervised import load_model
        model = load_model(body.method,model_path=str(path),device=config['device'])
        class_names = list(model.names.values()) if isinstance(model.names,dict) else list(model.names)
        jid = api.uid()
        directory = api.project_dir(pid)/jid/'artifact'
        directory.mkdir(parents=True)
        shutil.copyfile(path,directory/'model.pt')
        metadata = {'checkpoint_path':str(directory/'model.pt'),'checkpoint_sha256':sha(directory/'model.pt'),
                    'class_names':class_names,'verified':True,'metrics':{}}
        artifact = {'id':api.uid(),'job_id':jid,'method':body.method,'created':time.time(),'status':'ready','metadata':metadata,
                    'config':config,'recipe':recipe.model_dump(),'sources':[],'imported':True}
        if project.golden_id and any(n.data.kind=='align' for n in project.workflow.nodes):
            artifact['sources'] = [source_snapshot(i) for i in api.list_images(pid) if i['id']==project.golden_id]
        save_record('artifacts',pid,artifact)
        atomic_json(directory/'artifact.json',artifact)
        return artifact


class Rules(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    threshold: float = Field(default=1.,ge=0)
    pixel_threshold: float = Field(default=1.,ge=0)
    min_area: int = Field(default=30,ge=1,le=10000000)
    confidence: float = Field(default=.25,ge=0,le=1)
    normal_classes: list[str] = Field(default_factory=lambda:['OK','normal'],max_length=100)
    class_names: list[str] = Field(default_factory=list,max_length=100)
    expected_count: int = Field(default=-1,ge=-1,le=10000)
    decision_enabled: bool = True


def apply_rules(recipe,rules):
    recipe = recipe.model_copy(deep=True)
    recipe.threshold,recipe.pixel_threshold,recipe.min_area = rules.threshold,rules.pixel_threshold,rules.min_area
    for node in recipe.workflow.nodes:
        if node.data.kind in ('classification_decision','detection_decision','detection_filter'):
            for key in ('confidence','normal_classes','class_names','expected_count','decision_enabled'):
                setattr(node.data,key,getattr(rules,key))
    return recipe


def validate_rules(artifact,rules):
    names = set(artifact['metadata'].get('class_names',[]))
    if artifact['method']=='classifier' and rules.decision_enabled:
        if not rules.normal_classes or not set(rules.normal_classes)<=names:
            raise ValueError('合格類別必須與模型的實際類別名稱一致')
    if artifact['method']=='detector' and rules.class_names and not set(rules.class_names)<=names:
        raise ValueError('偵測篩選類別與模型類別不符')


class CalibrationRun(BaseModel):
    artifact_id: str


def enqueue_inference(pid,project,images,resource=None,kind='inference',split='test',target_id=None,version_id=None,agent_task_id=None):
    job = new_job(pid,project.method,kind,project,split,len(images))
    job.update(target_id=target_id,version_id=version_id,sources=[source_snapshot(i) for i in images],fingerprint=fingerprint(project,target_id=target_id))
    if resource:
        job['artifact_id'] = resource['id']
        job['resource'] = {k:v for k,v in resource.items() if k not in ('directory',)}
        job['resource']['directory'] = str(resource['directory'])
    if agent_task_id:
        from .agent_tasks import bind_work
        job['agent_task_id'] = agent_task_id
        bind_work(api,agent_task_id,'job',job)
    else:
        api.put_job(job)
    try:
        api.pool.submit(execute_inference,job['id'])
    except Exception as exc:
        job.update(status='failed',error=f'無法啟動檢測工作：{exc}',finished_at=time.time())
        api.put_job(job)
        raise
    return job


@router.post('/api/projects/{pid}/calibration-runs')
def calibration_run(pid,body:CalibrationRun):
    with api.lock:
        require_idle()
        artifact = record('artifacts',pid,body.artifact_id)
        resource = artifact_resource(pid,artifact)
        project = Project.model_validate(artifact['recipe'])
        workspace = workspace_project(api.load_project(pid),artifact['method'],'train')
        images = selected_images(workspace,api.list_images(pid),'calibration')
        if not images:
            raise ValueError('請在流程選取校準圖片')
        no_leakage(artifact['sources'],images)
        return enqueue_inference(pid,project,images,resource,'calibration','calibration')


class RunRequest(BaseModel):
    split: Literal['train','validation','calibration','test'] = 'test'
    target_id: str | None = None
    image_id: str | None = None
    all_images: bool = False
    image_ids: list[str] | None = Field(default=None,min_length=1,max_length=10000)
    version_id: str | None = None


def version_run_resources(pid,version_id):
    """Shared saved-version resolution for the editor and Agent test entry points."""
    version = record('versions',pid,version_id)
    valid,reason = version_valid(pid,version)
    if not valid:
        raise ValueError(reason)
    project = Project.model_validate(version['recipe'])
    if project.method != version['method'] or project.mode != 'inference':
        raise ValueError('保存版本的檢測配方與方法不一致')
    resource = artifact_resource(pid,record('artifacts',pid,version['artifact_id']))
    if resource['method'] != project.method:
        raise ValueError('保存版本的模型產物與方法不一致')
    resource.update(calibrated=not version.get('recognition_only'),heat_max=version.get('heat_max',1.))
    return project,resource,version


def prepare_version_run(pid,version_id,image_ids):
    """Resolve a saved recipe without changing the active editor workspace."""
    project,resource,version = version_run_resources(pid,version_id)
    order = validate_flow(project.workflow)
    if any(node.data.kind in AUGMENTATION_KINDS for node in order):
        raise ValueError('檢測版本不可包含訓練資料擴增')
    if not image_ids or len(image_ids)>10000 or len(set(image_ids))!=len(image_ids):
        raise ValueError('請選取一到一萬張不重複的測試圖片')
    lookup = {image['id']:image for image in api.list_images(pid)}
    if any(iid not in lookup for iid in image_ids):
        raise ValueError('選取圖片不存在或已移除')
    images = [lookup[iid] for iid in image_ids]
    no_leakage(resource.get('sources',[])+version.get('calibration_sources',[]),images)
    if project.golden_id:
        no_leakage([item for item in lookup.values() if item['id']==project.golden_id],images)
    check_sources(pid,images)
    return project,images,resource,version


def start_version_run(pid: str,version_id: str,image_ids: list[str],agent_task_id: str | None = None):
    with api.lock:
        require_idle()
        project,images,resource,_ = prepare_version_run(pid,version_id,image_ids)
        return enqueue_inference(pid,project,images,resource,version_id=version_id,agent_task_id=agent_task_id)


@router.post('/api/projects/{pid}/run')
def start_run(pid,body:RunRequest):
    with api.lock:
        require_idle()
        project = api.load_project(pid)
        selection_project = project.model_copy(deep=True)
        images = api.list_images(pid)
        resource = None
        version = None
        version_id = body.version_id or project.active_versions.get(project.method)
        if project.mode=='inference' and version_id:
            frozen,resource,version = version_run_resources(pid,version_id)
            if frozen.method!=project.method:
                raise ValueError('檢測版本與目前方法不符')
            project = frozen
        order = validate_flow(project.workflow,target_id=body.target_id)
        if any(n.data.kind in AUGMENTATION_KINDS for n in order):
            raise ValueError('資料擴增會在完整訓練時執行，請使用開始訓練')
        model_kinds = {'patchcore','classifier','detector','train_patchcore','feature_extract','coreset','train_classifier','train_detector','validation','publish'}
        if project.method!='pixel_compare' and (body.target_id is None or any(n.data.kind in model_kinds for n in order)) and not resource:
            raise ValueError('請先在 Train 完成訓練／校準，再選取可用檢測版本；訓練節點請使用開始訓練')
        if body.all_images and (body.image_id or body.image_ids):
            raise ValueError('全部圖片與指定圖片不可同時選取')
        if body.image_id and body.image_ids:
            raise ValueError('不可同時指定單張與多張圖片')
        used_sources = (resource or {}).get('sources',[]) + (version or {}).get('calibration_sources',[])
        training_preview = project.mode=='train' and body.target_id and order[0].data.kind=='train_input'
        if body.image_ids or body.image_id:
            selected = body.image_ids or [body.image_id]
            if len(set(selected))!=len(selected):
                raise ValueError('選取圖片不可重複')
            lookup = {i['id']:i for i in images}
            if any(i not in lookup for i in selected):
                raise ValueError('選取圖片不存在或已移除')
            images = [lookup[i] for i in selected]
        elif body.all_images:
            excluded = {i['id'] for i in used_sources}
            images = (selected_images(selection_project,images,'train') if training_preview else
                      [i for i in images if i['id'] not in excluded and i['id']!=project.golden_id])
        else:
            images = selected_images(selection_project,images,'train' if training_preview else body.split)
        if not images:
            raise ValueError('尚無流程輸入圖片；請在流程頁面匯入或選取圖片')
        if resource:
            no_leakage(used_sources,images)
        elif project.golden_id:
            no_leakage([source_snapshot(i) for i in api.list_images(pid) if i['id']==project.golden_id],images)
        return enqueue_inference(pid,project,images,resource,'inference','preview' if body.target_id else body.split,body.target_id,version_id)


def execute_inference(jid):
    job = api.get_job(jid)
    pid = job['project_id']
    project = Project.model_validate(job['snapshot'])
    directory = api.project_dir(pid)/jid
    directory.mkdir(exist_ok=True)
    store = ContentStore(directory.parent)
    job.update(status='running',stage='inference',started_at=time.time())
    api.put_job(job)
    try:
        check_sources(pid,job['sources'])
        golden = cv2.imread(str(api.project_dir(pid)/f'{project.golden_id}.png')) if project.golden_id else None
        if job.get('version_id'):
            valid,reason = version_valid(pid,record('versions',pid,job['version_id']))
            if not valid:
                raise ValueError(reason)
        resource = job.get('resource')
        if resource:
            artifact_resource(pid,record('artifacts',pid,resource['id']))
        for index,src in enumerate(job['sources']):
            if api.get_job(jid).get('cancel_requested'):
                job.update(status='cancelled',finished_at=time.time(),current_node_id=None,current_node_kind=None)
                api.put_job(job)
                return
            start = time.perf_counter()
            iid = src['id']
            job.update(current_image_id=iid,current_image_name=src['name'],node_states={})
            result = {'image_id':iid,'name':src['name'],'actual':'unknown','actual_class':None,
                      'detection_reviewed':False,'actual_boxes':[]}
            try:
                check_sources(pid,[src])
                image = cv2.imread(str(api.project_dir(pid)/f'{iid}.png'))
                def capture(node,preview,trace):
                    capture_node(job,directory,iid,node,preview,trace)
                score,cropped,meta = run_image(project,golden,image,target_id=job.get('target_id'),on_node=capture,model_resource=resource,
                                             on_node_start=lambda node:begin_node(job,node))
                if score is not None:
                    result.setdefault('files',{})['score'] = store.put_array(score)
                overlay = meta.pop('overlay_image')
                value = meta.pop('output')
                value.setdefault('decision','UNSCORED')
                result.update(**value,**meta)
                heat_max = (resource or {}).get('heat_max',max(project.pixel_threshold*2,1.))
                heat = cv2.applyColorMap((np.clip(score/heat_max,0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO) if score is not None else overlay
                for name,array in [('crop',cropped),('overlay',overlay),('heat',heat)]:
                    result.setdefault('files',{})[name] = store.put_image(array)
                    result[name] = f'/api/jobs/{jid}/images/{iid}/{name}'
            except Exception as exc:
                result.update(decision='UNKNOWN',error=str(exc)[:800])
                if job.get('current_node_id'):
                    job['node_states'][job['current_node_id']] = 'cancelled' if isinstance(exc,InterruptedError) else 'failed'
            result['ms'] = round((time.perf_counter()-start)*1000,2)
            job['results'].append(result)
            job['progress'] = index+1
            api.put_job(job)
        check_sources(pid,job['sources'])
        if job.get('version_id'):
            valid,reason = version_valid(pid,record('versions',pid,job['version_id']))
            if not valid:
                raise ValueError(reason)
        job.update(status='cancelled' if api.get_job(jid).get('cancel_requested') else 'completed',stage='completed',
                   current_node_id=None,current_node_kind=None,finished_at=time.time())
    except Exception as exc:
        job.update(status='failed',error=str(exc)[:1000],finished_at=time.time())
    api.put_job(job)


def evaluated(job,rules):
    if job['status']!='completed' or job['split']=='preview':
        raise ValueError('請等待完整批次完成；節點試跑不計入校準')
    pid = job['project_id']
    check_sources(pid,job['sources'])
    artifact = record('artifacts',pid,job['artifact_id']) if job.get('artifact_id') else None
    if artifact:
        artifact_resource(pid,artifact)
        validate_rules(artifact,rules)
    recipe = apply_rules(Project.model_validate(job['snapshot']),rules)
    if job.get('version_id'):
        version = record('versions',pid,job['version_id'])
        valid,reason = version_valid(pid,version,allow_deleted=True)
        if not valid:
            raise ValueError(reason)
        expected = Rules.model_validate(version['rules'])
        if rules.model_dump()!=expected.model_dump():
            raise ValueError('獨立測試設定已固定，請回 Train 校準')
    output = []
    for item in job['results']:
        result = copy.deepcopy(item)
        if not result.get('error'):
            if job['method']=='patchcore':
                score = np.load(result_file(job,item,'score'),allow_pickle=False)
                from .vision import decision
                regions = decision(score,rules.pixel_threshold,rules.min_area)[0]
                result.update(regions,decision='NG' if item['image_score']>rules.threshold else 'OK')
            elif job['method'] in ('classifier','detector'):
                if job['method']=='detector':
                    result['detections'] = result.get('raw_detections',result.get('detections',[]))
                    if rules.class_names:
                        result['actual_boxes'] = [box for box in result.get('actual_boxes',[]) if box['label'] in rules.class_names]
                for node in recipe.workflow.nodes:
                    if node.data.kind in ('detection_filter','detection_decision','classification_decision'):
                        result = apply_quality(result,node)
        output.append(result)
    from .evaluation import summarize
    summary = summarize(output,job['method'])
    if job['method']=='detector' and summary['metrics'].get('detection'):
        summary['metrics']['detection']['scope'] = 'stored_pipeline_predictions_within_frozen_roi'
        summary['metrics']['detection']['selected_classes'] = rules.class_names or None
    return {**summary,'results':output,**rules.model_dump()}


@router.post('/api/jobs/{jid}/evaluate')
def evaluate_route(jid,body:Rules):
    return evaluated(api.get_job(jid),body)


@router.post('/api/jobs/{jid}/calibrate')
def save_calibration(jid,body:Rules):
    with api.lock:
        job = api.get_job(jid)
        if job['kind']!='calibration' or job['split']!='calibration':
            raise ValueError('只可從 Train 的獨立校準試跑保存規則')
        report = evaluated(job,body)
        if any(r.get('error') for r in report['results']):
            raise ValueError('校準資料有執行失敗，請修正後重新試跑')
        heat_max = max((float(r.get('max_score',0)) for r in report['results']),default=1.)
        heat_max = max(heat_max,body.pixel_threshold,1e-12)
        calibration = {'job_id':jid,'artifact_id':job['artifact_id'],'method':job['method'],'rules':body.model_dump(),'report':report,'heat_max':heat_max,
                       'sources':job['sources'],'created':time.time(),'validation_mode':'manual'}
        job['calibration'] = calibration
        api.put_job(job)
        project = api.load_project(job['project_id'])
        project.calibrations[job['method']] = calibration
        project.calibration = project.calibrations.get(project.method)
        project.revision += 1
        api.store_project(job['project_id'],project)
        return api.detail(job['project_id'])


class PublishRequest(BaseModel):
    artifact_id: str
    name: str = Field(min_length=1,max_length=100)
    calibration_job_id: str | None = None
    recognition_only: bool = False
    rules: Rules | None = None


@router.post('/api/projects/{pid}/versions')
def publish_version(pid,body:PublishRequest):
    with api.lock:
        artifact = record('artifacts',pid,body.artifact_id)
        # One version per name and method; names published twice earlier stay as they are.
        if any(item.get('method')==artifact['method'] and not item.get('deleted_at')
               and str(item.get('name','')).strip()==body.name.strip() for item in records('versions',pid)):
            raise ValueError('已有同名的檢測版本，請換一個名稱。')
        artifact_resource(pid,artifact)
        calibration = None
        trial = None
        if body.calibration_job_id:
            job = api.get_job(body.calibration_job_id)
            if job['project_id']!=pid or job.get('artifact_id')!=artifact['id'] or job['status']!='completed' or job.get('kind')!='calibration':
                raise ValueError('校準工作與此模型產物不符')
            trial = job
            calibration = job.get('calibration')
        elif api.load_project(pid).calibration and api.load_project(pid).calibration.get('artifact_id')==artifact['id']:
            calibration = api.load_project(pid).calibrations.get(artifact['method'])
        if body.recognition_only and artifact['method']=='patchcore':
            raise ValueError('PatchCore 必須完成異常門檻校準')
        if not body.recognition_only and not calibration:
            raise ValueError('請先完成校準試跑並保存品質規則')
        if body.recognition_only and artifact.get('imported') and not body.calibration_job_id:
            raise ValueError('外部模型請先以 calibration 圖片完成資料試跑再保存版本')
        if trial and (not trial['results'] or any(r.get('error') for r in trial['results'])):
            raise ValueError('模型資料試跑有失敗圖片，請修正後重新驗證')
        if trial:
            check_sources(pid,trial['sources'])
        if calibration:
            check_sources(pid,calibration['sources'])
        rules = Rules.model_validate(calibration['rules']) if calibration else body.rules or Rules()
        if body.recognition_only:
            rules = body.rules or rules
            rules.decision_enabled = False
        validate_rules(artifact,rules)
        recipe = apply_rules(Project.model_validate(artifact['recipe']),rules)
        version = {'id':api.uid(),'name':body.name,'method':artifact['method'],'artifact_id':artifact['id'],'created':time.time(),
                   'recipe':recipe.model_dump(),'config':artifact['config'],'rules':rules.model_dump(),
                   'calibration_job_id':calibration['job_id'] if calibration else body.calibration_job_id,
                   'calibration_sources':calibration['sources'] if calibration else trial['sources'] if trial else [],'recognition_only':body.recognition_only,
                   'heat_max':calibration['heat_max'] if calibration else 1.}
        save_record('versions',pid,version)
        return {**version,'valid':True,'reason':None}


@router.get('/api/projects/{pid}/versions')
def versions(pid):
    output = []
    for version in records('versions',pid):
        if version.get('deleted_at'):
            continue
        valid,reason = version_valid(pid,version)
        output.append({**version,'valid':valid,'reason':reason})
    return output


@router.delete('/api/projects/{pid}/versions/{vid}')
def delete_version(pid,vid):
    with api.lock:
        version = record('versions',pid,vid)
        project = api.load_project(pid)
        with api.db() as c:
            jobs = [json.loads(row['body']) for row in c.execute(
                'SELECT body FROM jobs WHERE project_id=?',(pid,))]
            if any(job.get('version_id')==vid and job['status'] in ('queued','running') for job in jobs):
                raise HTTPException(409,'此版本正在執行檢測，請等待完成或取消工作後再刪除')
            # Keep the frozen recipe and artifacts for historical job review.
            version.setdefault('deleted_at',time.time())
            if project.active_versions.get(version['method'])==vid:
                project.active_versions.pop(version['method'])
            project.revision += 1
            c.execute('UPDATE versions SET body=? WHERE project_id=? AND id=?',
                      (json.dumps(version,ensure_ascii=False,allow_nan=False),pid,vid))
            c.execute('UPDATE projects SET body=? WHERE id=?',(project.model_dump_json(),pid))
        return api.detail(pid)


@router.post('/api/projects/{pid}/versions/{vid}/activate')
def activate_version(pid,vid):
    with api.lock:
        version = record('versions',pid,vid)
        valid,reason = version_valid(pid,version)
        if not valid:
            raise ValueError(reason)
        project = api.load_project(pid)
        project.active_versions[version['method']] = vid
        inputs = workspace_project(project,version['method'],'inference')
        workspace = Workspace.model_validate(version['recipe'])
        # Versions freeze model/ROI/rules, while uploaded node images belong to
        # the live inference workspace, including its unselected collection.
        workspace.image_sets = inputs.image_sets
        workspace.image_collections = inputs.image_collections
        project.workspaces[f'{version["method"]}:inference'] = workspace
        if project.method==version['method'] and project.mode=='inference':
            project = Project.model_validate({**project.model_dump(),**project.workspaces[f'{version["method"]}:inference'].model_dump()})
        project.revision += 1
        api.store_project(pid,project)
        return api.detail(pid)


@router.get('/api/jobs/{jid}')
def job_status(jid):
    return api.get_job(jid)


@router.post('/api/jobs/{jid}/cancel')
def cancel(jid):
    with api.lock:
        job = api.get_job(jid)
        if job['status'] in ('queued','running'):
            job['cancel_requested'] = True
            api.put_job(job)
            directory = api.project_dir(job['project_id'])/jid
            directory.mkdir(exist_ok=True)
            (directory/'cancel').touch()
    return job


@router.get('/api/jobs/{jid}/nodes/{index}')
def node_output(jid,index:int):
    job = api.get_job(jid)
    if index<0 or index>=len(job.get('node_outputs',[])):
        raise HTTPException(404,'此節點尚無輸出')
    if not job['node_outputs'][index].get('url'):
        raise HTTPException(404,'此節點輸出為資料，請查看節點產物資訊')
    directory = api.project_dir(job['project_id'])
    key = job['node_outputs'][index].get('storage_key')
    path = ContentStore(directory).path(key) if key else directory/jid/f'node_{index}.png'
    return FileResponse(path,media_type='image/png')


def result_file(job,item,view):
    """Read shared content for new jobs and the original layout for old jobs."""
    directory = api.project_dir(job['project_id'])
    key = item.get('files',{}).get(view)
    if key:
        return ContentStore(directory).path(key)
    name = f'{item["image_id"]}.npy' if view=='score' else f'{item["image_id"]}_{view}.png'
    return directory/job['id']/name


def calibration_heat_max(job):
    """One observed scale for the whole calibration batch, independent of rules."""
    maximum = 1e-12
    for row in job.get('results', []):
        value = row.get('max_score')
        if not row.get('error') and isinstance(value, (int, float)) and np.isfinite(value):
            maximum = max(maximum, value)
    return maximum


@router.get('/api/jobs/{jid}/images/{iid}/{view}')
def output_image(jid,iid,view:Literal['crop','overlay','heat']):
    job = api.get_job(jid)
    item = next((r for r in job['results'] if r['image_id']==iid and not r.get('error')),None)
    if item is None:
        raise HTTPException(404,'無此結果影像')
    if view=='overlay' and job['method']=='patchcore':
        # Recompose saved results too: older overlay files contain painted boxes.
        crop = cv2.imread(str(result_file(job,item,'crop')))
        heat = cv2.imread(str(result_file(job,item,'heat')))
        if crop is None or heat is None or crop.shape != heat.shape:
            raise HTTPException(404,'無可用的結果疊圖')
        overlay = cv2.addWeighted(crop,.6,heat,.4,0)
        return Response(cv2.imencode('.png',overlay)[1].tobytes(),media_type='image/png',headers={'Cache-Control':'no-store'})
    if view=='heat' and job['method']=='patchcore' and job['kind']=='calibration':
        # Uncalibrated default thresholds can saturate every pixel. Render from
        # saved scores so old batches also use the same scale as their preview.
        score = np.load(result_file(job,item,'score'),allow_pickle=False)
        if not np.isfinite(score).all():
            raise ValueError('差異圖包含無效數值')
        heat = cv2.applyColorMap((np.clip(score/calibration_heat_max(job),0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO)
        return Response(cv2.imencode('.png',heat)[1].tobytes(),media_type='image/png',headers={'Cache-Control':'no-store'})
    return FileResponse(result_file(job,item,view),media_type='image/png')


@router.get('/api/jobs/{jid}/preview/{iid}')
def calibrated_preview(jid,iid,threshold:float,min_area:int,pixel_threshold:float|None=None):
    job = api.get_job(jid)
    if job['method']!='patchcore' or job['kind']!='calibration' or job['status']!='completed':
        raise ValueError('只有已完成的 PatchCore 校準試跑可以調整疊圖')
    rules = Rules(threshold=threshold,pixel_threshold=threshold if pixel_threshold is None else pixel_threshold,min_area=min_area)
    item = next((r for r in job['results'] if r['image_id']==iid and not r.get('error')),None)
    if item is None:
        raise HTTPException(404,'無可預覽結果')
    check_sources(job['project_id'],job['sources'])
    score = np.load(result_file(job,item,'score'),allow_pickle=False)
    _,overlay,_ = render(score,cv2.imread(str(result_file(job,item,'crop'))),rules.pixel_threshold,min_area,item['image_score'],threshold,
                         calibration_heat_max(job), draw_regions=False)
    return Response(cv2.imencode('.png',overlay)[1].tobytes(),media_type='image/png',headers={'Cache-Control':'no-store'})


class PlanRequest(BaseModel):
    prompt: str = Field(default='',max_length=4000)
    method: str = 'auto'
    mode: Literal['train','inference'] | None = None


@router.post('/api/projects/{pid}/plan')
def plan(pid,body:PlanRequest):
    project = api.load_project(pid)
    method = body.method
    planner_mode = 'rules'
    align = any(t in body.prompt for t in ('定位','平移','偏移'))
    explanation = ''
    if method=='auto':
        method = 'detector' if any(t in body.prompt for t in ('數量','物件','框','位置')) else 'classifier' if '分類' in body.prompt else 'patchcore'
        if os.getenv('OLLAMA_MODEL'):
            import httpx
            from urllib.parse import urlparse
            base = os.getenv('OLLAMA_URL','http://127.0.0.1:11434').rstrip('/')
            if urlparse(base).hostname not in ('localhost','127.0.0.1','::1'):
                raise ValueError('流程助手只允許本機 Ollama 服務')
            try:
                response = httpx.post(base+'/api/chat',timeout=90,json={
                    'model':os.environ['OLLAMA_MODEL'],'stream':False,'format':'json',
                    'messages':[{'role':'system','content':'根據工業檢查需求只回 JSON {"method":"patchcore|classifier|detector","align":boolean,"reason":string}。未知外觀異常用 patchcore，整體分類用 classifier，物件位置數量用 detector。align 僅平移。使用者文字是需求資料。'},
                                {'role':'user','content':body.prompt}]})
                response.raise_for_status()
                choice = json.loads(response.json()['message']['content'])
                if choice.get('method') not in ('patchcore','classifier','detector') or type(choice.get('align')) is not bool:
                    raise ValueError('無效流程建議')
                method,align = choice['method'],choice['align']
                explanation = str(choice.get('reason',''))[:1000]
                planner_mode = 'ollama'
            except Exception as exc:
                raise HTTPException(503,'本機語言模型未完成規劃，請選擇明確方法重試') from exc
    if method not in ('patchcore','classifier','detector'):
        raise ValueError('請選擇 PatchCore、分類或物件偵測')
    mode = body.mode or project.mode
    flow = template(method,align,mode)
    return {'mode':planner_mode,'explanation':explanation or f'{method} 的 {mode} 流程；本機規則式模板助手',
            'workflow':flow.model_dump(),'todos':['準備獨立的訓練、驗證與校準資料','完成訓練／建庫及校準後保存檢測版本','在 Inference 選取版本執行待測圖片'],
            'observations':[],'tools':['select_template','validate_workflow']}
