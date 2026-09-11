import io
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path
import numpy as np
import cv2
import pytest
from pydantic import ValidationError

# Never run automated tests against the user's persisted dataset.
os.environ['INSPECTFLOW_DATA']=tempfile.mkdtemp(prefix='inspectflow-tests-')
os.environ.pop('PATCHCORE_MODEL_PATH',None)
os.environ.pop('OLLAMA_MODEL',None)
from backend.main import app, ROOT
from backend.contracts import Project, Rect, Node, NodeData, Edge, Workflow, template, validate_flow, fingerprint
from backend.vision import decision, run_image, NotReady
from fastapi.testclient import TestClient
client=TestClient(app)


def new_demo():
    r=client.post('/api/projects',json={'name':'測試專案'}); assert r.status_code==200,r.text
    pid=r.json()['id'];r=client.post(f'/api/projects/{pid}/demo');assert r.status_code==200,r.text
    return r.json()


def run(pid,split='calibration'):
    r=client.post(f'/api/projects/{pid}/run',json={'split':split});assert r.status_code==200,r.text
    jid=r.json()['id']
    for _ in range(500):
        job=client.get('/api/jobs/'+jid).json()
        if job['status'] not in ('queued','running'): return job
        time.sleep(.01)
    raise AssertionError('job timeout')


def test_threshold_strict_and_connected_area():
    scores=np.zeros((20,20),np.float32);scores[2:6,3:7]=.4;scores[12,12]=.9
    r,_=decision(scores,.4,2);assert r['decision']=='OK'
    r,m=decision(scores,.39,2);assert r['decision']=='NG' and m.sum()==16
    assert r['regions'][0]['area']==16


def test_no_imagewise_normalization():
    a=np.ones((4,4),np.float32)*.1;b=np.ones((4,4),np.float32)*.8
    assert decision(a,.5,2)[0]['decision']=='OK'
    assert decision(b,.5,2)[0]['decision']=='NG'


@pytest.mark.parametrize('method',['patchcore','pixel_compare','detector','classifier'])
def test_templates(method):
    flow=template(method,True);assert len(validate_flow(flow))==len(flow.nodes)
    assert any(n.data.kind=='threshold' for n in flow.nodes)==(method=='patchcore')


def test_cycles_disconnect_types_and_duplicates():
    flow=template();flow.edges.append(Edge(id='cycle',source=flow.nodes[-1].id,target='n0'))
    with pytest.raises(ValueError):validate_flow(flow)
    flow=template();flow.edges.pop()
    with pytest.raises(ValueError):validate_flow(flow)
    flow=template();flow.nodes[1].data.kind='threshold'
    with pytest.raises(ValueError):validate_flow(flow)
    flow=template();flow.edges.append(flow.edges[0])
    with pytest.raises(ValueError):validate_flow(flow)


def test_fingerprint_excludes_threshold_and_layout():
    p=Project(workflow=template());a=fingerprint(p)
    p.threshold=.7;p.min_area=999;p.workflow.nodes[0].position={'x':900,'y':10}
    assert fingerprint(p)==a
    p.roi=Rect(x=.1,y=.1,w=.8,h=.8);assert fingerprint(p)!=a


def test_rect_bounds():
    with pytest.raises(ValidationError):Rect(x=.9,y=0,w=.2,h=1)
    with pytest.raises(ValidationError):Rect(x=0,y=0,w=0,h=1)


def test_translation_geometry():
    rng=np.random.default_rng(5);golden=rng.integers(0,255,(100,150,3),np.uint8)
    moved=cv2.warpAffine(golden,np.float32([[1,0,7],[0,1,4]]),(150,100))
    p=Project(workflow=template('pixel_compare',True),roi=Rect(x=.2,y=.2,w=.4,h=.4),template_roi=Rect(x=.15,y=.15,w=.2,h=.2))
    score,crop,meta=run_image(p,golden,moved)
    assert np.max(score)==0 and meta['offset']==[37,24]
    assert meta['traces'][1]['translation']==[7,4]
    partial=run_image(p,golden,moved,target_id='n1')[2]
    assert [t['kind'] for t in partial['traces']]==['input','align']
    assert partial['traces'][1]['translation']==[7,4]


def test_alignment_invalid_is_not_ok():
    p=Project(workflow=template('pixel_compare',True),template_roi=Rect(x=0,y=0,w=.5,h=.5))
    with pytest.raises(ValueError,match='紋理不足'):run_image(p,np.zeros((40,40,3),np.uint8),np.zeros((40,40,3),np.uint8))


def test_missing_patchcore_never_falls_back(monkeypatch):
    from backend import patchcore
    monkeypatch.delenv('PATCHCORE_MODEL_PATH', raising=False)
    with pytest.raises(patchcore.NotReady): patchcore.model_signature()




def test_project_revision_conflict():
    p=new_demo();r=client.put('/api/projects/'+p['id'],json=p);assert r.status_code==200
    assert client.put('/api/projects/'+p['id'],json=p).status_code==409


def test_annotations_export_and_group_leakage():
    p=new_demo();pid=p['id'];image=p['images'][1];ann=image['annotation']
    ann['boxes']=[{'x':.2,'y':.3,'w':.1,'h':.2,'label':'刮痕'}]
    r=client.put(f'/api/projects/{pid}/images/{image["id"]}',json=ann);assert r.status_code==200
    test_image=p['images'][-1];test_ann=test_image['annotation'];test_ann['group']=ann['group']
    assert client.put(f'/api/projects/{pid}/images/{test_image["id"]}',json=test_ann).status_code==422
    r=client.get(f'/api/projects/{pid}/export');assert r.status_code==200
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        coco=json.loads(z.read('coco.json'));assert coco['annotations'][0]['bbox']==[96.,96.,48.,64.]
        assert len(coco['images'])==7


def test_upload_decode_duplicate_and_golden_removal():
    p=new_demo();pid=p['id'];iid=p['images'][0]['id']
    data=client.get(f'/api/projects/{pid}/images/{iid}/file').content
    assert client.post(f'/api/projects/{pid}/images',files={'file':('duplicate.png',data,'image/png')}).status_code==422
    assert client.post(f'/api/projects/{pid}/images',files={'file':('bad.png',b'not an image','image/png')}).status_code==422
    response=client.delete(f'/api/projects/{pid}/images/{iid}')
    assert response.status_code==200, response.text
    changed=client.get(f'/api/projects/{pid}').json()
    assert changed['golden_id'] is None
    assert changed['calibration'] is None
    assert changed['revision']==p['revision']+1
    assert changed['workflow']==p['workflow']
    assert iid not in {image['id'] for image in changed['images']}
    assert (ROOT/pid/f'{iid}.png').exists()
    assert client.get(f'/api/projects/{pid}/images/{iid}/file').status_code==404


def test_remove_other_image_preserves_golden_and_drops_legacy_calibration():
    from backend.main import db
    p=new_demo(); pid=p['id']; iid=p['images'][1]['id']
    with db() as c:
        body=json.loads(c.execute('SELECT body FROM projects WHERE id=?',(pid,)).fetchone()['body'])
        body['calibration']={'fingerprint':'previous-calibration'}
        c.execute('UPDATE projects SET body=? WHERE id=?',(json.dumps(body),pid))
    other=client.post('/api/projects',json={'name':'other'}).json()['id']
    assert client.delete(f'/api/projects/{other}/images/{iid}').status_code==404
    unchanged=client.get(f'/api/projects/{pid}').json()
    assert unchanged['calibration'] is None  # Old fingerprints are not version-bound calibration.
    assert iid in {image['id'] for image in unchanged['images']}
    assert client.delete(f'/api/projects/{pid}/images/{iid}').status_code==200
    changed=client.get(f'/api/projects/{pid}').json()
    assert changed['golden_id']==p['golden_id']
    assert changed['calibration'] is None
    assert changed['revision']==p['revision']+1
    assert changed['workflow']==p['workflow']
    assert iid not in {image['id'] for image in changed['images']}


def test_agent_real_templates_and_version_requirement():
    p=new_demo();pid=p['id']
    r=client.post(f'/api/projects/{pid}/plan',json={'prompt':'分類整體 OK NG','method':'auto'}).json()
    assert r['mode']=='rules' and any(n['data']['kind']=='classifier' for n in r['workflow']['nodes'])
    r=client.post(f'/api/projects/{pid}/plan',json={'prompt':'表面會偏移','method':'patchcore'}).json()
    assert any(n['data']['kind']=='align' for n in r['workflow']['nodes'])
    p.update(method='patchcore',mode='inference');p['workflow']=template('patchcore').model_dump();client.put('/api/projects/'+pid,json=p)
    response=client.post(f'/api/projects/{pid}/run',json={'split':'test'})
    assert response.status_code in (409,422), response.text


def test_foreign_origin_cannot_write():
    r=client.post('/api/projects',json={'name':'bad'},headers={'Origin':'https://example.com'})
    assert r.status_code==403


def test_supervised_missing_weights(monkeypatch):
    monkeypatch.delenv('CLASSIFIER_MODEL_PATH',raising=False)
    p=Project(workflow=template('classifier'))
    assert validate_flow(p.workflow,executable=True)
    with pytest.raises(NotReady):run_image(p,None,np.zeros((64,64,3),np.uint8))


def wait_job(jid):
    for _ in range(500):
        job=client.get('/api/jobs/'+jid).json()
        if job['status'] not in ('queued','running'):return job
        time.sleep(.01)
    raise AssertionError('job timeout')


def test_partial_api_without_golden_and_with_unfinished_downstream():
    p=new_demo();pid=p['id'];iid=p['images'][1]['id']
    p['golden_id']=None;p.update(method='patchcore',mode='inference');p['workflow']=template('patchcore').model_dump()
    p['workflow']['edges']=[e for e in p['workflow']['edges'] if e['target']!='n5']
    p['roi']={'x':.2,'y':.2,'w':.6,'h':.6}
    assert client.put('/api/projects/'+pid,json=p).status_code==200
    r=client.post(f'/api/projects/{pid}/run',json={'target_id':'n1','image_id':iid})
    assert r.status_code==200,r.text
    job=wait_job(r.json()['id'])
    assert job['status']=='completed' and job['split']=='preview'
    assert [o['kind'] for o in job['node_outputs']]==['input','crop']
    assert job['node_outputs'][0]['shape']!=job['node_outputs'][1]['shape']
    for output in job['node_outputs']:
        response=client.get(output['url']);assert response.status_code==200
        decoded=cv2.imdecode(np.frombuffer(response.content,np.uint8),cv2.IMREAD_COLOR)
        assert list(decoded.shape[:2])==output['shape']
    assert client.get(f'/api/jobs/{job["id"]}/nodes/2').status_code==404
    assert client.post(f'/api/jobs/{job["id"]}/evaluate',json={'threshold':.1,'min_area':1}).status_code==422


def test_missing_version_rejected_after_valid_upstream_preview(monkeypatch):
    monkeypatch.delenv('CLASSIFIER_MODEL_PATH',raising=False)
    p=new_demo();pid=p['id'];p['golden_id']=None;p.update(method='classifier',mode='inference');p['workflow']=template('classifier').model_dump()
    client.put('/api/projects/'+pid,json=p)
    r=client.post(f'/api/projects/{pid}/run',json={'target_id':'n2','image_id':p['images'][1]['id']})
    assert r.status_code==200,r.text
    job=wait_job(r.json()['id'])
    assert job['status']=='completed'
    assert [o['kind'] for o in job['node_outputs']]==['input','crop','preprocess']
    jobs_before=client.get(f'/api/projects/{pid}').json()['jobs']
    denied=client.post(f'/api/projects/{pid}/run',json={'target_id':'n3','image_id':p['images'][1]['id']})
    assert denied.status_code==422 and '版本' in denied.text
    assert client.get(f'/api/projects/{pid}').json()['jobs']==jobs_before
    assert client.get(job['node_outputs'][-1]['url']).status_code==200


@pytest.mark.parametrize('target,kinds', [('n1',['input','crop']), ('n2',['input','crop','preprocess'])])
def test_dataset_node_run_replays_connected_ancestors_with_shared_roi(target,kinds):
    p=new_demo();pid=p['id']
    p.update(method='classifier',mode='inference');p['workflow']=template('classifier').model_dump()
    # Execution follows edges, not array order or downstream model readiness.
    p['workflow']['nodes'].reverse()
    p['workflow']['edges'].reverse()
    p['roi']={'x':.25,'y':.25,'w':.5,'h':.5}
    assert client.put('/api/projects/'+pid,json=p).status_code==200
    removed=next(i['id'] for i in p['images'] if i['id']!=p['golden_id'])
    assert client.delete(f'/api/projects/{pid}/images/{removed}').status_code==200
    active=[i for i in p['images'] if i['id']!=removed]
    query_images=[i for i in active if i['id']!=p['golden_id']]
    r=client.post(f'/api/projects/{pid}/run',json={'target_id':target,'all_images':True})
    assert r.status_code==200,r.text
    job=wait_job(r.json()['id'])
    assert job['status']=='completed' and job['total']==len(query_images)
    assert {r['image_id'] for r in job['results']}=={i['id'] for i in query_images}
    assert all('error' not in r for r in job['results'])
    for img in query_images:
        outputs=[o for o in job['node_outputs'] if o['image_id']==img['id']]
        assert [o['kind'] for o in outputs]==kinds
        original=cv2.imdecode(np.frombuffer(client.get(img['url']).content,np.uint8),cv2.IMREAD_COLOR)
        h,w=original.shape[:2]
        expected=original[int(h*.25):round(h*.75),int(w*.25):round(w*.75)]
        actual=cv2.imdecode(np.frombuffer(client.get(outputs[1]['url']).content,np.uint8),cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(actual,expected)
        if target=='n2':
            size=next(n['data']['size'] for n in p['workflow']['nodes'] if n['id']=='n2')
            actual=cv2.imdecode(np.frombuffer(client.get(outputs[2]['url']).content,np.uint8),cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(actual,cv2.resize(expected,(size,size)))




def test_partial_validates_only_ancestors():
    flow=template('patchcore');flow.edges[3].target='missing'
    assert len(validate_flow(flow,target_id='n1'))==2
    with pytest.raises(ValueError):validate_flow(flow)
    with pytest.raises(ValueError):validate_flow(flow,target_id='absent')
    flow.edges.append(Edge(id='cycle',source='n1',target='n0'))
    with pytest.raises(ValueError,match='循環'):validate_flow(flow,target_id='n1')


def test_supervised_decisions_and_original_coordinates(monkeypatch):
    from backend import supervised
    image=np.zeros((100,200,3),np.uint8)
    monkeypatch.setattr(supervised,'predict',lambda *args, **kwargs:{'detections':[
        {'bbox':[0.,0.,128.,128.],'name':'scratch','confidence':.9},
        {'bbox':[1.,1.,10.,10.],'name':'dust','confidence':.1}]})
    p=Project(workflow=template('detector'),roi=Rect(x=.25,y=.2,w=.5,h=.6))
    next(n for n in p.workflow.nodes if n.data.kind=='preprocess').data.size=256
    resource={'model_path':'test-only.pt','config':{}}
    _,_,meta=run_image(p,None,image,model_resource=resource)
    assert meta['output']['decision']=='NG' and meta['output']['count']==1
    assert meta['output']['detections'][0]['original_bbox']==[50.,20.,100.,50.]
    p.workflow.nodes[-2].data.expected_count=1
    assert run_image(p,None,image,model_resource=resource)[2]['output']['decision']=='OK'
    monkeypatch.setattr(supervised,'predict',lambda *args, **kwargs:{'classes':[{'name':'OK','confidence':.8},{'name':'NG','confidence':.2}]})
    p=Project(workflow=template('classifier'))
    assert run_image(p,None,image,model_resource=resource)[2]['output']['decision']=='OK'
    p.workflow.nodes[-2].data.confidence=.9
    assert run_image(p,None,image,model_resource=resource)[2]['output']['decision']=='UNKNOWN'
