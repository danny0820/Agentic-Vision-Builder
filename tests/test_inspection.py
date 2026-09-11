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
os.environ.pop('DINO_MODEL_PATH',None)
os.environ.pop('OLLAMA_MODEL',None)
from backend.main import app, ROOT
from backend.contracts import Project, Rect, Node, NodeData, Edge, Workflow, template, validate_flow, fingerprint
from backend.vision import decision, run_image, DinoExtractor, NotReady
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


@pytest.mark.parametrize('method',['dinov3','pixel_compare','detector','classifier'])
def test_templates(method):
    flow=template(method,True);assert len(validate_flow(flow))==len(flow.nodes)
    assert any(n.data.kind=='threshold' for n in flow.nodes)==(method=='dinov3')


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


def test_missing_dino_never_falls_back():
    with pytest.raises(NotReady):DinoExtractor().load()


def test_full_calibration_test_and_invalidation(monkeypatch):
    # Deterministic score stub tests API plumbing, not pretrained DINO accuracy.
    from backend.vision import extractor
    monkeypatch.setattr(extractor,'compare',lambda a,b,size:np.abs(a.astype(np.float32)-b.astype(np.float32)).mean(axis=2)/255)
    p=new_demo();pid=p['id']
    p['workflow']=template('dinov3').model_dump()
    assert client.put('/api/projects/'+pid,json=p).status_code==200
    assert client.post(f'/api/projects/{pid}/run',json={'split':'test'}).status_code==422
    spot=client.post(f'/api/projects/{pid}/run',
                     json={'split':'test','image_ids':[p['images'][-1]['id']]})
    assert spot.status_code==200,spot.text
    assert wait_job(spot.json()['id'])['status']=='completed'
    job=run(pid);assert job['status']=='completed' and len(job['results'])==4
    body={'threshold':.12,'min_area':30}
    report=client.post(f'/api/jobs/{job["id"]}/evaluate',json=body)
    assert report.status_code==200,report.text
    assert report.json()['counts']=={'normal':2,'defect':2,'false_positive':0,'missed':0,'unknown':0,'unlabeled':0}
    cache=ROOT/pid/job['id']/f'{job["results"][0]["image_id"]}.npy';stamp=cache.stat().st_mtime_ns
    other=client.post(f'/api/jobs/{job["id"]}/evaluate',json={'threshold':.99,'min_area':30}).json()
    assert other['counts']['missed']==2 and cache.stat().st_mtime_ns==stamp
    r=client.post(f'/api/jobs/{job["id"]}/calibrate',json=body);assert r.status_code==200,r.text
    p=r.json();assert p['calibration']
    test=run(pid,'test');assert test['status']=='completed' and len(test['results'])==2
    assert client.post(f'/api/jobs/{test["id"]}/evaluate',json={'threshold':.3,'min_area':30}).status_code==422
    fresh=np.zeros((320,480,3),np.uint8)+91
    encoded=cv2.imencode('.png',fresh)[1].tobytes()
    uploaded=client.post(f'/api/projects/{pid}/images?split=test',
                         files={'file':('fresh-test.png',encoded,'image/png')})
    assert uploaded.status_code==200,uploaded.text
    fresh_id=uploaded.json()['id']
    after_upload=client.get('/api/projects/'+pid).json()
    fresh_asset=next(i for i in after_upload['images'] if i['id']==fresh_id)
    assert fresh_asset['annotation']['split']=='test' and fresh_asset['annotation']['label']=='unknown'
    assert after_upload['calibration']==p['calibration']
    selected=client.post(f'/api/projects/{pid}/run',json={'split':'test','image_ids':[fresh_id]})
    assert selected.status_code==200,selected.text
    selected_job=wait_job(selected.json()['id'])
    assert selected_job['status']=='completed' and selected_job['split']=='test'
    assert [r['image_id'] for r in selected_job['results']]==[fresh_id]
    p=client.get('/api/projects/'+pid).json();p['roi']={'x':.2,'y':.2,'w':.5,'h':.5}
    updated=client.put('/api/projects/'+pid,json=p);assert updated.status_code==200
    assert updated.json()['calibration'] is None
    assert client.post(f'/api/jobs/{job["id"]}/evaluate',json=body).status_code==409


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


def test_remove_other_image_preserves_golden_and_invalidates_calibration():
    from backend.main import db
    p=new_demo(); pid=p['id']; iid=p['images'][1]['id']
    with db() as c:
        body=json.loads(c.execute('SELECT body FROM projects WHERE id=?',(pid,)).fetchone()['body'])
        body['calibration']={'fingerprint':'previous-calibration'}
        c.execute('UPDATE projects SET body=? WHERE id=?',(json.dumps(body),pid))
    other=client.post('/api/projects',json={'name':'other'}).json()['id']
    assert client.delete(f'/api/projects/{other}/images/{iid}').status_code==404
    assert client.get(f'/api/projects/{pid}').json()['calibration'] is not None
    assert client.delete(f'/api/projects/{pid}/images/{iid}').status_code==200
    changed=client.get(f'/api/projects/{pid}').json()
    assert changed['golden_id']==p['golden_id']
    assert changed['calibration'] is None
    assert changed['revision']==p['revision']+1
    assert changed['workflow']==p['workflow']
    assert iid not in {image['id'] for image in changed['images']}


def test_agent_real_templates_and_unavailable_models():
    p=new_demo();pid=p['id']
    r=client.post(f'/api/projects/{pid}/plan',json={'prompt':'分類整體 OK NG','method':'auto'}).json()
    assert r['mode']=='rules' and any(n['data']['kind']=='classifier' for n in r['workflow']['nodes'])
    r=client.post(f'/api/projects/{pid}/plan',json={'prompt':'表面會偏移','method':'dinov3'}).json()
    assert any(n['data']['kind']=='align' for n in r['workflow']['nodes'])
    p['workflow']=template('dinov3').model_dump();client.put('/api/projects/'+pid,json=p)
    job=run(pid);assert job['status']=='failed' and 'DINOv3' in job['error'] and not job['results']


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
    p['golden_id']=None;p['workflow']=template('dinov3').model_dump()
    p['workflow']['edges'].pop()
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


def test_partial_missing_model_preserves_upstream(monkeypatch):
    monkeypatch.delenv('CLASSIFIER_MODEL_PATH',raising=False)
    p=new_demo();pid=p['id'];p['golden_id']=None;p['workflow']=template('classifier').model_dump()
    client.put('/api/projects/'+pid,json=p)
    r=client.post(f'/api/projects/{pid}/run',json={'target_id':'n3','image_id':p['images'][1]['id']})
    assert r.status_code==200,r.text
    job=wait_job(r.json()['id'])
    assert job['status']=='failed'
    assert [o['kind'] for o in job['node_outputs']]==['input','crop','preprocess']
    assert client.get(job['node_outputs'][-1]['url']).status_code==200


@pytest.mark.parametrize('target,kinds', [('n1',['input','crop']), ('n2',['input','crop','preprocess'])])
def test_dataset_node_run_replays_connected_ancestors_with_shared_roi(target,kinds):
    p=new_demo();pid=p['id']
    p['workflow']=template('classifier').model_dump()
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


def test_dataset_node_run_reference_and_request_validation():
    p=new_demo();pid=p['id'];p['workflow']=template('dinov3').model_dump()
    assert client.put('/api/projects/'+pid,json=p).status_code==200
    for body in ({'all_images':True}, {'all_images':True,'target_id':'n1','image_id':p['golden_id']},
                 {'target_id':'n1','image_id':p['golden_id']}):
        assert client.post(f'/api/projects/{pid}/run',json=body).status_code==422
    r=client.post(f'/api/projects/{pid}/run',json={'target_id':'reference','all_images':True})
    assert r.status_code==200,r.text
    job=wait_job(r.json()['id'])
    assert job['status']=='completed' and job['total']==1
    assert [o['kind'] for o in job['node_outputs']]==['reference']
    assert job['results'][0]['image_id']==p['golden_id']


def test_partial_validates_only_ancestors():
    flow=template('dinov3');flow.edges[-1].target='missing'
    assert len(validate_flow(flow,target_id='n1'))==2
    with pytest.raises(ValueError):validate_flow(flow)
    with pytest.raises(ValueError):validate_flow(flow,target_id='absent')
    flow.edges.append(Edge(id='cycle',source='n1',target='n0'))
    with pytest.raises(ValueError,match='循環'):validate_flow(flow,target_id='n1')


def test_supervised_decisions_and_original_coordinates(monkeypatch):
    from backend import supervised
    image=np.zeros((100,200,3),np.uint8)
    monkeypatch.setattr(supervised,'predict',lambda *args:{'detections':[
        {'bbox':[0.,0.,128.,128.],'name':'scratch','confidence':.9},
        {'bbox':[1.,1.,10.,10.],'name':'dust','confidence':.1}]})
    p=Project(workflow=template('detector'),roi=Rect(x=.25,y=.2,w=.5,h=.6))
    _,_,meta=run_image(p,None,image)
    assert meta['output']['decision']=='NG' and meta['output']['count']==1
    assert meta['output']['detections'][0]['original_bbox']==[50.,20.,100.,50.]
    p.workflow.nodes[-2].data.expected_count=1
    assert run_image(p,None,image)[2]['output']['decision']=='OK'
    monkeypatch.setattr(supervised,'predict',lambda *args:{'classes':[{'name':'OK','confidence':.8},{'name':'NG','confidence':.2}]})
    p=Project(workflow=template('classifier'))
    assert run_image(p,None,image)[2]['output']['decision']=='OK'
    p.workflow.nodes[-2].data.confidence=.9
    assert run_image(p,None,image)[2]['output']['decision']=='UNKNOWN'


def test_non_dino_has_no_calibration_gate(monkeypatch):
    from backend import supervised
    monkeypatch.setattr(supervised,'predict',lambda *args:{'classes':[{'name':'OK','confidence':.9},{'name':'NG','confidence':.1}]})
    p=new_demo();pid=p['id'];p['golden_id']=None;p['workflow']=template('classifier').model_dump()
    client.put('/api/projects/'+pid,json=p)
    job=run(pid,'test');assert job['status']=='completed'
    assert all(r['decision']=='OK' for r in job['results'])
    body={'threshold':.99,'min_area':30}
    assert client.post(f'/api/jobs/{job["id"]}/evaluate',json=body).status_code==200
    assert client.post(f'/api/jobs/{job["id"]}/calibrate',json=body).status_code==422
    assert client.get(f'/api/jobs/{job["id"]}/preview/{job["results"][0]["image_id"]}?threshold=.1&min_area=1').status_code==422


def test_selected_threshold_tuning_area_score_and_test_leakage(monkeypatch):
    from backend.vision import extractor
    def scores(reference,image,size):
        value=np.zeros(image.shape[:2],np.float32)
        value[0,0]=.9  # A hot pixel must not dominate an area-filtered image score.
        value[10:14,10:14]=.4
        return value
    monkeypatch.setattr(extractor,'compare',scores)
    p=new_demo();pid=p['id']
    p['workflow']=template('dinov3').model_dump()
    assert client.put('/api/projects/'+pid,json=p).status_code==200
    image=next(i for i in p['images'] if i['annotation']['split']=='test')
    request=client.post(f'/api/projects/{pid}/run',json={'image_ids':[image['id']]})
    assert request.status_code==200,request.text
    job=wait_job(request.json()['id']);assert job['status']=='completed' and job['split']=='tuning'
    jid=job['id']
    response=client.get(f'/api/jobs/{jid}/tuning-scores?min_area=4')
    assert response.status_code==200,response.text
    point=response.json()['results'][0]
    assert point['max_score']==pytest.approx(.9)
    assert point['anomaly_score']==pytest.approx(.4,abs=1e-6)
    for t,expected in [(.39,'NG'),(.41,'OK')]:
        r=client.post(f'/api/jobs/{jid}/evaluate',json={'threshold':t,'min_area':4})
        assert r.status_code==200 and r.json()['results'][0]['decision']==expected
    assert client.get(f'/api/jobs/{jid}/tuning-scores?min_area=17').json()['results'][0]['anomaly_score']==0
    assert client.post(f'/api/jobs/{jid}/calibrate',json={'threshold':.41,'min_area':4}).status_code==200
    r=client.post(f'/api/projects/{pid}/run',json={'split':'test'})
    assert r.status_code==422 and '調整' in r.text
    other=next(i for i in p['images'] if i['annotation']['split']=='calibration')
    second=client.post(f'/api/projects/{pid}/run',json={'image_ids':[other['id']]})
    second_job=wait_job(second.json()['id'])
    assert client.post(f'/api/jobs/{second_job["id"]}/calibrate',json={'threshold':.41,'min_area':4}).status_code==200
    assert client.post(f'/api/projects/{pid}/run',json={'split':'test'}).status_code==422
    current=client.get('/api/projects/'+pid).json();current['roi']={'x':0,'y':0,'w':.5,'h':.5}
    client.put('/api/projects/'+pid,json=current)
    assert client.get(f'/api/jobs/{jid}/tuning-scores?min_area=4').status_code==409


def test_selected_tuning_rejects_invalid_selection():
    p=new_demo();pid=p['id'];p['workflow']=template('dinov3').model_dump()
    client.put('/api/projects/'+pid,json=p)
    iid=next(i['id'] for i in p['images'] if i['id']!=p['golden_id'])
    for body in ({'image_ids':[]},{'image_ids':[iid,iid]},{'image_ids':['missing']},
                 {'image_ids':[p['golden_id']]},{'image_ids':[iid],'target_id':'n2'}):
        assert client.post(f'/api/projects/{pid}/run',json=body).status_code==422
