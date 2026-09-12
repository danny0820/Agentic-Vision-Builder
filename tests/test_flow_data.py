"""Workflow selection and training remain independent of removed annotation APIs."""
import io
import json
import zipfile

import cv2
import numpy as np
import pytest

from backend.flow_data import external_training_samples
from test_lifecycle import workspace, numerical_patchcore, api, good, wait_job, switch, add_samples


def test_batch_removal_clears_workspace_references_and_preserves_files(workspace):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'batch removal'}))['id']
    ids = add_samples(pid)
    project = switch(client, pid, 'patchcore', 'train', golden_id=ids[0])
    response = client.post(f'/api/projects/{pid}/images/remove-batch', json={'image_ids': ids})
    assert response.status_code == 200, response.text
    after = good(client.get(f'/api/projects/{pid}'))
    assert after['images'] == [] and after['golden_id'] is None
    for ws in [after, *after['workspaces'].values()]:
        assert all(not values for values in ws['image_sets'].values())
    assert after['revision'] == project['revision'] + 1
    assert all((api.project_dir(pid) / f'{iid}.png').is_file() for iid in ids)


def test_batch_removal_validates_entire_request_before_deleting(workspace):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'atomic removal'}))['id']
    ids = add_samples(pid)
    before = good(client.get(f'/api/projects/{pid}'))
    response = client.post(f'/api/projects/{pid}/images/remove-batch', json={'image_ids': [ids[0], 'missing']})
    assert response.status_code == 404
    assert good(client.get(f'/api/projects/{pid}')) == before


def test_annotation_routes_and_exports_are_removed(workspace):
    client,_ = workspace
    pid=good(client.post('/api/projects',json={'name':'plain images'}))['id']
    iid=api.add_image(pid,'input.png',np.zeros((32,32,3),np.uint8))
    assert client.put(f'/api/projects/{pid}/images/{iid}',json={'label':'OK'}).status_code==405
    assert client.get('/api/annotations').status_code==404
    assert client.get(f'/api/projects/{pid}/review-export').status_code==404
    document=good(client.get(f'/api/projects/{pid}'))
    assert 'annotation' not in document['images'][0]
    with zipfile.ZipFile(io.BytesIO(client.get(f'/api/projects/{pid}/export').content)) as archive:
        assert 'images.json' in archive.namelist()
        assert 'coco.json' not in archive.namelist()
        assert not any(name.startswith('yolo/') for name in archive.namelist())


def test_legacy_labels_do_not_control_build_calibration_or_version(numerical_patchcore):
    state=numerical_patchcore()
    assert state.training['status']=='completed'
    assert all(result['actual']=='unknown' for result in state.calibration['results'])
    assert all('annotation' not in source for source in state.training['sources'])
    before=good(state.client.get(f'/api/projects/{state.pid}'))
    with api.db() as connection:
        connection.execute('UPDATE images SET annotation=? WHERE project_id=?',
                           ('obsolete metadata is not parsed',state.pid))
    after=good(state.client.get(f'/api/projects/{state.pid}'))
    assert after==before
    assert good(state.client.get(f'/api/projects/{state.pid}/versions'))[0]['valid']
    job=wait_job(state.client,state.client.post(f'/api/projects/{state.pid}/run',json={'split':'test'}))
    assert job['status']=='completed' and all(not row.get('error') for row in job['results'])


def test_training_preview_follows_workflow_selection(workspace):
    client,_=workspace
    pid=good(client.post('/api/projects',json={'name':'selected flow images'}))['id']
    ids=add_samples(pid)
    project=switch(client,pid,'patchcore','train',image_sets={'train':[ids[1]],'calibration':[],'test':[]})
    target=next(node['id'] for node in project['workflow']['nodes'] if node['data']['kind']=='preprocess')
    job=wait_job(client,client.post(f'/api/projects/{pid}/run',json={'target_id':target,'all_images':True}))
    assert [source['id'] for source in job['sources']]==[ids[1]]
    project=switch(client,pid,'patchcore','train',image_sets={'train':[],'calibration':[],'test':[]})
    response=client.post(f'/api/projects/{pid}/run',json={'target_id':target})
    assert response.status_code==422 and '流程' in response.text and '標註' not in response.text


@pytest.mark.parametrize('method',['classifier','detector'])
def test_supervised_inputs_are_explicit_external_files(tmp_path,method):
    image=tmp_path/'input.png'
    cv2.imwrite(str(image),np.full((32,64,3),50,np.uint8))
    manifest=tmp_path/'training.json'
    target={'classification_label':'normal'} if method=='classifier' else {'boxes':[]}
    manifest.write_text(json.dumps({'samples':[{'image_path':'input.png','split':'train','target':target}]}),encoding='utf-8')
    samples=external_training_samples(str(manifest),method)
    assert len(samples)==1 and samples[0]['external_path']==str(image.resolve())
    assert samples[0]['target']==target and 'annotation' not in samples[0]
    manifest.write_text(json.dumps({'samples':[{'image_path':'input.png','split':'train'}]}),encoding='utf-8')
    with pytest.raises(ValueError,match='target'):
        external_training_samples(str(manifest),method)
