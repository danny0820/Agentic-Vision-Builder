"""Adapter contract tests using controlled outputs; no trained-model accuracy claim."""
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from backend import supervised
from backend.vision import NotReady


class Tensor:
    def __init__(self,value):self.value=np.array(value)
    def cpu(self):return self
    def numpy(self):return self.value
    def item(self):return self.value.item()
    def __getitem__(self,index):return Tensor(self.value[index])


@pytest.mark.parametrize('kind,task',[('classifier','classify'),('detector','detect')])
def test_local_adapter_output_contract(kind,task,tmp_path,monkeypatch):
    if kind == 'classifier':
        from backend import efficientnet
        monkeypatch.setattr(efficientnet, 'load_adapter', lambda *args: None)
    path=tmp_path/'trusted-test.pt';path.touch()
    key='CLASSIFIER_MODEL_PATH' if kind=='classifier' else 'DETECTOR_MODEL_PATH'
    monkeypatch.setenv(key,str(path));monkeypatch.setattr(supervised,'MODELS',{})
    image=np.zeros((256,256,3),np.uint8);calls=[]
    class Model:
        def __init__(self,value):
            assert value==str(path);self.task=task
        def predict(self,**kwargs):
            assert kwargs['source'] is image
            assert kwargs['save'] is False and kwargs['imgsz']==256
            calls.append(kwargs)
            box=SimpleNamespace(xyxy=Tensor([[1,2,3,4]]),cls=Tensor(1),conf=Tensor(.9))
            return [SimpleNamespace(names={0:'OK',1:'scratch'},probs=SimpleNamespace(data=Tensor([.1,.9])),boxes=[box])]
    monkeypatch.setitem(sys.modules,'ultralytics',SimpleNamespace(YOLO=Model))
    result=supervised.predict(kind,image,256)
    if kind=='classifier':assert result['classes'][1]=={'name':'scratch','confidence':.9}
    else:assert result['detections'][0]=={'bbox':[1.,2.,3.,4.],'name':'scratch','confidence':.9}
    assert len(calls)==1


def test_wrong_model_task_rejected(tmp_path,monkeypatch):
    path=tmp_path/'trusted-test.pt';path.touch()
    monkeypatch.setenv('DETECTOR_MODEL_PATH',str(path));monkeypatch.setattr(supervised,'MODELS',{})
    monkeypatch.setitem(sys.modules,'ultralytics',SimpleNamespace(YOLO=lambda path:SimpleNamespace(task='classify')))
    with pytest.raises(NotReady,match='類型不符'):
        supervised.predict('detector',np.zeros((256,256,3),np.uint8),256)


@pytest.mark.parametrize('kind', ['classifier', 'detector'])
def test_missing_output_is_reported_as_not_ready(kind, monkeypatch):
    model = SimpleNamespace(predict=lambda **kwargs: [SimpleNamespace(probs=None, boxes=None)])
    monkeypatch.setattr(supervised, 'load_model', lambda kind: model)
    with pytest.raises(NotReady):
        supervised.predict(kind, np.zeros((224,224,3),np.uint8), 224)
