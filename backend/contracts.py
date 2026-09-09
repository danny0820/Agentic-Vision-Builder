"""Validated contracts shared by manual editing and the bounded planner."""
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator
import hashlib
import json


class Rect(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)

    @model_validator(mode='after')
    def bounds(self):
        if self.x + self.w > 1.000001 or self.y + self.h > 1.000001:
            raise ValueError('區域不可超出影像')
        return self


class Box(Rect):
    label: str = Field(min_length=1, max_length=80)

    @model_validator(mode='after')
    def clean_label(self):
        self.label = self.label.strip()
        if not self.label:
            raise ValueError('標註類別不可空白')
        return self


class NodeData(BaseModel):
    kind: Literal['input', 'reference', 'align', 'crop', 'preprocess', 'dinov3', 'pixel_compare', 'threshold', 'result', 'detector', 'classifier', 'detection_filter', 'detection_decision', 'classification_decision']
    label: str = ''
    size: int = Field(default=256, ge=64, le=768)
    match_threshold: float = Field(default=.7, ge=0, le=1)
    confidence: float = Field(default=.25, ge=0, le=1)
    class_names: list[str] = Field(default_factory=list,max_length=100)
    normal_classes: list[str] = Field(default_factory=lambda:['OK','normal'],max_length=100)
    expected_count: int = Field(default=-1,ge=-1,le=10000)
    decision_enabled: bool = True


class Node(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    type: Literal['inspection'] = 'inspection'
    position: dict[str, float] = Field(default_factory=lambda: {'x': 0, 'y': 0})
    data: NodeData


class Edge(BaseModel):
    id: str
    source: str
    target: str
    sourceHandle: str | None = None
    targetHandle: str | None = None


class Workflow(BaseModel):
    nodes: list[Node] = Field(default_factory=list, max_length=40)
    edges: list[Edge] = Field(default_factory=list, max_length=80)


class Project(BaseModel):
    name: str = Field(default='我的檢測專案', min_length=1, max_length=100)
    golden_id: str | None = None
    roi: Rect = Field(default_factory=lambda: Rect(x=0, y=0, w=1, h=1))
    template_roi: Rect | None = None
    threshold: float = Field(default=.1, ge=0, le=1)
    min_area: int = Field(default=30, ge=1, le=10000000)
    workflow: Workflow = Field(default_factory=Workflow)
    revision: int = 0
    calibration: dict | None = None


class Annotation(BaseModel):
    label: Literal['OK', 'NG', 'unknown'] = 'unknown'
    split: Literal['reference', 'train', 'calibration', 'test'] = 'calibration'
    group: str = Field(default='', max_length=100)
    boxes: list[Box] = Field(default_factory=list, max_length=500)


LABELS = {'input':'影像輸入', 'reference':'正常參考圖', 'align':'模板定位（平移）', 'crop':'ROI 裁切',
          'dinov3':'DINOv3 異常比對', 'pixel_compare':'像素差異（非 AI）',
          'threshold':'DINOv3 異常門檻', 'result':'結果顯示', 'detector':'物件偵測模型',
          'classifier':'分類模型', 'preprocess':'模型前處理', 'detection_filter':'偵測信心／類別篩選',
          'detection_decision':'瑕疵／數量判定', 'classification_decision':'分類品質判定'}


def template(method='dinov3', align=False):
    kinds = ['input'] + (['align'] if align else []) + ['crop']
    if method in ('detector','classifier'):kinds+=['preprocess']
    kinds += [method]
    if method=='dinov3':kinds+=['threshold']
    elif method=='detector':kinds+=['detection_filter','detection_decision']
    elif method=='classifier':kinds+=['classification_decision']
    kinds += ['result']
    flow = Workflow(nodes=[Node(id=f'n{i}', position={'x':60+i*310, 'y':260},
                               data=NodeData(kind=k, label=LABELS[k])) for i,k in enumerate(kinds)],
                    edges=[Edge(id=f'e{i}', source=f'n{i}', target=f'n{i+1}') for i in range(len(kinds)-1)])
    if method == 'dinov3':
        model = next(n for n in flow.nodes if n.data.kind == 'dinov3')
        flow.nodes.append(Node(id='reference', position={'x':model.position['x']-310, 'y':40},
                               data=NodeData(kind='reference', label=LABELS['reference'])))
        flow.edges.append(Edge(id='reference-model', source='reference', target=model.id, targetHandle='reference'))
    return flow


def validate_flow(flow: Workflow, executable=False, target_id=None):
    """One query chain plus an optional, typed Golden source for DINOv3."""
    nodes = {n.id:n for n in flow.nodes}
    if not nodes or len(nodes) != len(flow.nodes):
        raise ValueError('流程必須有節點，且節點 ID 不可重複')
    if any(e.targetHandle == 'reference' and
           (e.source not in nodes or nodes[e.source].data.kind != 'reference')
           for e in flow.edges):
        raise ValueError('正常參考輸入只能連接正常參考圖來源')
    references = [n for n in flow.nodes if n.data.kind == 'reference']
    if references:
        if len(references) != 1:
            raise ValueError('目前 DINOv3 比對使用一張正常參考圖')
        ref = references[0]
        if any(e.target == ref.id for e in flow.edges):
            raise ValueError('正常參考圖是來源節點，不接受上游輸入')
        links = [e for e in flow.edges if e.source == ref.id]
        if target_id == ref.id:
            return [ref]
        # An unfinished reference branch must not block an earlier query preview.
        query = Workflow(nodes=[n for n in flow.nodes if n.id != ref.id],
                         edges=[e for e in flow.edges if e.source != ref.id])
        order = validate_flow(query, executable, target_id)
        uses_dino = any(n.data.kind == 'dinov3' for n in order)
        if target_id is None or uses_dino:
            if len(links) != 1 or links[0].target not in nodes or nodes[links[0].target].data.kind != 'dinov3' or links[0].targetHandle not in (None, 'reference'):
                raise ValueError('正常參考圖必須連接至 DINOv3 異常比對節點')
        if uses_dino:
            index = next(i for i,n in enumerate(order) if n.data.kind == 'dinov3')
            order.insert(index, ref)
        return order
    if target_id is not None:
        if target_id not in nodes:raise ValueError('找不到指定執行節點')
        ancestors=set();current=target_id
        while True:
            if current in ancestors:raise ValueError('上游流程存在循環')
            if current not in nodes:raise ValueError('上游節點不存在')
            ancestors.add(current)
            parents=[e.source for e in flow.edges if e.target==current]
            if len(parents)>1:raise ValueError('上游節點只能有一個輸入')
            if not parents:break
            current=parents[0]
        nodes={k:v for k,v in nodes.items() if k in ancestors}
        flow=Workflow(nodes=list(nodes.values()),edges=[e for e in flow.edges if e.source in ancestors and e.target in ancestors])
    incoming = {i:[] for i in nodes}; outgoing = {i:[] for i in nodes}
    pairs = set()
    for e in flow.edges:
        if e.source not in nodes or e.target not in nodes:
            raise ValueError('連線指向不存在的節點')
        if (e.source,e.target) in pairs:
            raise ValueError('連線重複')
        pairs.add((e.source,e.target)); incoming[e.target].append(e.source); outgoing[e.source].append(e.target)
    if any(len(v)>1 for v in [*incoming.values(), *outgoing.values()]):
        raise ValueError('MVP 每個節點限一個輸入與輸出，尚不支援分支')
    roots=[i for i in nodes if not incoming[i]]
    if len(roots)!=1:
        raise ValueError('流程不可循環或有未連接節點，必須只有一個影像入口')
    order=[]; current=roots[0]
    while current not in order:
        order.append(current)
        if not outgoing[current]: break
        current=outgoing[current][0]
    if len(order)!=len(nodes) or outgoing[order[-1]]:
        raise ValueError('流程不可循環或有未連接節點')
    kinds=[nodes[i].data.kind for i in order]
    if kinds[0]!='input' or (target_id is None and kinds[-1]!='result'):
        raise ValueError('流程必須由影像輸入開始，以結果顯示結束')
    expected=['input']+(['align'] if 'align' in kinds else [])+(['crop'] if 'crop' in kinds else [])
    candidates=[]
    for method in ('dinov3','pixel_compare','detector','classifier'):
        suffix={'dinov3':['dinov3','threshold','result'], 'pixel_compare':['pixel_compare','result'],
                'detector':['preprocess','detector','detection_filter','detection_decision','result'],
                'classifier':['preprocess','classifier','classification_decision','result']}[method]
        candidates.append(expected+suffix)
    if not any(kinds==candidate[:len(kinds)] if target_id is not None else kinds==candidate for candidate in candidates):
        raise ValueError('節點型態或順序錯誤。DINOv3 才能接異常門檻；偵測與分類需接各自前處理與判定節點')
    if any(n.data.size%16 for n in nodes.values() if n.data.kind=='dinov3'):
        raise ValueError('DINOv3 輸入尺寸需為 16 的倍數')
    return [nodes[i] for i in order]


def fingerprint(project: Project, model_signature='', target_id=None):
    # Positions and threshold do not affect cached raw difference maps.
    order=validate_flow(project.workflow,target_id=target_id)
    config={'golden':project.golden_id, 'roi':project.roi.model_dump(),
            'template':project.template_roi.model_dump() if project.template_roi else None,
            'nodes':[{'id':n.id,**n.data.model_dump(exclude={'label'})} for n in order], 'model':model_signature, 'score_version':2}
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
