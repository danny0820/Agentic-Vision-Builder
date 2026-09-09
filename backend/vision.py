"""Real image operations. No automatic fallback from DINOv3 to pixel comparison."""
from pathlib import Path
import os
import time
import hashlib
import cv2
import numpy as np
from .contracts import Project, Rect, validate_flow


class NotReady(ValueError): pass


def bounds(rect: Rect, image):
    h,w=image.shape[:2]
    x=int(rect.x*w); y=int(rect.y*h)
    x2=min(w,round((rect.x+rect.w)*w)); y2=min(h,round((rect.y+rect.h)*h))
    if x2-x<2 or y2-y<2: raise ValueError('區域太小，至少需要 2×2 像素')
    return x,y,x2,y2


def crop(image, rect):
    x,y,x2,y2=bounds(rect,image)
    return image[y:y2,x:x2].copy(), (x,y)


def decision(score, threshold, min_area):
    if not np.isfinite(score).all(): raise ValueError('差異圖包含無效數值')
    candidate=(score>threshold).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(candidate,8)
    mask=np.zeros_like(candidate); regions=[]
    for i in range(1,n):
        x,y,w,h,area=map(int,stats[i])
        if area>=min_area:
            mask[labels==i]=1
            regions.append({'x':x,'y':y,'w':w,'h':h,'area':area})
    return {'decision':'NG' if regions else 'OK','max_score':float(score.max()),
            'anomaly_pixels':int(mask.sum()),'regions':regions}, mask


class DinoExtractor:
    def __init__(self):
        self.model=None; self.key=None; self.features={}

    def status(self):
        location=os.getenv('DINO_MODEL_PATH','')
        root=Path(location) if location else None
        configured=bool(root and (root/'config.json').is_file()
                        and (root/'preprocessor_config.json').is_file()
                        and ((root/'model.safetensors').is_file()
                             or (root/'model.safetensors.index.json').is_file()))
        loaded=configured and self.model is not None and self.key==self.signature()
        return {'configured':configured, 'loaded':loaded,
                'message':'已載入本機 DINOv3' if loaded else
                ('模型檔案已設定；請驗證權重' if configured else
                 'DINOv3 權重未完整安裝：需官方存取授權，登入 Hugging Face 後執行 python scripts/setup_models.py --dino')}

    def signature(self):
        root=Path(os.getenv('DINO_MODEL_PATH','/__unconfigured__'))
        files=[]
        if root.is_dir():
            for p in sorted(root.iterdir()):
                if p.is_file(): files.append((p.name,p.stat().st_size,p.stat().st_mtime_ns))
        return hashlib.sha256(repr((str(root),files)).encode()).hexdigest()

    def load(self):
        path=os.getenv('DINO_MODEL_PATH','')
        if not path or not Path(path).is_dir():
            raise NotReady('DINOv3 尚未就緒：請安裝模型依賴並設定 DINO_MODEL_PATH。未使用替代演算法。')
        try:
            import torch
            from transformers import AutoModel, AutoImageProcessor
        except ImportError as e:
            raise NotReady('請先安裝 requirements-model.txt 中的 PyTorch 與 Transformers') from e
        key=self.signature()
        if self.key==key and self.model is not None: return
        try:
            self.processor=AutoImageProcessor.from_pretrained(path,local_files_only=True)
            model=AutoModel.from_pretrained(path,local_files_only=True,trust_remote_code=False)
            if model.config.model_type!='dinov3_vit':
                raise ValueError('本版僅支援 DINOv3 ViT 權重')
            self.device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
            self.model=model.eval().to(self.device); self.key=key; self.features={}
        except Exception as e:
            self.model=None; self.key=None
            raise NotReady('無法載入本機 DINOv3，請確認完整權重與版本：'+str(e)[:250]) from e

    def extract(self, image, size):
        self.load()
        import torch
        # Explicit square resize; no hidden center crop. Same operation for Golden and query.
        rgb=cv2.cvtColor(cv2.resize(image,(size,size)),cv2.COLOR_BGR2RGB)
        inputs=self.processor(images=rgb,return_tensors='pt',do_resize=False,do_center_crop=False).to(self.device)
        with torch.inference_mode():
            hidden=self.model(**inputs).last_hidden_state
        patch=self.model.config.patch_size
        registers=self.model.config.num_register_tokens
        tokens=hidden[:,1+registers:,:]
        grid=size//patch
        if tokens.shape[1]!=grid*grid: raise ValueError('DINOv3 空間特徵數目與影像網格不符')
        result=torch.nn.functional.normalize(tokens,dim=-1).float().cpu().numpy()[0].reshape(grid,grid,-1)
        return result

    def compare(self, golden, image, size):
        self.load()
        key=hashlib.sha256(golden.tobytes()+str((size,self.key,golden.shape)).encode()).hexdigest()
        if key not in self.features:
            if len(self.features)>8: self.features.clear()
            cache=Path(os.getenv('INSPECTFLOW_DATA',Path(__file__).resolve().parents[1]/'data'))/'features'
            cache.mkdir(parents=True,exist_ok=True)
            file=cache/f'{key}.npy'
            if file.exists(): self.features[key]=np.load(file,allow_pickle=False)
            else:
                self.features[key]=self.extract(golden,size)
                np.save(file,self.features[key],allow_pickle=False)
        features=self.extract(image,size)
        cosine=np.sum(features*self.features[key],axis=-1)
        score=np.clip((1-cosine)/2,0,1)
        return cv2.resize(score,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_LINEAR)


extractor=DinoExtractor()


def run_image(project: Project, golden, image, target_id=None, on_node=None):
    """Execute only the selected upstream chain. Capture exact node values, not final-result aliases."""
    order=validate_flow(project.workflow,executable=True,target_id=target_id)
    reference=golden.copy() if golden is not None else None
    current=image.copy(); score=None; value={}; overlay=current.copy()
    offset=(0,0); shift=(0,0); scale=(1.,1.); traces=[]
    for node in order:
        start=time.perf_counter(); kind=node.data.kind; extra={}; output_type='image'
        if kind == 'reference':
            if golden is None:
                raise ValueError('請先在正常參考圖節點選取 Golden')
            preview = golden.copy()
            if any(n.data.kind == 'crop' for n in project.workflow.nodes):
                preview, _ = crop(preview, project.roi)
            trace = {'id':node.id, 'kind':kind, 'ms':round((time.perf_counter()-start)*1000,2),
                     'shape':list(preview.shape[:2]), 'output_type':'reference_image',
                     'payload':{'golden_id':project.golden_id, 'role':'normal_reference',
                                'preparation':'與待測影像使用相同 ROI、DINOv3 尺寸與正規化'}}
            traces.append(trace)
            if on_node:on_node(node, preview, trace)
            if target_id == node.id:
                return None, preview, {'offset':[0,0], 'scale':[1,1], 'traces':traces,
                                      'output':trace['payload'], 'overlay_image':preview}
            continue
        if kind in ('align','dinov3','pixel_compare'):
            if reference is None:raise ValueError('此步驟需要先設定正常 Golden')
            if image.shape!=golden.shape:raise ValueError('待測圖與 Golden 尺寸不同，請使用相同取像解析度')
        if kind=='align':
            if project.template_roi is None:raise ValueError('請先框選定位模板區域')
            tpl,(tx,ty)=crop(reference,project.template_roi)
            gray=cv2.cvtColor(tpl,cv2.COLOR_BGR2GRAY)
            if gray.std()<2:raise ValueError('定位模板紋理不足，請選擇有邊緣或形狀的區域')
            scores=cv2.matchTemplate(cv2.cvtColor(current,cv2.COLOR_BGR2GRAY),gray,cv2.TM_CCOEFF_NORMED)
            _,match,_,loc=cv2.minMaxLoc(scores)
            if match<node.data.match_threshold:raise ValueError(f'定位失敗：{match:.3f} 低於定位門檻')
            dx,dy=loc[0]-tx,loc[1]-ty;shift=(dx,dy)
            target=project.roi if any(n.data.kind=='crop' for n in project.workflow.nodes) else Rect(x=0,y=0,w=1,h=1)
            x,y,x2,y2=bounds(target,reference)
            if x+dx<0 or y+dy<0 or x2+dx>image.shape[1] or y2+dy>image.shape[0]:
                raise ValueError('對齊後檢查區超出影像，請重新取像或縮小 ROI')
            current=cv2.warpAffine(current,np.float32([[1,0,-dx],[0,1,-dy]]),(image.shape[1],image.shape[0]))
            extra={'match_score':match,'translation':[dx,dy]}
        elif kind=='crop':
            current,offset=crop(current,project.roi)
            if reference is not None:reference,_=crop(reference,project.roi)
        elif kind=='preprocess':
            h,w=current.shape[:2];size=node.data.size
            scale=(w/size,h/size)
            current=cv2.resize(current,(size,size))
            extra={'resize':'full_roi_square','normalization':'model adapter','original_roi_size':[w,h]}
        elif kind=='dinov3':
            score=extractor.compare(reference,current,node.data.size)
            value={'max_score':float(score.max()),'score_range':[0,1]}
            output_type='score_map'
        elif kind=='pixel_compare':
            score=np.abs(reference.astype(np.float32)-current.astype(np.float32)).mean(axis=2)/255
            value={'max_score':float(score.max()),'decision':'UNSCORED','note':'非 AI 差異圖，不作 OK／NG 校準'}
            output_type='score_map'
        elif kind=='threshold':
            value,_,_=render(score,current,project.threshold,project.min_area)
            output_type='decision'
        elif kind in ('detector','classifier'):
            from .supervised import predict
            value=predict(kind,current,current.shape[1])
            if kind=='detector':
                for item in value['detections']:
                    x,y,x2,y2=item['bbox']
                    item['original_bbox']=[x*scale[0]+offset[0]+shift[0],y*scale[1]+offset[1]+shift[1],
                        x2*scale[0]+offset[0]+shift[0],y2*scale[1]+offset[1]+shift[1]]
            output_type='detections' if kind=='detector' else 'classification'
        elif kind=='detection_filter':
            value={'detections':[d for d in value['detections'] if d['confidence']>=node.data.confidence
                and (not node.data.class_names or d['name'] in node.data.class_names)]}
            output_type='detections'
        elif kind=='detection_decision':
            count=len(value['detections']);expected=node.data.expected_count
            value={**value,'count':count,'decision':('NG' if count else 'OK') if expected<0 else ('OK' if count==expected else 'NG'),
                'rule':'any_selected_defect' if expected<0 else f'expected_count={expected}'}
            if not node.data.decision_enabled:
                value.update(decision='UNSCORED',rule='recognition_only',note='僅顯示辨識結果，尚未啟用品質判定')
            output_type='decision'
        elif kind=='classification_decision':
            if node.data.decision_enabled and not node.data.normal_classes:raise ValueError('請設定至少一個合格類別名稱')
            names={c['name'] for c in value['classes']}
            if node.data.decision_enabled and not set(node.data.normal_classes).intersection(names):raise ValueError('合格類別名稱與模型類別不符，請先查看分類節點輸出')
            top=max(value['classes'],key=lambda c:c['confidence'])
            value={**value,'predicted_class':top['name'],'confidence':top['confidence'],
                'decision':'UNKNOWN' if top['confidence']<node.data.confidence else ('OK' if top['name'] in node.data.normal_classes else 'NG')}
            if not node.data.decision_enabled:
                value.update(decision='UNSCORED',note='僅顯示辨識結果，尚未啟用品質判定')
            output_type='decision'
        elif kind=='result':output_type='decision'
        overlay=current.copy()
        if score is not None:
            if kind in ('threshold','result') and any(n.data.kind=='threshold' for n in order):
                _,overlay,_=render(score,current,project.threshold,project.min_area)
            else:overlay=cv2.applyColorMap((np.clip(score,0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO)
        if 'detections' in value:
            for item in value['detections']:
                x,y,x2,y2=map(int,item['bbox']);cv2.rectangle(overlay,(x,y),(x2,y2),(0,190,255),2)
                cv2.putText(overlay,f"{item['name']} {item['confidence']:.2f}",(x,max(15,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,220,255),1)
        extra={**extra,**(value if output_type!='image' else {})}
        trace={'id':node.id,'kind':kind,'ms':round((time.perf_counter()-start)*1000,2),
            'shape':list(current.shape[:2]),'output_type':output_type,'payload':extra,**extra}
        traces.append(trace)
        if on_node:on_node(node,overlay,trace)
    return score,current,{'offset':[offset[0]+shift[0],offset[1]+shift[1]],'scale':list(scale),
                         'traces':traces,'output':value,'overlay_image':overlay}


def render(score, image, threshold, area):
    result,mask=decision(score,threshold,area)
    heat=cv2.applyColorMap((np.clip(score,0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO)
    overlay=cv2.addWeighted(image,.6,heat,.4,0)
    for r in result['regions']:
        cv2.rectangle(overlay,(r['x'],r['y']),(r['x']+r['w'],r['y']+r['h']),(0,70,255),2)
    return result,overlay,heat
