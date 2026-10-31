"""Local image geometry and inference from frozen inspection resources."""
import time
import cv2
import numpy as np
from .contracts import IMAGE_PROCESSING_KINDS, Project, Rect, validate_flow
from .overlay_text import put_text


class NotReady(ValueError):
    pass


def bounds(rect: Rect, image):
    h, w = image.shape[:2]
    x, y = int(rect.x*w), int(rect.y*h)
    x2, y2 = min(w, round((rect.x+rect.w)*w)), min(h, round((rect.y+rect.h)*h))
    if x2-x < 2 or y2-y < 2:
        raise ValueError('區域太小，至少需要 2×2 像素')
    return x, y, x2, y2


def crop(image, rect):
    x, y, x2, y2 = bounds(rect, image)
    return image[y:y2, x:x2].copy(), (x, y)


def align_image(project, image, golden, threshold):
    if golden is None or project.template_roi is None:
        raise ValueError('請選取定位基準圖並框選定位模板')
    if image.shape != golden.shape:
        raise ValueError('待測圖與定位基準尺寸不同，請使用相同取像解析度')
    tpl, (tx, ty) = crop(golden, project.template_roi)
    gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
    if gray.std() < 2:
        raise ValueError('定位模板紋理不足，請選擇有邊緣或形狀的區域')
    scores = cv2.matchTemplate(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), gray, cv2.TM_CCOEFF_NORMED)
    _, match, _, loc = cv2.minMaxLoc(scores)
    if not np.isfinite(match) or match < threshold:
        raise ValueError(f'定位失敗：{match:.3f} 低於定位門檻')
    dx, dy = loc[0]-tx, loc[1]-ty
    target = project.roi if any(n.data.kind == 'crop' for n in project.workflow.nodes) else Rect(x=0,y=0,w=1,h=1)
    x, y, x2, y2 = bounds(target, golden)
    if x+dx < 0 or y+dy < 0 or x2+dx > image.shape[1] or y2+dy > image.shape[0]:
        raise ValueError('對齊後檢查區超出影像，請重新取像或縮小 ROI')
    result = cv2.warpAffine(image, np.float32([[1,0,-dx],[0,1,-dy]]), (image.shape[1],image.shape[0]))
    return result, (dx, dy), float(match)


def process_image(image, data):
    """Photometric operations shared by training, previews and frozen inference."""
    if data.kind == 'image_adjust':
        # Saturate signed values; convertScaleAbs would turn negative pixels bright.
        return cv2.addWeighted(image, data.contrast, image, 0, data.brightness)
    if data.kind == 'denoise':
        return cv2.GaussianBlur(image, (data.blur_kernel, data.blur_kernel), 0)
    if data.kind == 'grayscale':
        return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if data.kind == 'clahe':
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        equalizer = cv2.createCLAHE(clipLimit=data.clip_limit,
                                    tileGridSize=(data.tile_grid_size, data.tile_grid_size))
        lab[:, :, 0] = equalizer.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    raise ValueError('不支援此影像處理節點')


def detector_roi(project, image):
    """Pixel bounds of a detector recipe's ROI on ``image`` (aligned frame), or None.

    Object detectors always see the full frame; the ROI only selects which
    detections are kept and shown (boxes lying entirely inside it).
    """
    if not any(node.data.kind == 'crop' for node in project.workflow.nodes):
        return None
    return list(bounds(project.roi, image))


def inside(box, region):
    return (region is None or (box[0] >= region[0] and box[1] >= region[1]
                               and box[2] <= region[2] and box[3] <= region[3]))


def prepare_image(project, image, golden=None, on_node=None, on_node_start=None, *, full_frame=False):
    """Same native-resolution ROI recipe for training and inference.

    ``full_frame`` (object detectors) keeps the whole image at the ROI node; the
    caller filters detections with ``detector_roi`` instead of cropping.
    """
    if image is None:
        raise ValueError('無法讀取圖片')
    current = image.copy()
    shift, offset = (0, 0), (0, 0)
    for node in validate_flow(project.workflow):
        if node.data.kind not in IMAGE_PROCESSING_KINDS | {'input','train_input','align','crop','preprocess'}:
            continue
        if on_node_start:
            on_node_start(node)
        start = time.perf_counter()
        extra = {}
        if node.data.kind == 'align':
            current, shift, match = align_image(project, current, golden, node.data.match_threshold)
            extra = {'match_score':match,'translation':list(shift)}
        if node.data.kind == 'crop' and full_frame:
            extra = {'roi_filter': list(bounds(project.roi, current))}
        elif node.data.kind == 'crop':
            current, offset = crop(current, project.roi)
        if node.data.kind in IMAGE_PROCESSING_KINDS:
            current = process_image(current, node.data)
        preview = current
        if node.data.kind == 'preprocess':
            preview = cv2.resize(current,(node.data.size,node.data.size))
            extra = {'resize':'full_roi_square','original_roi_size':[current.shape[1],current.shape[0]]}
        if on_node:
            on_node(node,preview,{'id':node.id,'kind':node.data.kind,'ms':round((time.perf_counter()-start)*1000,2),
                                 'shape':list(preview.shape[:2]),'output_type':'image','payload':extra})
    return current, (offset[0]+shift[0], offset[1]+shift[1])


def decision(score, threshold, min_area):
    if not np.isfinite(score).all():
        raise ValueError('差異圖包含無效數值')
    candidate = (score > threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    mask = np.zeros_like(candidate)
    regions = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if area >= min_area:
            mask[labels == i] = 1
            regions.append({'x':x, 'y':y, 'w':w, 'h':h, 'area':area})
    return {'decision':'NG' if regions else 'OK', 'max_score':float(score.max()),
            'anomaly_pixels':int(mask.sum()), 'regions':regions}, mask


def render(score, image, threshold, area, image_score=None, image_threshold=None, heat_max=1., *, draw_regions=False):
    result, _ = decision(score, threshold, area)
    if image_score is not None:
        result.update(image_score=float(image_score), decision='NG' if image_score > image_threshold else 'OK')
    heat = cv2.applyColorMap((np.clip(score/max(float(heat_max),1e-12),0,1)*255).astype(np.uint8), cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(image, .6, heat, .4, 0)
    for r in result['regions'] if draw_regions else []:
        cv2.rectangle(overlay, (r['x'],r['y']), (r['x']+r['w'],r['y']+r['h']), (0,70,255), 2)
    return result, overlay, heat


def apply_quality(value, node):
    kind = node.data.kind
    if kind == 'detection_filter':
        return {**value, 'detections':[d for d in value['detections'] if d['confidence'] >= node.data.confidence
                                     and (not node.data.class_names or d['name'] in node.data.class_names)]}
    if kind == 'detection_decision':
        count, expected = len(value['detections']), node.data.expected_count
        result = {**value, 'count':count, 'decision':('NG' if count else 'OK') if expected < 0 else ('OK' if count == expected else 'NG'),
                  'rule':'any_selected_defect' if expected < 0 else f'expected_count={expected}'}
    else:
        names = {c['name'] for c in value['classes']}
        if node.data.decision_enabled and not (set(node.data.normal_classes) & names):
            raise ValueError('合格類別名稱與模型類別不符，請先查看分類輸出')
        top = max(value['classes'], key=lambda c:c['confidence'])
        result = {**value, 'predicted_class':top['name'], 'confidence':top['confidence'],
                  'confidence_passed':top['confidence'] >= node.data.confidence,
                  'decision':'UNKNOWN' if top['confidence'] < node.data.confidence else ('OK' if top['name'] in node.data.normal_classes else 'NG')}
    if not node.data.decision_enabled:
        result.update(decision='UNSCORED', note='僅辨識，未啟用品質判定')
    return result


def run_image(project: Project, golden, image, target_id=None, on_node=None, model_resource=None, on_node_start=None):
    order = validate_flow(project.workflow, executable=True, target_id=target_id)
    if image is None:
        raise ValueError('無法讀取圖片')
    current = image.copy()
    roi_image = current.copy()
    reference = golden.copy() if golden is not None else None
    score, image_score = None, None
    value, traces = {}, []
    offset, shift, scale = (0,0), (0,0), (1.,1.)
    # Object detectors run on the full frame; their ROI filters detections instead of cropping.
    full_frame, roi_filter = project.method == 'detector', None
    heat_max = (model_resource or {}).get('heat_max', max(project.pixel_threshold*2, 1.))
    for node in order:
        if on_node_start:
            on_node_start(node)
        start = time.perf_counter()
        kind = node.data.kind
        output_type, extra = 'image', {}
        if kind in ('input', 'train_input'):
            pass
        elif kind == 'align':
            current, shift, match = align_image(project,current,golden,node.data.match_threshold)
            extra = {'match_score':match, 'translation':list(shift)}
        elif kind == 'crop' and full_frame:
            roi_filter = list(bounds(project.roi, current))
            extra = {'roi_filter': roi_filter}
        elif kind == 'crop':
            current, offset = crop(current,project.roi)
            if reference is not None:
                reference, _ = crop(reference,project.roi)
            roi_image = current.copy()
        elif kind == 'preprocess':
            roi_image = current.copy()
            h,w = current.shape[:2]
            scale = (w/node.data.size, h/node.data.size)
            current = cv2.resize(current, (node.data.size,node.data.size))
            extra = {'resize':'full_roi_square','original_roi_size':[w,h]}
        elif kind in IMAGE_PROCESSING_KINDS:
            current = process_image(current, node.data)
            if reference is not None:
                reference = process_image(reference, node.data)
            roi_image = current.copy()
        elif kind == 'memory_bank':
            if not model_resource:
                raise NotReady('請先建立並選取 Memory Bank 版本')
            value = {'artifact_id':model_resource.get('id'), 'vector_count':model_resource.get('metadata',{}).get('vector_count')}
            output_type = 'memory_bank'
        elif kind == 'patchcore':
            if not model_resource:
                raise NotReady('請先建立並選取 PatchCore 檢測版本')
            from .patchcore import predict
            score, image_score = predict(roi_image, model_resource['directory'], model_resource['config'])
            current = roi_image.copy()
            value = {'image_score':image_score, 'max_score':float(score.max()), 'decision':'UNSCORED', 'score_type':'squared_l2'}
            output_type = 'score_map'
        elif kind == 'pixel_compare':
            if reference is None or current.shape != reference.shape:
                raise ValueError('像素差異需要同尺寸 Golden 與待測 ROI')
            score = np.abs(reference.astype(np.float32)-current.astype(np.float32)).mean(axis=2)/255
            value = {'max_score':float(score.max()), 'decision':'UNSCORED', 'note':'非 AI 差異圖'}
            output_type = 'score_map'
        elif kind == 'threshold':
            value, _, _ = render(score,current,project.pixel_threshold,project.min_area,image_score,project.threshold,heat_max)
            if not (model_resource or {}).get('calibrated', False):
                value['decision'] = 'UNSCORED'
            output_type = 'decision'
        elif kind in ('detector','classifier'):
            if not model_resource:
                raise NotReady('請先訓練或匯入模型並選取檢測版本')
            from .supervised import predict
            value = predict(kind,current,current.shape[1],model_path=model_resource['model_path'],device=model_resource['config'].get('device'),iou=node.data.iou)
            if kind == 'detector':
                kept = []
                for item in value['detections']:
                    x,y,x2,y2 = item['bbox']
                    aligned = [x*scale[0]+offset[0],y*scale[1]+offset[1],x2*scale[0]+offset[0],y2*scale[1]+offset[1]]
                    if not inside(aligned, roi_filter):
                        continue
                    item['original_bbox'] = [aligned[0]+shift[0],aligned[1]+shift[1],aligned[2]+shift[0],aligned[3]+shift[1]]
                    kept.append(item)
                value['detections'] = kept
                value['raw_detections'] = [dict(item) for item in value['detections']]
            output_type = 'detections' if kind == 'detector' else 'classification'
        elif kind in ('detection_filter','detection_decision','classification_decision'):
            value = apply_quality(value,node)
            output_type = 'detections' if kind == 'detection_filter' else 'decision'
        elif kind == 'result':
            output_type = 'decision'
        else:
            raise ValueError('此節點屬於訓練工作，請使用 Train 的訓練／校準操作')
        overlay = current.copy()
        if score is not None:
            if kind in ('threshold','result') and image_score is not None:
                _,overlay,_ = render(score,current,project.pixel_threshold,project.min_area,image_score,project.threshold,heat_max)
            else:
                overlay = cv2.applyColorMap((np.clip(score/max(heat_max,1e-12),0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO)
        if roi_filter is not None:
            left, top, right, bottom = (round(v/scale[i % 2]) for i, v in enumerate(roi_filter))
            cv2.rectangle(overlay,(left,top),(right-1,bottom-1),(40,190,255),2)
        for item in value.get('detections',[]):
            x,y,x2,y2 = map(int,item['bbox'])
            cv2.rectangle(overlay,(x,y),(x2,y2),(0,190,255),2)
            put_text(overlay,f"{item['name']} {item['confidence']:.2f}",(x,max(15,y-5)),(0,220,255),.45)
        extra.update(value if output_type != 'image' else {})
        trace = {'id':node.id,'kind':kind,'ms':round((time.perf_counter()-start)*1000,2), 'shape':[] if output_type=='memory_bank' else list(current.shape[:2]),'output_type':output_type,'payload':extra,**extra}
        traces.append(trace)
        if on_node:
            on_node(node,None if output_type=='memory_bank' else overlay,trace)
    x,y = offset[0]+shift[0],offset[1]+shift[1]
    roi_bounds = ([roi_filter[0]+shift[0],roi_filter[1]+shift[1],roi_filter[2]+shift[0],roi_filter[3]+shift[1]]
                  if roi_filter is not None else [x,y,x+roi_image.shape[1],y+roi_image.shape[0]])
    return score,current,{'offset':[x,y],'scale':list(scale),'roi_bounds':roi_bounds,'traces':traces,'output':value,'overlay_image':overlay}
