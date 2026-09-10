"""Audit MVTec transistor data and exercise real APIs without mocked inference.

Default: isolated local storage. --api-url: create a NEW project on a local server.
The official test split is preserved; its defects are never used for calibration.
Exit 2 means functional checks passed but full model evaluation remains blocked.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import time
from urllib.parse import urlparse
import zipfile

import cv2
import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--api-url')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = args.dataset.resolve(strict=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    output = (args.output or REPO / 'outputs' / f'transistor-validation-{stamp}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'dataset': str(source), 'created': stamp, 'checks': [], 'blockers': [],
              'metrics': None, 'status': 'running'}

    def check(name, condition, detail=None):
        report['checks'].append({'name': name, 'passed': bool(condition), 'detail': detail})
        if not condition:
            raise AssertionError(f'{name}: {detail}')

    def write_report():
        (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        lines = ['# Transistor 檢測流程驗證', '', f'狀態：{report["status"]}',
                 f'\n資料來源：`{source}`', f'\n專案 ID：`{report.get("project_id", "未建立")}`',
                 '\n本次未產生 DINO 準確率、漏檢率或像素定位指標。',
                 '\n## 資料與方法', '',
                 '- 原始訓練正常圖 213 張：固定 seed 20260910 分成 Golden 1、正常校準 42、保留訓練 170。',
                 '- 官方測試 100 張全部保留：正常 60、四類瑕疵各 10。未用測試圖調門檻。',
                 '- 40 張原始遮罩依 8 連通區域轉成外接框；這些是真值標註，不是模型預測。',
                 '- group 使用每張來源圖的唯一識別；原始資料未提供批次 ID，無法證明實體批次獨立。',
                 '- 目前實作使用單張 Golden 的對應位置 DINOv3 特徵比對；170 張 train 圖不會自動用於模型訓練或記憶庫。',
                 '\n## 未完成項目', '']
        lines += ['- ' + b for b in report['blockers']]
        lines += ['\n## 實測檢查', '']
        lines += [f'- {"PASS" if c["passed"] else "FAIL"}：{c["name"]}' for c in report['checks']]
        if report.get('error'):
            lines += ['\n錯誤：' + report['error']]
        lines += ['\n逐張來源、SHA256、分組與標註見 manifest.json；API 回應摘要見 report.json。',
                  '\n樣本圖為原始影像加真值外接框：', '\n![Ground truth](ground-truth-preview.jpg)']
        (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    try:
        train = sorted((source / 'train' / 'good').glob('*.png'))
        shuffled = train.copy()
        random.Random(20260910).shuffle(shuffled)
        references, calibration = set(shuffled[:1]), set(shuffled[1:43])
        paths = train + sorted((source / 'test').glob('*/*.png'))
        records, seen, masks = [], set(), set()
        for path in paths:
            image = cv2.imread(str(path))
            check_image = image is not None and image.shape == (1024, 1024, 3)
            if not check_image:
                raise ValueError(f'Invalid image: {path}')
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError(f'Duplicate decoded pixels: {path}')
            seen.add(digest)
            category = path.parent.name
            split = ('reference' if path in references else 'calibration' if path in calibration
                     else 'train' if path in train else 'test')
            boxes = []
            mask_pixels = 0
            if category != 'good':
                mask_path = source / 'ground_truth' / category / (path.stem + '_mask.png')
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != image.shape[:2] or not set(np.unique(mask)).issubset({0, 255}) or not mask.any():
                    raise ValueError(f'Invalid/missing mask: {mask_path}')
                masks.add(mask_path)
                mask_pixels = int(np.count_nonzero(mask))
                _, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
                for x, y, w, h, area in stats[1:]:
                    boxes.append({'label': category, 'x': int(x)/1024, 'y': int(y)/1024,
                                  'w': int(w)/1024, 'h': int(h)/1024})
            relative = path.relative_to(source).as_posix()
            records.append({'source': relative, 'sha256_pixels': digest, 'mask_pixels': mask_pixels,
                            'annotation': {'label': 'OK' if category == 'good' else 'NG',
                                           'split': split, 'group': relative, 'boxes': boxes}})
        check('313 張圖片可解碼、尺寸正確且無完全相同像素', len(records) == 313 and len(seen) == 313)
        check('40 張瑕疵遮罩一對一配對、有效且無多餘遮罩', masks == set((source / 'ground_truth').glob('*/*.png')) and len(masks) == 40)
        counts = Counter(r['annotation']['split'] for r in records)
        check('資料切分與官方測試保留', dict(counts) == {'reference': 1, 'calibration': 42, 'train': 170, 'test': 100}, dict(counts))
        report['dataset_counts'] = dict(counts)
        report['boxes'] = sum(len(r['annotation']['boxes']) for r in records)
        categories = Counter(Path(r['source']).parent.name for r in records if r['annotation']['split'] == 'test')
        check('官方測試集為 60 正常和四類各 10 瑕疵', dict(categories) == {'good': 60, 'bent_lead': 10, 'cut_lead': 10, 'damaged_case': 10, 'misplaced': 10}, dict(categories))
        sheet = np.full((600, 1500, 3), 245, np.uint8)
        for column, category in enumerate(['good', 'bent_lead', 'cut_lead', 'damaged_case', 'misplaced']):
            samples = [r for r in records if r['source'].startswith(f'test/{category}/')][:2]
            for row, record in enumerate(samples):
                tile = cv2.resize(cv2.imread(str(source / record['source'])), (280, 260))
                for b in record['annotation']['boxes']:
                    cv2.rectangle(tile, (round(b['x']*280), round(b['y']*260)),
                                  (round((b['x']+b['w'])*280)-1, round((b['y']+b['h'])*260)-1), (20, 20, 240), 2)
                sheet[row*300+30:row*300+290, column*300+10:column*300+290] = tile
                cv2.putText(sheet, category + '/' + Path(record['source']).stem,
                            (column*300+10, row*300+22), cv2.FONT_HERSHEY_SIMPLEX, .5, (30, 30, 30), 1)
        cv2.imwrite(str(output / 'ground-truth-preview.jpg'), sheet)
        if args.api_url:
            url = urlparse(args.api_url)
            if url.scheme != 'http' or url.hostname not in ('127.0.0.1', 'localhost'):
                raise ValueError('Only a localhost HTTP API is supported')
            client = httpx.Client(base_url=args.api_url, timeout=180)
            report['api'] = args.api_url
        else:
            os.environ['INSPECTFLOW_DATA'] = str(output / 'data')
            from fastapi.testclient import TestClient
            from backend.main import app
            client = TestClient(app)
            report['api'] = 'isolated TestClient'

        def request(method, route, expected=200, **kwargs):
            response = client.request(method, route, **kwargs)
            if response.status_code != expected:
                raise AssertionError(f'{method} {route}: {response.status_code}: {response.text[:600]}')
            return response

        project = request('POST', '/api/projects', json={'name': f'Transistor 驗證 {stamp}'}).json()
        pid = project['id']
        base = f'/api/projects/{pid}'
        report['project_id'] = pid
        print(f'New project: {pid}; importing 313 images', flush=True)
        for index, record in enumerate(records):
            path = source / record['source']
            with path.open('rb') as file:
                record['image_id'] = request('POST', base + '/images', files={'file': (record['source'].replace('/', '__'), file, 'image/png')}).json()['id']
            request('PUT', base + '/images/' + record['image_id'], json=record['annotation'])
            if (index+1) % 40 == 0:
                print(f'Imported {index+1}/313', flush=True)
        (output / 'manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
        actual = request('GET', base).json()
        stored = {r['id']: r for r in actual['images']}
        check('313 張圖片與所有分組、類別、外接框經 API 保存再讀取一致', len(stored) == 313 and all(stored[r['image_id']]['annotation'] == r['annotation'] for r in records))
        with paths[0].open('rb') as file:
            request('POST', base + '/images', expected=422, files={'file': ('duplicate.png', file, 'image/png')})
        check('重複圖片匯入被拒絕', True)
        golden = next(r for r in records if r['annotation']['split'] == 'reference')
        actual['golden_id'] = golden['image_id']
        project = request('PUT', base, json=actual).json()
        bad = {**golden['annotation'], 'split': 'test'}
        request('PUT', base + '/images/' + golden['image_id'], expected=422, json=bad)
        check('Golden 不可混入測試集', True)
        query = next(r for r in records if r['source'].startswith('test/bent_lead/'))
        request('PUT', base + '/images/' + query['image_id'], expected=422,
                json={**query['annotation'], 'boxes': [{'label': 'bad', 'x': .9, 'y': 0, 'w': .2, 'h': .1}]})
        request('PUT', base + '/images/' + query['image_id'], expected=422,
                json={**query['annotation'], 'group': golden['annotation']['group']})
        check('越界標註與群組跨切分被拒絕', True)
        node_ids = {n['data']['kind']: n['id'] for n in project['workflow']['nodes']}

        def run(body):
            job = request('POST', base + '/run', json=body).json()
            deadline = time.monotonic() + 300
            while job['status'] in ('queued', 'running'):
                if time.monotonic() > deadline:
                    request('POST', '/api/jobs/' + job['id'] + '/cancel')
                    raise TimeoutError('Node job exceeded 300 seconds')
                time.sleep(.1)
                job = request('GET', '/api/jobs/' + job['id']).json()
            return job

        for kind in ['input', 'crop', 'reference']:
            job = run({'target_id': node_ids[kind], 'image_id': query['image_id']})
            expected = cv2.imread(str(source / (golden if kind == 'reference' else query)['source']))
            check(f'{kind} 節點完成且輸出原圖尺寸/像素一致', job['status'] == 'completed' and bool(job['node_outputs']), job.get('error'))
            response = request('GET', job['node_outputs'][-1]['url'])
            decoded = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
            check(f'{kind} 節點顯示圖片可讀取且內容正確', np.array_equal(decoded, expected))
        project['roi'] = {'x': .125, 'y': .25, 'w': .5, 'h': .5}
        project = request('PUT', base, json=project).json()
        job = run({'target_id': node_ids['crop'], 'image_id': query['image_id']})
        decoded = cv2.imdecode(np.frombuffer(request('GET', job['node_outputs'][-1]['url']).content, np.uint8), cv2.IMREAD_COLOR)
        expected = cv2.imread(str(source / query['source']))[256:768, 128:640]
        check('非全幅 ROI 正規化座標與實際裁切一致（512×512）', np.array_equal(decoded, expected))
        project['roi'] = {'x': 0, 'y': 0, 'w': 1, 'h': 1}
        project = request('PUT', base, json=project).json()
        response = request('POST', base + '/run', expected=422, json={'split': 'test'})
        check('未保存校準時批次測試被阻擋', True, response.json())
        report['model_status'] = request('GET', '/api/health').json()['dinov3']
        verify = client.post('/api/models/dinov3/verify')
        report['model_verify'] = {'http_status': verify.status_code, 'response': verify.json()}
        if verify.status_code == 422:
            job = run({'target_id': node_ids['dinov3'], 'image_id': query['image_id']})
            report['dino_job'] = job
            check('缺少權重時 DINO 工作明確失敗，未產生假判定', job['status'] == 'failed' and not job['results'], job.get('error'))
            report['blockers'].append('DINOv3 權重未就緒：' + str(verify.json()))
        elif verify.status_code != 200:
            raise AssertionError(f'Model verify: {verify.status_code} {verify.text}')
        else:
            job = run({'target_id': node_ids['dinov3'], 'image_id': query['image_id']})
            report['dino_job'] = job
            check('真實 DINO 節點推論完成', job['status'] == 'completed', job.get('error'))
        report['blockers'].append('校準集只有正常圖；目前 API 要求正常與瑕疵各至少一張。未挪用官方測試圖，故未保存門檻或計算測試指標。')
        print('Checking COCO / YOLO export', flush=True)
        response = request('GET', base + '/export')
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            coco = json.loads(archive.read('coco.json'))
            dataset = json.loads(archive.read('dataset.json'))
            exported = {r['id']: r for r in dataset}
            check('匯出資料集保存全部 313 張及標註', len(dataset) == 313 and all(exported[r['image_id']]['annotation'] == r['annotation'] for r in records))
            labels = sorted({b['label'] for r in records for b in r['annotation']['boxes']})
            expected_coco = []
            for i, r in enumerate(records, 1):
                expected_coco.extend((i, labels.index(b['label'])+1, [b[k]*1024 for k in ('x', 'y', 'w', 'h')]) for b in r['annotation']['boxes'])
            actual_coco = [(a['image_id'], a['category_id'], a['bbox']) for a in coco['annotations']]
            check('COCO 類別與每個框的像素座標一致', len(coco['images']) == 313 and actual_coco == expected_coco)
            for r in records:
                split = {'train': 'train', 'calibration': 'val', 'test': 'test'}.get(r['annotation']['split'])
                if not split:
                    if any(f'yolo/images/{s}/{r["image_id"]}.png' in archive.namelist() for s in ('train', 'val', 'test')):
                        raise AssertionError('Golden exported to YOLO')
                    continue
                name = f'yolo/labels/{split}/{r["image_id"]}.txt'
                lines = archive.read(name).decode().splitlines()
                boxes = r['annotation']['boxes']
                if len(lines) != len(boxes):
                    raise AssertionError(name)
                for line, b in zip(lines, boxes):
                    expected = [labels.index(b['label']), b['x']+b['w']/2, b['y']+b['h']/2, b['w'], b['h']]
                    if not np.allclose(list(map(float, line.split())), expected, atol=1e-8, rtol=0):
                        raise AssertionError(name)
                if f'yolo/images/{split}/{r["image_id"]}.png' not in archive.namelist():
                    raise AssertionError('Missing YOLO image')
            check('YOLO 每張圖片的分組、類別、中心座標與寬高正確，正常圖為空標註', True)
        report['status'] = 'functional_pass_inference_blocked'
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        write_report()
        print(f'Report: {output / "report.md"}', flush=True)
    return 2 if report['blockers'] else 0


if __name__ == '__main__':
    sys.exit(main())
