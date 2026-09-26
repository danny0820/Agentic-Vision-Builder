"""Replay a trusted audit flow/video and verify bounded counting in isolation.

This is a diagnostic on already observed data, not a new accuracy benchmark.
Original evidence is read-only. Supply --flow, --video and a separate --output.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from backend.application_nodes import standard_definitions
from backend.custom_nodes import validate_definition
from backend.custom_runner import CustomRunner, params_with_defaults
from backend.pipeline_runtime import PipelineExecutor


def capacity_check():
    definition = validate_definition(next(item for item in standard_definitions()
                                    if item['id'] == 'application-product-count'))
    params = params_with_defaults({'max_keys': 4096}, definition['params_schema'])
    state, sizes = {}, []
    with CustomRunner(timeout=10) as runner:
        for start in range(0, 4096, 256):
            events = [{'type': 'crossed', 'track_id': str(i).zfill(32), 'line_id': 'L' * 120,
                       'run_epoch': 'e' * 32, 'label': 'product'} for i in range(start, start + 256)]
            result = runner.run(definition, {'events': events}, state, params)
            state = result['state']
            sizes.append(len(json.dumps(state, ensure_ascii=False).encode()))
        assert result['metrics']['total'] == 4096
        repeat = runner.run(definition, {'events': events}, state, params)
        assert repeat['metrics']['total'] == 4096
        try:
            runner.run(definition, {'events': [{**events[0], 'track_id': 'new-id'}]}, state, params)
        except ValueError as exc:
            assert 'max_keys' in str(exc), str(exc)
            return {'count': 4096, 'repeated_count': repeat['metrics']['total'],
                    'state_bytes': sizes[-1], 'overflow_error': str(exc)}
        raise AssertionError('4097th distinct identity must fail instead of evicting memory')


def replay(flow, video, enabled):
    graph = copy.deepcopy(flow)
    resources = {}
    for node in graph['nodes']:
        data = node['data']
        if data['kind'] == 'detector':
            data['params']['class_agnostic_nms'] = enabled
        if data['kind'] == 'tracker':
            data['params']['class_agnostic'] = enabled
        if data['kind'] in ('detector', 'classifier'):
            artifact = data['artifact_snapshot']
            checkpoint = Path(artifact['metadata']['checkpoint_path'])
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            assert digest == artifact['metadata']['checkpoint_sha256'], 'Audit checkpoint changed'
            resources[node['id']] = {**artifact, 'model_path': str(checkpoint)}
    executor = PipelineExecutor(graph, resources)
    capture = cv2.VideoCapture(str(video))
    assert capture.isOpened(), 'Video unavailable'
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames, events, tracks = [], [], set()
    started = time.monotonic()
    try:
        executor.warmup()
        while True:
            ok, image = capture.read()
            if not ok:
                break
            frame_id = len(frames) + 1
            result = executor.process(image, frame_id, timestamp=(frame_id - 1) / fps, source='audit-video')
            frames.append(result)
            events.extend(result['events'])
            tracks.update(item['track_id'] for item in result['objects'] if 'track_id' in item)
    finally:
        capture.release()
        executor.close()
    assert len(frames) == total_frames
    return {'class_agnostic_nms': enabled, 'class_agnostic_tracking': enabled,
            'source_frames': total_frames, 'processed_frames': len(frames),
            'elapsed_seconds': round(time.monotonic() - started, 3), 'track_ids': sorted(tracks),
            'metrics': frames[-1]['metrics'], 'events': events, 'frames': frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flow', required=True, type=Path)
    parser.add_argument('--video', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['INSPECTFLOW_DATA'] = str((args.output / 'runner-data').resolve())
    source = json.loads(args.flow.read_text(encoding='utf-8'))
    summary = {'scope': 'Real unchanged GPU checkpoint and all video frames; previously observed diagnostic data, not a new accuracy benchmark.',
               'flow_sha256': hashlib.sha256(args.flow.read_bytes()).hexdigest(),
               'video_sha256': hashlib.sha256(args.video.read_bytes()).hexdigest(),
               'capacity': capacity_check(), 'runs': []}
    for enabled in (False, True):
        result = replay(source, args.video, enabled)
        name = 'optional-class-agnostic' if enabled else 'legacy-defaults'
        (args.output / f'{name}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        result.pop('frames')
        summary['runs'].append(result)
        print(json.dumps({'run': name, 'frames': result['processed_frames'], 'metrics': result['metrics']}), flush=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
