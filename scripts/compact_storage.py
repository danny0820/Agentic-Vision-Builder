"""Deduplicate immutable historical images without changing paths or job records.

Stop the workstation first. Run with --data PATH to inspect, add --apply to merge.
Only recognized project uploads and terminal job image/score files are eligible.
Models, checkpoints, external datasets and database records are never modified.
"""
import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.storage import ContentStore, file_sha


def candidates(root):
    root = Path(root).resolve()
    with closing(sqlite3.connect(f'{(root / "inspectflow.sqlite").as_uri()}?mode=ro', uri=True)) as connection:
        projects = {row[0] for row in connection.execute('SELECT id FROM projects')}
        jobs = [json.loads(row[0]) for row in connection.execute('SELECT body FROM jobs')]
        images = list(connection.execute('SELECT project_id,id FROM images'))
    if any(job['status'] in ('running', 'queued') for job in jobs):
        raise ValueError('仍有工作執行中；請等待完成後停止服務再整理')
    paths = defaultdict(set)

    def add(pid, path):
        directory = root / pid
        if (not re.fullmatch(r'[0-9a-f]{32}', pid) or not path.resolve().is_relative_to(directory.resolve())
                or not directory.resolve().is_relative_to(root) or path.is_symlink()):
            raise ValueError('整理路徑不在專案範圍內')
        if path.is_file():
            paths[pid].add(path)

    for pid, iid in images:
        if pid in projects and re.fullmatch(r'[0-9a-f]{32}', iid):
            add(pid, root / pid / f'{iid}.png')
    for job in jobs:
        pid, jid = job['project_id'], job['id']
        if pid not in projects or not re.fullmatch(r'[0-9a-f]{32}', jid):
            continue
        directory = root / pid / jid
        for path in directory.glob('*'):
            if re.fullmatch(r'(node_\d+|[0-9a-f]{32}_(crop|heat|overlay))\.png|[0-9a-f]{32}\.npy', path.name):
                add(pid, path)
        for subdirectory in ('sources', 'processed'):
            for path in (directory / subdirectory).glob('*.png'):
                if re.fullmatch(r'[0-9a-f]{32}\.png', path.name):
                    add(pid, path)
    return paths


def compact(root, *, apply=False):
    totals = {'files_checked': 0, 'files_linked': 0, 'bytes_reclaimed': 0,
              'potential_bytes': 0, 'groups': 0}
    for pid, paths in candidates(root).items():
        store = ContentStore(Path(root) / pid)
        groups = defaultdict(list)
        for path in sorted(paths):
            digest = file_sha(path)
            groups[f'{digest}{path.suffix}'].append(path)
        for key, matches in groups.items():
            totals['files_checked'] += len(matches)
            target = store.path(key)
            entries = matches + ([target] if target.is_file() else [])
            identities = {(p.stat().st_dev, p.stat().st_ino): p.stat().st_size for p in entries}
            if len(identities) < 2 and target.is_file():
                continue
            if target.is_file() and file_sha(target) != key.split('.')[0]:
                raise ValueError('共用儲存內容校驗失敗，停止整理')
            totals['groups'] += 1
            size = matches[0].stat().st_size
            totals['potential_bytes'] += size * (len(identities) - 1)
            if not apply:
                continue
            # Publish and verify the shared copy before atomically replacing aliases.
            stored = store.put_file(matches[0], expected_sha=key.split('.')[0])
            for path in matches:
                if path.samefile(target):
                    continue
                if file_sha(path) != key.split('.')[0]:
                    raise ValueError('歷史檔案在整理期間變更，停止整理')
                old_stat = path.stat()
                store.materialize(stored, path)
                if path.samefile(target):
                    totals['files_linked'] += 1
                    # Last link to the old inode frees the old allocation.
                    if old_stat.st_nlink == 1:
                        totals['bytes_reclaimed'] += old_stat.st_size
            # A newly published object consumes one copy of the content.
            if len(entries) == len(matches):
                totals['bytes_reclaimed'] -= size
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    # The supported launcher may use custom ports/data roots: check processes,
    # not just port 8000. Fail closed if the local server cannot be inspected.
    import psutil
    for process in psutil.process_iter(['cmdline']):
        command = ' '.join(process.info['cmdline'] or [])
        if 'backend.main:app' in command or 'scripts/launch.py' in command.replace('\\', '/'):
            raise SystemExit('請先停止工作站服務，再執行離線整理')
    print(json.dumps(compact(args.data, apply=args.apply), ensure_ascii=False, indent=2))
