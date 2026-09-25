"""Project-local immutable content storage; job records keep lightweight references."""
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import tempfile

import cv2
import numpy as np


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link_immutable(source, destination):
    """Publish an alias only after the source's writer has finished permanently."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.link-', dir=destination.parent)
    os.close(fd)
    Path(temporary).unlink()
    try:
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


class ContentStore:
    def __init__(self, project_directory):
        self.project_directory = Path(project_directory).resolve()
        self.root = self.project_directory / '.objects'

    def path(self, key):
        if not isinstance(key, str) or not re.fullmatch(r'[0-9a-f]{64}\.(png|npy|source)', key):
            raise ValueError('儲存內容引用格式錯誤')
        path = self.root / key[:2] / key
        if not path.resolve().is_relative_to(self.project_directory):
            raise ValueError('儲存內容路徑超出專案範圍')
        return path

    def _publish(self, key, writer):
        target = self.path(key)
        if target.is_file():
            return key
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.pending-', dir=target.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                writer(stream)
                stream.flush()
                os.fsync(stream.fileno())
            if file_sha(temporary) != key.split('.')[0]:
                raise ValueError('來源在儲存期間變更，請重新執行')
            # Publish complete files only. Concurrent writers have identical bytes.
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return key

    def put_bytes(self, content, suffix='png'):
        key = f'{hashlib.sha256(content).hexdigest()}.{suffix}'
        return self._publish(key, lambda stream: stream.write(content))

    def put_file(self, source, *, expected_sha=None, suffix=None):
        source = Path(source)
        digest = file_sha(source)
        if expected_sha is not None and digest != expected_sha:
            raise ValueError('來源在快照期間變更')
        suffix = suffix or (source.suffix[1:] if source.suffix in ('.png', '.npy') else 'source')
        key = f'{digest}.{suffix}'

        def copy(stream):
            # Never link external sources: later user edits must not change snapshots.
            with source.open('rb') as original:
                shutil.copyfileobj(original, stream, length=1024 * 1024)

        return self._publish(key, copy)

    def put_image(self, image):
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise ValueError('無法保存圖片，請檢查影像內容')
        return self.put_bytes(encoded.tobytes())

    def put_array(self, array):
        stream = io.BytesIO()
        np.save(stream, array, allow_pickle=False)
        return self.put_bytes(stream.getvalue(), 'npy')

    def materialize(self, key, destination):
        """Create a library-compatible filename without duplicating its contents.

        Destinations are immutable uploads/dataset inputs, never worker checkpoints.
        Replacing the directory entry keeps existing shared contents unchanged.
        """
        link_immutable(self.path(key), destination)
