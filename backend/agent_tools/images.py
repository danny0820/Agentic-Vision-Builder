"""Downscaled JPEG payloads for images the Agent is explicitly allowed to see."""
import base64
import io
from pathlib import Path
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError


MAX_SOURCE_PIXELS = 16_000_000


def compact_jpeg(source: bytes | str | Path, max_side: int = 768, quality: int = 82) -> dict:
    """Return {'mime_type', 'data'} with the long side capped to keep tokens low."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            opened = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
            with opened:
                if opened.width * opened.height > MAX_SOURCE_PIXELS:
                    raise ValueError('圖片超過 1600 萬像素')
                if getattr(opened, 'n_frames', 1) != 1:
                    opened.seek(0)
                image = ImageOps.exif_transpose(opened).convert('RGB')
                image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG', quality=quality)
                return {'mime_type': 'image/jpeg', 'data': base64.b64encode(buffer.getvalue()).decode('ascii'),
                        'width': image.width, 'height': image.height}
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError('無法讀取圖片內容') from exc
