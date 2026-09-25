"""Explicitly install local PatchCore/EfficientNet/YOLO weights; preserve existing configuration."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
PATCHCORE_FILENAME = 'wide_resnet50_2-95faca4d.pth'
PATCHCORE_URL = f'https://download.pytorch.org/models/{PATCHCORE_FILENAME}'
YOLO26M_SHA256 = '401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7'


def configure(values):
    path = ROOT / '.env'
    lines = path.read_text(encoding='utf-8').splitlines() if path.exists() else []
    for key, value in values.items():
        index = next((i for i, line in enumerate(lines)
                      if line.split('=', 1)[0].strip() == key), None)
        if index is None:
            lines.append(f'{key}={value}')
        elif not lines[index].split('=', 1)[1].strip().strip('\"\''):
            lines[index] = f'{key}={value}'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def download(path, url, prefix=None):
    if path.exists():
        digest = sha256(path)
        if prefix and not digest.startswith(prefix):
            raise ValueError(f'{path.name} checksum differs from official weights; '
                             'the existing file was preserved. Choose a separate trusted file.')
        return digest
    temporary = path.with_suffix(path.suffix + '.download')
    if temporary.exists():
        raise ValueError(f'{temporary} already exists; inspect that unfinished download first.')
    try:
        print(f'Downloading {path.name}', flush=True)
        urllib.request.urlretrieve(url, temporary)
        digest = sha256(temporary)
        if prefix and not digest.startswith(prefix):
            raise ValueError(f'{path.name} failed official SHA-256 prefix verification.')
        temporary.replace(path)
        return digest
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--patchcore', action='store_true', help='Install WideResNet50-2 ImageNet V1 weights')
    parser.add_argument('--supervised', action='store_true', help='Install EfficientNet V2-M and YOLO26m pretrained weights')
    parser.add_argument('--all', action='store_true', help='Install PatchCore and both supervised example weights')
    args = parser.parse_args()
    if not (args.patchcore or args.supervised or args.all):
        parser.error('Choose --patchcore, --supervised or --all explicitly.')
    directory = ROOT / 'models'
    directory.mkdir(exist_ok=True)
    manifest_path = directory / 'sources.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    config = {}
    if args.patchcore or args.all:
        path = directory / PATCHCORE_FILENAME
        digest = download(path, PATCHCORE_URL, '95faca4d')
        manifest[path.name] = {'source': PATCHCORE_URL, 'sha256': digest,
                               'architecture': 'wide_resnet50_2', 'weights': 'IMAGENET1K_V1',
                               'purpose': 'Frozen ImageNet backbone; build normal memory bank and calibrate before inspection'}
        config['PATCHCORE_MODEL_PATH'] = path.as_posix()
    if args.supervised or args.all:
        name = 'efficientnet_v2_m-dc08266a.pth'
        path = directory / name
        url = f'https://download.pytorch.org/models/{name}'
        digest = download(path, url, 'dc08266a')
        manifest[name] = {'source': url, 'sha256': digest, 'architecture': 'efficientnet_v2_m',
                          'weights': 'IMAGENET1K_V1', 'purpose': 'Pretrained classifier; fine-tune on reviewed classes'}
        config['CLASSIFIER_MODEL_PATH'] = path.as_posix()
    examples = [('DETECTOR', 'yolo26m.pt')] if args.supervised or args.all else []
    for kind, name in examples:
        path = directory / name
        url = f'https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}'
        digest = download(path, url, YOLO26M_SHA256)
        manifest[name] = {'source': url, 'sha256': digest,
                          'purpose': 'General image demonstration; not trained for industrial defects'}
        config[f'{kind}_MODEL_PATH'] = path.as_posix()
    configure(config)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Models saved locally. Restart Agentic Vision Builder to load configuration.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
