"""Download official demonstration weights; preserve existing local configuration."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
DINO_REPO = 'facebook/dinov3-vits16-pretrain-lvd1689m'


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dino', action='store_true', help='Requires approved Hugging Face access and hf auth login')
    args = parser.parse_args()
    directory = ROOT / 'models'
    directory.mkdir(exist_ok=True)
    manifest = {}
    config = {}
    for kind, name in [('DETECTOR', 'yolo11n.pt'), ('CLASSIFIER', 'yolo11n-cls.pt')]:
        path = directory / name
        url = f'https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}'
        if not path.exists():
            temporary = path.with_suffix('.download')
            print(f'Downloading {name}', flush=True)
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(path)
        manifest[name] = {'source': url, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'purpose': 'General image demonstration; not trained for industrial defects'}
        config[f'{kind}_MODEL_PATH'] = path.as_posix()
    configure(config)
    (directory / 'sources.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if args.dino:
        from huggingface_hub import snapshot_download
        try:
            snapshot_download(DINO_REPO, local_dir=directory / 'dinov3-vits16',
                              allow_patterns=['*.json', '*.safetensors', 'README.md', 'LICENSE*'])
        except Exception as exc:
            print(f'DINOv3 download failed ({type(exc).__name__}). Obtain access at https://huggingface.co/{DINO_REPO}, '
                  'run .venv312/Scripts/hf.exe auth login, then rerun with --dino. YOLO configuration is saved.')
            return 1
        configure({'DINO_MODEL_PATH': (directory / 'dinov3-vits16').as_posix()})
    print('Models saved locally. Restart InspectFlow to load configuration.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
