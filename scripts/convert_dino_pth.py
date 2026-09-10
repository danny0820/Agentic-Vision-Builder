"""Convert the official DINOv3 ViT-S/16 LVD checkpoint to local Transformers files.

Mapping follows Hugging Face's Apache-2.0 converter:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/dinov3_vit/convert_dinov3_vit_to_hf.py
Only this architecture/checkpoint is supported; every model parameter must load.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import torch
from transformers import DINOv3ViTConfig, DINOv3ViTImageProcessor, DINOv3ViTModel


def convert(source, destination):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if not digest.startswith('08c60483'):
        raise ValueError('Expected the official ViT-S/16 LVD1689M checkpoint hash prefix 08c60483')
    if destination.exists() and any(destination.glob('*.safetensors')):
        raise ValueError('Destination already contains weights; choose another directory')
    original = torch.load(source, map_location='cpu', weights_only=True)
    config = DINOv3ViTConfig(num_register_tokens=4)
    model = DINOv3ViTModel(config).eval()
    periods = original['rope_embed.periods']
    torch.testing.assert_close(periods, (1 / model.rope_embeddings.inv_freq).to(periods.dtype))
    converted = {}
    mapping = [
        (r'^cls_token$', 'embeddings.cls_token'),
        (r'^mask_token$', 'embeddings.mask_token'),
        (r'^storage_tokens$', 'embeddings.register_tokens'),
        (r'^patch_embed.proj', 'embeddings.patch_embeddings'),
        (r'^blocks\.(\d+)\.attn\.proj', r'model.layer.\1.attention.o_proj'),
        (r'^blocks\.(\d+)\.attn\.', r'model.layer.\1.attention.'),
        (r'^blocks\.(\d+)\.ls(\d+)\.gamma', r'model.layer.\1.layer_scale\2.lambda1'),
        (r'^blocks\.(\d+)\.mlp\.fc1', r'model.layer.\1.mlp.up_proj'),
        (r'^blocks\.(\d+)\.mlp\.fc2', r'model.layer.\1.mlp.down_proj'),
        (r'^blocks\.(\d+)\.norm', r'model.layer.\1.norm'),
    ]
    for key, value in original.items():
        if key == 'rope_embed.periods':
            continue
        if key.endswith('bias_mask'):
            continue
        if key.endswith('qkv.bias'):
            value = value * original[key + '_mask'].to(value.dtype)
        for pattern, replacement in mapping:
            key = re.sub(pattern, replacement, key)
        if key == 'embeddings.mask_token':
            value = value.unsqueeze(1)
        if '.qkv.' in key:
            for part, tensor in zip(('q', 'k', 'v'), value.chunk(3, dim=0)):
                if part == 'k' and key.endswith('.bias'):
                    if not torch.all(tensor == 0):
                        raise ValueError('Nonzero key bias is unsupported')
                    continue  # Original attention explicitly masks key bias to zero.
                converted[key.replace('qkv', part + '_proj')] = tensor
        else:
            converted[key] = value
    model.load_state_dict(converted, strict=True)
    processor = DINOv3ViTImageProcessor()
    with torch.inference_mode():
        sample = torch.zeros(1, 3, 64, 64)
        expected = model(sample).last_hidden_state
    if expected.shape != (1, 21, 384) or not torch.isfinite(expected).all():
        raise ValueError('Invalid model output')
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination)
    processor.save_pretrained(destination)
    restored = DINOv3ViTModel.from_pretrained(destination, local_files_only=True).eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored(sample).last_hidden_state, expected)
    result = {'source': str(source.resolve()), 'sha256': digest,
              'architecture': 'dinov3_vits16', 'parameters_loaded_strictly': len(converted),
              'reload_output_match': True, 'transformers_output': str(destination.resolve())}
    (destination / 'conversion.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    convert(args.source, args.destination)
