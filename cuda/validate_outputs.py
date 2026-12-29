"""Check InstantGS checkpoint layout, reported scores and paired test PNG headers."""

import argparse
import json
import math
from pathlib import Path
import struct
import sys


def check_model(path):
    # Both writers use the same packed header; native also supports DC-only models.
    with path.open('rb') as stream:
        header, separator, _ = stream.read(8192).partition(b'end_header\n')
    lines = header.decode('ascii').splitlines()
    if not separator or lines[:2] != ['ply', 'format binary_little_endian 1.0'] or len(lines) < 3:
        raise ValueError('expected a binary little-endian PLY')
    vertex = lines[2].split()
    if len(vertex) != 3 or vertex[:2] != ['element', 'vertex'] or int(vertex[2]) <= 0:
        raise ValueError('expected a positive vertex count')
    count = int(vertex[2])
    fields = 'x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'
    properties = ['property float ' + name for name in fields.split()]
    size = count * 4 * len(properties)
    if lines[3:] != properties:
        rest = [f'property char f_rest_{i}' for i in range(45)]
        blocks = (count + 31) // 32
        properties[6:6] = rest
        properties += [f'element f_rest_exponent {blocks}', *rest]
        if lines[3:] != properties:
            raise ValueError('invalid Gaussian properties or SH exponent blocks')
        size += (count + blocks) * len(rest)
    if path.stat().st_size != len(header) + len(separator) + size:
        raise ValueError('PLY payload size does not match header')


def dimensions(path):
    with path.open('rb') as stream:
        header = stream.read(33)
        if len(header) != 33 or not header.startswith(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'):
            raise ValueError(f'{path}: invalid PNG header')
        size = struct.unpack_from('>II', header, 16)
        stream.seek(-12, 2)
        if not all(size) or stream.read() != b'\0\0\0\0IEND\xaeB`\x82':
            raise ValueError(f'{path}: empty or incomplete PNG')
    return size


def validate(out, iterations):
    errors = []
    method = f'ours_{iterations}'
    model = out / 'point_cloud' / f'iteration_{iterations}' / 'point_cloud.ply'
    try:
        check_model(model)
    except (ValueError, OSError) as error:
        errors.append(f'{model}: {error}')

    try:
        results = json.loads((out / 'results.json').read_text(encoding='utf-8'))
        scores = results.get(method) if isinstance(results, dict) else None
        for key in ('PSNR', 'SSIM'):
            value = scores.get(key) if isinstance(scores, dict) else None
            if key == 'PSNR' and value == 'Infinity':  # Exact matches in both writers.
                continue
            if type(value) not in (float, int) or not math.isfinite(value) or (
                    key == 'SSIM' and not -1 <= value <= 1) or (key == 'PSNR' and value < 0):
                errors.append(f'results.json: missing or invalid {method}.{key}')
    except (ValueError, OSError, OverflowError) as error:
        errors.append(f'results.json: {error}')

    frames = out / 'test' / method
    gt, renders = frames / 'gt', frames / 'renders'
    try:
        names, paired = [{p.name for p in folder.iterdir() if p.suffix.lower() == '.png'}
                         for folder in (gt, renders)]
        if not names or names != paired or names != {f'{i:05d}.png' for i in range(len(names))}:
            errors.append(f'{frames}: expected matching, consecutive gt/renders frame names from 00000.png')
        else:
            for name in sorted(names):
                target, rendered = dimensions(gt / name), dimensions(renders / name)
                if target != rendered:
                    errors.append(f'{name}: gt/render dimensions differ: {target} vs {rendered}')
    except (ValueError, OSError) as error:
        errors.append(str(error))
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, metavar='OUT')
    parser.add_argument('--iterations', required=True, type=int, metavar='N')
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('--iterations must be positive')
    errors = validate(args.out, args.iterations)
    if errors:
        sys.exit('\n'.join(errors))
    print(f'{args.out}: ours_{args.iterations} model, PSNR, SSIM and paired test frames OK')
