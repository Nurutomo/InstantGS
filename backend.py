"""Explicit InstantGS training launcher. No GPU imports in the native paths."""
import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CUDA = ROOT / 'cuda'


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('command', choices=['train'])
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--backend', choices=['cpu', 'vulkan', 'cuda'], required=True)
    parser.add_argument('--binary', type=Path, help='native executable (default: build/instantgs)')
    parser.add_argument('--model-path', type=Path, required=True, help='new or empty output directory')
    parser.add_argument('--images', default='images', help='image directory name inside the dataset')
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--eval', action='store_true', help='hold out every eighth view and score it')
    parser.add_argument('--export-images', action='store_true', help='also write paired test images; implies --eval')
    args = parser.parse_args()
    if not 2 <= args.iterations <= 8192:
        parser.error('--iterations must be between 2 and 8192')
    if not args.images or args.images in ('.', '..') or any(c in args.images for c in '/\\') or args.images.startswith('-'):
        parser.error('--images must name one directory inside the dataset')
    if args.backend == 'cuda' and args.binary:
        parser.error('--binary applies only to native backends')
    dataset = args.dataset.resolve()
    output = args.model_path.resolve()
    if not dataset.is_dir():
        parser.error(f'dataset directory not found: {dataset}')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f'refusing to overwrite existing output: {output}')

    steps = str(args.iterations)
    evaluate = args.eval or args.export_images
    common = ['--images', args.images, '--iterations', steps]
    if evaluate:
        common.append('--eval')
    print(f'Requested backend: {args.backend}', flush=True)
    if args.backend != 'cuda':
        exe = 'instantgs.exe' if sys.platform == 'win32' else 'instantgs'
        binary = (args.binary or ROOT / 'build' / exe).resolve()
        if not binary.is_file():
            parser.error(f'native executable missing: {binary}; build with Vulkan or pass --binary')
        if args.export_images:
            common.append('--export-images')
        return subprocess.call([binary, 'train', dataset, '--backend', args.backend,
                                '--model-path', output, *common])

    # Keep the probe in its own process: upstream starts fork-based image workers
    # before creating the training CUDA context. Never retry a failed job elsewhere.
    def cuda(script, *flags):
        subprocess.run([sys.executable, script, *flags], cwd=CUDA, check=True)

    cuda('check_device.py', '--built')
    if args.iterations != 1000:
        # Match the native default-schedule adjustment in src/train/schedule.cpp.
        common += ['--res_downscales', '--res_downscale_until_iter', '--batch_sizes', '4',
                   '--batch_size_until_iter', '--densify_until_iter', str(min(700, args.iterations)),
                   '--prune_iterations', *(str(i) for i in (500, 750) if i < args.iterations)]
    cuda('train.py', '--source_path', dataset, '--model_path', output, *common)
    if evaluate:
        # Upstream --metrics_only skips saving the PLY. Score the saved checkpoint instead.
        flags = [] if args.export_images else ['--scores_only']
        cuda('render.py', '--model_path', output, '--iteration', steps, '--skip_lpips', *flags)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
    except OSError as exc:
        sys.exit(f'Backend launch failed: {exc}')
