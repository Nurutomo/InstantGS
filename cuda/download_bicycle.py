"""Fetch one Bicycle image level and its COLMAP model via HTTP range requests."""
import argparse
from pathlib import Path
import re
import shutil
import tempfile

URL = 'https://storage.googleapis.com/gresearch/refraw360/360_v2.zip'
LEVELS = ('images', 'images_2', 'images_4', 'images_8')
MODEL = {'sparse/0/' + name for name in ('cameras.bin', 'images.bin', 'points3D.bin')}


def download(scene: Path, images: str):
    from remotezip import RemoteZip

    if images not in LEVELS:
        raise ValueError('Unknown image level')
    if scene.exists() or scene.is_symlink():
        raise FileExistsError(f'Choose a new scene directory: {scene}')
    scene.parent.mkdir(parents=True, exist_ok=True)
    image = re.compile(rf'{images}/[A-Za-z0-9_-][A-Za-z0-9_.-]*\.(?i:jpe?g|png)')
    with tempfile.TemporaryDirectory(dir=scene.parent) as tmp:
        root = Path(tmp) / 'bicycle'
        with RemoteZip(URL, timeout=90, headers={'Accept-Encoding': 'identity'}) as archive:
            selected = {}
            for info in archive.infolist():
                prefix, _, name = info.filename.partition('/')
                if prefix != 'bicycle' or not (name in MODEL or image.fullmatch(name)):
                    continue
                if name in selected or not 0 < info.file_size <= 512 * 1024**2:
                    raise ValueError(f'Invalid Bicycle entry: {name}')
                selected[name] = info
            if not MODEL.issubset(selected) or not selected.keys() - MODEL:
                raise ValueError(f'Missing Bicycle {images} images or COLMAP model')
            size = sum(info.file_size for info in selected.values())
            if size > min(8 * 1024**3, shutil.disk_usage(tmp).free):
                raise ValueError('Bicycle subset exceeds available space or 8 GiB limit')
            print(f'Fetching {len(selected)} files ({size / 1024**2:.1f} MiB unpacked)', flush=True)
            for name, info in selected.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as src, path.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
                if path.stat().st_size != info.file_size:
                    raise ValueError(f'Incomplete file: {name}')
        root.rename(scene)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path, help='New destination directory, e.g. /content/data/bicycle')
    parser.add_argument('--images', choices=LEVELS, default='images_8')
    args = parser.parse_args()
    download(args.scene, args.images)
