"""Offline tests: python3 -m unittest cuda.test_download"""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

if __package__:
    from .download_bicycle import download
else:
    from download_bicycle import download


class BicycleDownload(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.scene = Path(tmp.name) / 'bicycle'
        self.files = ['images_4/frame.JPG', 'sparse/0/cameras.bin',
                      'sparse/0/images.bin', 'sparse/0/points3D.bin']

    def fetch(self, extra=()):
        buf = io.BytesIO()
        with ZipFile(buf, 'w') as z:
            for name in self.files:
                z.writestr('bicycle/' + name, b'data')
            for name in extra:
                z.writestr(name, b'ignore')
        remotezip = Mock()
        remotezip.RemoteZip.return_value = ZipFile(buf)
        with patch.dict(sys.modules, remotezip=remotezip):
            download(self.scene, 'images_4')
        self.assertTrue(remotezip.RemoteZip.call_args.args[0].startswith('https://'))

    def test_only_requested_images_and_sparse_model(self):
        self.fetch(['garden/images_4/a.png', 'bicycle/images_8/a.png',
                    'bicycle/sparse/1/images.bin', 'bicycle/images_4/script.py',
                    '../bicycle/images_4/evil.jpg', 'bicycle/images_4/../../evil.jpg',
                    'bicycle/images_4/..\\evil.jpg', '/bicycle/images_4/evil.jpg'])
        files = {p.relative_to(self.scene) for p in self.scene.parent.rglob('*') if p.is_file()}
        self.assertEqual(files, set(map(Path, self.files)))
        self.assertEqual((self.scene / self.files[0]).read_bytes(), b'data')

    def test_incomplete_model_not_published(self):
        self.files.pop()
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(self.scene.exists())

    def test_no_overwrite(self):
        self.scene.mkdir()
        with self.assertRaises(FileExistsError):
            self.fetch()


if __name__ == '__main__':
    unittest.main()
