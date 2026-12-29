import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

if __package__:
    from .validate_outputs import validate
else:
    from validate_outputs import validate


class ValidateOutputsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        model = self.out / "point_cloud/iteration_4/point_cloud.ply"
        model.parent.mkdir(parents=True)
        model.write_bytes(
            b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
            b"property float x\nproperty float y\nproperty float z\n"
            b"property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
            b"property float opacity\nproperty float scale_0\nproperty float scale_1\n"
            b"property float scale_2\nproperty float rot_0\nproperty float rot_1\n"
            b"property float rot_2\nproperty float rot_3\nend_header\n" + bytes(56)
        )
        (self.out / "results.json").write_text(json.dumps({"ours_4": {"PSNR": 20, "SSIM": 0.8}}))
        frame = self.out / "test/ours_4"
        for folder in ("renders", "gt"):
            (frame / folder).mkdir(parents=True)
            (frame / folder / "00000.png").write_bytes(png(3, 2))

    def test_accepts_complete_output(self):
        self.assertEqual([], validate(self.out, 4))

    def test_rejects_unpaired_frame_names(self):
        (self.out / "test/ours_4/gt/00001.png").write_bytes(png(3, 2))
        self.assertTrue(any("frame names" in error for error in validate(self.out, 4)))

    def test_rejects_mismatched_dimensions(self):
        (self.out / "test/ours_4/renders/00000.png").write_bytes(png(4, 2))
        self.assertTrue(any("dimensions" in error for error in validate(self.out, 4)))

    def test_rejects_missing_metric(self):
        (self.out / "results.json").write_text('{"ours_4":{"PSNR":20}}')
        self.assertTrue(any("SSIM" in error for error in validate(self.out, 4)))

    def test_packed_bicycle_assets(self):
        assets = Path(__file__).resolve().parents[1] / 'benchmarks/assets'
        for source, dest in [('model.ply', 'point_cloud/iteration_4/point_cloud.ply'),
                             ('original.png', 'test/ours_4/gt/00000.png'),
                             ('splat.png', 'test/ours_4/renders/00000.png')]:
            (self.out / dest).write_bytes((assets / source).read_bytes())
        self.assertEqual([], validate(self.out, 4))

    def test_rejects_truncated_model(self):
        model = self.out / "point_cloud/iteration_4/point_cloud.ply"
        model.write_bytes(model.read_bytes()[:-1])
        self.assertTrue(any("payload" in error for error in validate(self.out, 4)))

    def test_exact_match_psnr(self):
        (self.out / "results.json").write_text('{"ours_4":{"PSNR":"Infinity","SSIM":1}}')
        self.assertEqual([], validate(self.out, 4))

    def test_rejects_invalid_scores(self):
        (self.out / "results.json").write_text('{"ours_4":{"PSNR":true,"SSIM":NaN}}')
        self.assertEqual(2, len(validate(self.out, 4)))


def png(width, height):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = struct.pack(">II5B", width, height, 8, 2, 0, 0, 0)
    data = zlib.compress(bytes((width * 3 + 1) * height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", data) + chunk(b"IEND", b"")


if __name__ == "__main__":
    unittest.main()
