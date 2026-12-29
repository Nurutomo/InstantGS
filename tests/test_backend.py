"""Hardware-independent tests for the common launcher. Run from the repository root."""
import json
from contextlib import nullcontext
import runpy
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class BackendTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cuda = self.root / 'cuda'
        self.cuda.mkdir()
        shutil.copy(ROOT / 'backend.py', self.root)
        self.data = self.root / 'scene with spaces'
        self.data.mkdir()
        self.out = self.root / 'model with spaces'
        for name in ('check_device.py', 'train.py', 'render.py'):
            (self.cuda / name).write_text(
                'import json,sys\nwith open("calls", "a") as f: print(json.dumps(sys.argv),file=f)\n')

    def launch(self, *flags):
        return subprocess.run([sys.executable, 'backend.py', 'train', self.data.name,
                               '--model-path', self.out.name, *flags], cwd=self.root,
                              capture_output=True, text=True)

    def test_cuda_probes_before_training_and_scores_saved_checkpoint(self):
        result = self.launch('--backend', 'cuda', '--eval', '--export-images', '--images', 'images_8')
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = [json.loads(line) for line in (self.cuda / 'calls').read_text().splitlines()]
        self.assertEqual([Path(c[0]).name for c in calls], ['check_device.py', 'train.py', 'render.py'])
        self.assertIn('--built', calls[0])
        self.assertIn(str(self.data), calls[1])
        self.assertIn('images_8', calls[1])
        self.assertIn('--eval', calls[1])
        self.assertNotIn('--metrics_only', calls[1])
        self.assertIn('--skip_lpips', calls[2])
        self.assertNotIn('--skip_metrics', calls[2])
        for cmd in calls[1:]:
            self.assertIn(str(self.out), cmd)
            self.assertIn('1000', cmd)

    def test_short_cuda_schedule_and_metrics_without_pngs(self):
        result = self.launch('--backend', 'cuda', '--iterations', '12', '--eval')
        self.assertEqual(result.returncode, 0, result.stderr)
        _, train, render = [json.loads(line) for line in (self.cuda / 'calls').read_text().splitlines()]
        self.assertIn('--prune_iterations', train)
        self.assertIn('--res_downscales', train)
        self.assertIn('--scores_only', render)

    def test_failed_cuda_probe_stops(self):
        (self.cuda / 'check_device.py').write_text('raise SystemExit(7)\n')
        self.assertEqual(self.launch('--backend', 'cuda').returncode, 7)
        self.assertFalse((self.cuda / 'calls').exists())

    def test_no_implicit_or_cross_backend_fallback(self):
        for flags in [(), ('--backend', 'unknown'), ('--backend', 'vulkan'), ('--backend', 'cpu')]:
            self.assertNotEqual(self.launch(*flags).returncode, 0)
        self.assertFalse((self.cuda / 'calls').exists())

    def test_refuses_existing_output(self):
        self.out.mkdir()
        (self.out / 'results.json').write_text('keep')
        self.assertNotEqual(self.launch('--backend', 'cuda').returncode, 0)
        self.assertFalse((self.cuda / 'calls').exists())
        self.assertEqual((self.out / 'results.json').read_text(), 'keep')


class RenderOptionsTest(unittest.TestCase):
    def test_scoring_does_not_require_lpips_or_write_unrequested_frames(self):
        modules = {name: Mock() for name in ('torch', 'scene', 'instantgs', 'utils.image_utils',
                                             'utils.scene_manager', 'arguments')}
        modules['torch'].no_grad.side_effect = nullcontext
        scene = modules['scene'].Scene.return_value
        scene.loaded_iter = 1000
        scene.model_path = 'out'
        scene.get_test_cameras.return_value = [SimpleNamespace(image_name=x) for x in ('b', 'a')]
        args = SimpleNamespace(skip_test=False, skip_metrics=False, skip_lpips=True, model_path='out',
                               iteration=1000, compact_box_mult=1, fp16_image=False, render_train=False,
                               quiet=True, eval=True)
        with patch.dict(sys.modules, modules), patch.object(sys, 'path', [str(ROOT / 'cuda'), *sys.path]):
            render = runpy.run_path(str(ROOT / 'cuda/render.py'))['render_sets']
            frames = Mock(return_value=(['00000.png', '00001.png'], [1, 1]))
            with patch.dict(render.__globals__, render_set=frames, report_fps=Mock(), report_test_scores=Mock()):
                for args.scores_only in (True, False):
                    render(args, Mock())
                    views, _, folder, _, metrics = frames.call_args.args
                    self.assertEqual([v.image_name for v in views], ['a', 'b'])
                    self.assertEqual(folder, None if args.scores_only else str(Path('out/test/ours_1000')))
                    self.assertIsNotNone(metrics)
            modules['utils.image_utils'].load_lpips.assert_not_called()
            modules['utils.image_utils'].preload_lpips.assert_not_called()


if __name__ == '__main__':
    unittest.main()
