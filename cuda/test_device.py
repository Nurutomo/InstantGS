"""CPU-only regression tests for the CUDA preflight."""
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

if __package__:
    from . import check_device
else:
    import check_device


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.torch = Mock()
        self.torch.version.cuda = '12.8'
        self.cuda = self.torch.cuda
        self.cuda.device_count.return_value = 1
        self.cuda.get_device_name.return_value = 'A100'
        self.cuda.get_device_capability.return_value = (8, 0)

    def test_no_gpu(self):
        self.cuda.device_count.return_value = 0
        with self.assertRaisesRegex(RuntimeError, 'No visible'):
            check_device.check_gpu(self.torch)

    @patch.dict(os.environ, TORCH_CUDA_ARCH_LIST='8.0+PTX')
    def test_override_cannot_hide_t4(self):
        self.cuda.device_count.return_value = 2
        self.cuda.get_device_name.side_effect = ['A100', 'Tesla T4']
        self.cuda.get_device_capability.side_effect = [(8, 0), (7, 5)]
        with self.assertRaisesRegex(RuntimeError, 'Tesla T4.*7.5.*8.0'):
            check_device.check_gpu(self.torch)

    def test_ampere(self):
        check_device.check_gpu(self.torch)

    def test_toolkit(self):
        for version in ('12.2', '11.8'):
            with self.assertRaisesRegex(RuntimeError, '12.3'):
                check_device.check_toolkit(f'CUDA compilation tools, release {version}, V{version}.0', '12.8')
        check_device.check_toolkit('release 12.9, V12.9.1', '12.8')
        with self.assertRaisesRegex(RuntimeError, 'PyTorch'):
            check_device.check_toolkit('release 12.8, V12.8.0', '13.0')

    @patch.dict(os.environ, TORCH_CUDA_ARCH_LIST='8.0')
    def test_setup_defaults_to_headless_and_checks_actual_gpu(self):
        os.environ.pop('INSTANTGS_BUILD_VIEWER', None)
        root = Path(__file__).resolve().parent
        cpp = SimpleNamespace(BuildExtension=object, CppExtension=SimpleNamespace, CUDAExtension=SimpleNamespace, CUDA_HOME='/cuda')
        setup = Mock()
        modules = {'torch': self.torch, 'torch.utils.cpp_extension': cpp,
                   'setuptools': SimpleNamespace(setup=setup, Extension=Mock())}
        with patch.dict(sys.modules, modules), patch.object(sys, 'path', sys.path.copy()), \
                patch('subprocess.check_output', return_value='release 12.8, V12.8.0'):
            cwd = Path.cwd()
            self.addCleanup(os.chdir, cwd)
            os.chdir(root)
            runpy.run_path(str(root / 'setup.py'))
            config = setup.call_args.kwargs
            self.assertFalse(config['entry_points']['console_scripts'])
            extension, context, loader = config['ext_modules']
            self.assertIn('instantgs/cuda/rasterizer/backward.cu', extension.sources)
            self.assertNotIn('viewer/', repr(vars(extension)))
            self.cuda.get_device_name.return_value = 'T4'
            self.cuda.get_device_capability.return_value = (7, 5)
            with self.assertRaisesRegex(SystemExit, 'T4.*7.5'):
                runpy.run_path(str(root / 'setup.py'))

    def test_built_rejects_missing_extension(self):
        with patch.dict(sys.modules, {'_instantgs': None}):
            with self.assertRaises(ImportError):
                check_device.check_built(self.torch)

    def test_built_rejects_unlaunchable_kernel(self):
        native = Mock()
        native.gaussian_model.point_cloud_parameters.side_effect = RuntimeError('no kernel image')
        with patch.dict(sys.modules, {'_instantgs': native, 'instantgs': Mock(),
                                     'numpy': Mock(), 'PIL': Mock(),
                                     'instantgs_context': Mock(), 'instantgs_image_loader': Mock()}):
            with self.assertRaisesRegex(RuntimeError, 'no kernel image'):
                check_device.check_built(self.torch)


if __name__ == '__main__':
    unittest.main()
