import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from setuptools import Extension, setup

here = Path(__file__).resolve().parent
# pip's build backend need not put the source directory on sys.path.
sys.path.insert(0, str(here))
from check_device import check_gpu, check_toolkit
windows = sys.platform == "win32"
prefix = Path(sys.prefix, "Library") if windows else Path(sys.prefix)
binary = prefix / "bin"
os.environ["PATH"] = str(binary) + os.pathsep + os.environ["PATH"]
if (binary / "nvcc.exe").is_file():
    os.environ["CUDA_HOME"] = str(prefix)
elif (binary / "x86_64-conda-linux-gnu-g++").is_file():
    os.environ["CC"] = str(binary / "x86_64-conda-linux-gnu-gcc")
    os.environ["CXX"] = str(binary / "x86_64-conda-linux-gnu-g++")
    if (binary / "nvcc").is_file():
        os.environ["CUDA_HOME"] = str(prefix)
        os.environ["CUDA_INC_PATH"] = str(prefix / "targets" / "x86_64-linux" / "include")

import torch
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CppExtension, CUDAExtension

# Compile one file per CPU, at most one per GiB of free memory (the largest needs 0.93 GiB). MAX_JOBS overrides it.
if windows:
    command = ("Add-Type -AssemblyName Microsoft.VisualBasic;"
               "(New-Object Microsoft.VisualBasic.Devices.ComputerInfo).AvailablePhysicalMemory / 1KB")
    free_kib, cpus = int(subprocess.check_output(["powershell", "-NoProfile", "-Command", command])), os.cpu_count()
    # Ninja learns from cl.exe which headers a file includes, but only in English: compile every file again.
    shutil.rmtree(here / "build", ignore_errors=True)
    # torch's exceptions keep their types only between equal pybind11 ids.
    compile_flags = ["/std:c++20", "/utf-8", f'/DPYBIND11_BUILD_ABI=\\"{torch._C._PYBIND11_BUILD_ABI}\\"']
    link_flags = ["/MANIFESTINPUT:viewer/utf8.manifest"]
    glfw, vulkan = "glfw3dll", "vulkan-1"
else:
    free_kib = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    cpus = len(os.sched_getaffinity(0))
    compile_flags, link_flags = ["-O3", "-ffp-contract=off"], ["-Wl,-rpath,$ORIGIN/../../../..", "-pthread"]
    glfw, vulkan = "glfw", "vulkan"
os.environ.setdefault("MAX_JOBS", str(max(1, min(cpus, free_kib // 1024**2))))

gpus = range(torch.cuda.device_count()) if torch.cuda.is_available() else []
capabilities = sorted({torch.cuda.get_device_capability(gpu) for gpu in gpus})
archs = os.environ.get("TORCH_CUDA_ARCH_LIST") or ";".join(f"{a}.{b}" for a, b in capabilities if a >= 8)
if not os.environ.get("TORCH_CUDA_ARCH_LIST") and archs and capabilities[0] < (8, 0):
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{archs}+PTX"  # torch alone would build for the old GPU too.
backend = os.environ.get("INSTANTGS_BACKEND", "cuda")
print(f"InstantGS backend: {backend}")
if backend == "cuda":
    try:
        check_gpu(torch)
        if not CUDA_HOME:
            sys.exit("CUDA Toolkit not found. Set CUDA_HOME to the toolkit containing bin/nvcc.")
        nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if windows else "nvcc")
        check_toolkit(subprocess.check_output([str(nvcc), "--version"], text=True), torch.version.cuda)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"CUDA build preflight failed: {error}. See cuda/README.md.")
# The CUDA viewer is opt-in, so headless machines need no GLFW or Vulkan. The Vulkan backend always builds it.
with_viewer = backend == "vulkan" or os.environ.get("INSTANTGS_BUILD_VIEWER") == "1"
package, viewer = Path("instantgs"), Path("viewer")
context_source, loader_source = package / backend / "interface/context.cpp", package / "interface/image_loader.cpp"
files = [path for path in (*package.rglob("*"), *viewer.glob("*"), *viewer.glob(f"{backend}/*"),
                           *viewer.glob("third_party/**/*")) if path.parts[1] not in {"cuda", "vulkan"} - {backend} and (with_viewer or path.parts[0] != "viewer")]
# Ninja starts jobs in this order: the CUDA files take longest.
sources = sorted((path.as_posix() for path in files
                  if path.suffix in {".cpp", ".cu"} and path not in (context_source, loader_source)),
                 key=lambda path: (path.endswith(".cpp"), path))
headers = sorted(str(path) for path in files if path.suffix in {".h", ".cuh"})
viewer_includes = [viewer, viewer / backend, viewer / "third_party/imgui"] if with_viewer else []
includes = [str(here / path) for path in (package, package / backend, *viewer_includes)]
macros = [("GLFW_INCLUDE_NONE", None), ("IMGUI_IMPL_GLFW_DISABLE_X11", None)] if with_viewer else []


class BuildWithViewer(BuildExtension):
    """One Ninja run compiles the extension and the viewer, which links the same rasterizer objects."""

    def build_extensions(self):
        root = os.path.abspath(self.build_temp)
        link = self.compiler.link_shared_object
        self.compiler.link_shared_object = lambda objects, *args, **options: link(
            [path for path in objects if not Path(path).is_relative_to(f"{root}/viewer")], *args, **options)
        super().build_extensions()

        destination = Path(self.build_lib, "instantgs/viewer")
        shared = (f"{viewer}/", f"instantgs/{backend}/rasterizer/", f"instantgs/{backend}/common/")
        objects = [f"{root}/{Path(path).with_suffix(self.compiler.obj_extension)}"
                   for path in sources if path.startswith(shared)]
        self.compiler.link_executable(objects, "instantgs-viewer", str(destination),
            libraries=[*runtime, glfw, vulkan], library_dirs=[str(prefix / "lib")],
            extra_postargs=link_flags, target_lang="c++")
        shutil.copytree(viewer / "third_party/inter", destination / "fonts", dirs_exist_ok=True)
        shutil.copy(viewer / "third_party/imgui/LICENSE.txt", destination / "ImGui-LICENSE.txt")
        (destination / "shaders").mkdir(exist_ok=True)
        for path in (*viewer.glob("shaders/*"), *viewer.glob(f"{backend}/*.comp")):
            subprocess.run(["glslang", "-V", path, "-o", destination / f"shaders/{path.name}.spv"], check=True)


class BuildWithKernels(BuildWithViewer):
    """Compiles the Slang kernels beside the package: each line of kernels.list is `source output [options]`,
    built with ` for VALUES` behind it once for each value in place of `*`."""

    def build_extensions(self):
        destination = Path(self.build_lib, "instantgs/spv")
        destination.mkdir(parents=True, exist_ok=True)
        slang = {path.name: path for path in files if path.suffix == ".slang"}
        folders = dict.fromkeys([package, package / backend, *(path.parent for path in slang.values())])
        common = [*(f"-I{folder}" for folder in folders), "-denorm-mode-fp16", "preserve"]

        def compile_kernel(line):
            source, output, *options = line.split()
            subprocess.run(["slangc", slang[source], *common, *options, "-target", "spirv",
                            "-entry", "main", "-stage", "compute", "-O2", "-o", destination / output], check=True)

        lines = [line.partition(" for ") for line in (package / backend / "kernels.list").read_text().splitlines()]
        list(ThreadPoolExecutor(int(os.environ["MAX_JOBS"])).map(
            compile_kernel, [kernel.replace("*", value) for kernel, _, values in lines
                             for value in values.split() or [""]]))
        super().build_extensions()


if backend == "cuda":
    build, runtime = BuildWithViewer if with_viewer else BuildExtension, ["cudart"]
    compile_flags += ["-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
                      "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"]
    extension = CUDAExtension(name="_instantgs", sources=sources, include_dirs=includes, define_macros=macros,
        library_dirs=[str(prefix / "lib")], depends=headers,
        extra_compile_args={"nvcc": ["-O3", "--expt-relaxed-constexpr"], "cxx": list(compile_flags)})
else:
    build, runtime = BuildWithKernels, [vulkan]
    extension = CppExtension(name="_instantgs", sources=sources, include_dirs=[*includes, str(prefix / "include")],
        define_macros=macros, depends=headers, extra_compile_args=list(compile_flags),
        libraries=list(runtime), library_dirs=[str(prefix / "lib")])
context_sources = [str(context_source), *map(str, (package / backend / "common").glob("*.cpp"))]
context = Extension("instantgs_context", sources=context_sources, language="c++",
                    include_dirs=list(extension.include_dirs), library_dirs=[str(prefix / "lib")],
                    libraries=runtime, extra_compile_args=list(compile_flags))
image_loader = Extension("instantgs_image_loader", sources=[str(loader_source)], language="c++",
                         include_dirs=list(extension.include_dirs), library_dirs=[str(prefix / "lib")],
                         libraries=["jpeg", "deflate"], extra_compile_args=list(compile_flags))
setup(name="instantgs", packages=["instantgs", *(["instantgs_viewer"] if with_viewer else [])],
      package_dir={"instantgs_viewer": "viewer"},
      entry_points={"console_scripts": ["instantgs-viewer=instantgs_viewer:main"] if with_viewer else []},
      ext_modules=[extension, context, image_loader], cmdclass={"build_ext": build})
