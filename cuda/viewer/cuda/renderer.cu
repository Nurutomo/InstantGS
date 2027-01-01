#include "renderer.h"
#include <cuda_runtime.h>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>
#include "common/cuda.cuh"
#include "rasterizer/kernels.h"
#include "rasterizer/pairs.h"
#include "sh_rest_codes.h"

namespace {

constexpr int kPixelThreads = 256;

// A growth loses the contents.
struct Scratch {
    char* ptr = nullptr;
    size_t size = 0;
    char* grow(size_t n) {
        if (size < n) {
            requireCuda(cudaFree(std::exchange(ptr, nullptr)), "cudaFree");
            size = 0;
            requireCuda(cudaMalloc(&ptr, n), "cudaMalloc");
            size = n;
        }
        return ptr;
    }
    void upload(const void* host, size_t n) {
        if (n) requireCuda(cudaMemcpy(grow(n), host, n, cudaMemcpyHostToDevice), "cudaMemcpy");
    }
    template <class T>
    T* as() const { return reinterpret_cast<T*>(ptr); }
    ~Scratch() { if (ptr) cudaFree(ptr); }
};

}  // namespace

namespace igs {
struct Renderer::State {
    int P = 0;
    int degree = 0;
    const ModelFolder* folder = nullptr;
    Scratch pos_opacity, dc, sh, scale, rot;
    Scratch geom, binning, img, sample;
    pair_capacity::PairReplayState pair_replay;
    Scratch block_bounds;
    Scratch rgb;   // the inference forward's CHW RGB8 image, expanded into the target
    float display_scale = 1;
    Scratch own_scale;
    struct Pending {
        int slot = -1;
        unsigned char* rgba = nullptr;
        size_t pitch = 0;
        int w = 0, h = 0;
        IgsCamera cam{};
        float scale = 1;
        cudaStream_t stream = nullptr;
    };
    static constexpr int kMaxPending = 2;
    Pending pending[kMaxPending];
    int n_pending = 0;

    void compute_bounds(cudaStream_t s);
    void expand(const Pending& p);
    void set_scale(const Pending& p);
    void draw(Pending& p, bool deferred);
};

// The CHW RGB8 image (planes W * H bytes apart) as opaque RGBA8 rows pitch bytes apart.
__global__ void __launch_bounds__(kPixelThreads) expandRGBA8(
    const unsigned char* __restrict__ rgb, unsigned char* __restrict__ rgba, size_t pitch, int W, int H) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    if (x >= W) return;
    const size_t plane = (size_t)W * H, pixel = (size_t)y * W + x;
    reinterpret_cast<uchar4*>(rgba + y * pitch)[x] =
        make_uchar4(rgb[pixel], rgb[plane + pixel], rgb[2 * plane + pixel], 255);
}

// PLY stores logarithmic radii. Always start from the original values so dragging is reversible.
__global__ void __launch_bounds__(kPixelThreads) adjustScale(
    const float* __restrict__ source, float* __restrict__ result, int count, float delta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) result[i] = source[i] + delta;
}

void Renderer::State::compute_bounds(cudaStream_t s) {
    using CudaRasterizer::BlockBounds;
    CudaRasterizer::computeBlockBounds(P, pos_opacity.as<float4>(), scale.as<float>(),
        reinterpret_cast<BlockBounds*>(block_bounds.grow(exponentBlocks<size_t>(P) * sizeof(BlockBounds))), s);
}

Renderer::~Renderer() = default;

Renderer::Renderer(const ModelFolder& model, const PlyGaussians& g, int device) {
    requireCuda(cudaSetDevice(device), "cudaSetDevice");
    state_ = std::make_unique<State>();  // It takes memory on the device.
    auto* r = state_.get();
    r->P = (int)g.count;
    r->degree = g.sh_degree;
    r->folder = &model;
    FORWARD::loadRenderKernels();
    loadKernels("viewer kernel load", expandRGBA8, adjustScale);

    const size_t P = (size_t)r->P;
    const std::vector<signed char> sh = sh_rest_records(g);
    std::vector<float4> pos_opacity(P);
    for (size_t i = 0; i < P; ++i)
        pos_opacity[i] = {g.xyz[3 * i], g.xyz[3 * i + 1], g.xyz[3 * i + 2], g.opacity[i]};
    r->pos_opacity.upload(pos_opacity.data(), P * sizeof(float4));
    r->scale.upload(g.scale.data(), 3 * P * sizeof(float));
    r->rot.upload(g.rotation.data(), 4 * P * sizeof(float));
    r->dc.upload(g.f_dc.data(), 3 * P * sizeof(float));
    r->sh.upload(sh.data(), sh.size());
    r->compute_bounds(nullptr);
    requireCuda(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
}

void Renderer::State::expand(const Pending& p) {
    launch_graph::launchKernel(p.stream, expandRGBA8, dim3(blocksFor(p.w, kPixelThreads), p.h), kPixelThreads, 0,
                               rgb.as<const unsigned char>(), p.rgba, p.pitch, p.w, p.h);
}

void Renderer::State::set_scale(const Pending& p) {
    if (p.scale == display_scale || !P) return;
    display_scale = p.scale;
    const int n = 3 * P;
    const bool first = !own_scale.ptr;
    own_scale.grow(n * sizeof(float));
    if (first)
        requireCuda(cudaMemcpyAsync(own_scale.ptr, scale.ptr, n * sizeof(float), cudaMemcpyDeviceToDevice, p.stream),
                    "cudaMemcpyAsync");
    launch_graph::launchKernel(p.stream, adjustScale, blocksFor(n, kPixelThreads), kPixelThreads, 0,
                               own_scale.as<const float>(), scale.as<float>(), n, std::log(p.scale));
    compute_bounds(p.stream);
}

void Renderer::State::draw(Pending& p, bool deferred) {
    set_scale(p);
    using CudaRasterizer::Rasterizer;
    const Rasterizer::ResizeBuffers buffers{
        [this](size_t n) { return geom.grow(n); }, [this](size_t n) {
             if (binning.size < n) pair_replay.zeroed_tiles = 0;
             return binning.grow(n);
         },
         [this](size_t n) { return img.grow(n); }, [this](size_t n) { return sample.grow(n); }, pair_replay};
    const CudaRasterizer::Cameras cams{
        1, p.cam.view, p.cam.campos, &p.cam.tan_fovx, &p.cam.tan_fovy, {},
        (float)folder->cameras_extent};
    const Rasterizer::GaussianInputs scene{
        P, degree, pos_opacity.as<float4>(), dc.as<vec3>(), sh.as<signed char>(), scale.as<vec3>(),
        rot.as<float4>(), (float)folder->compact_box_mult, block_bounds.as<CudaRasterizer::BlockBounds>()};
    const CudaRasterizer::ImageSettings image{p.w, p.h, folder->background.data()};
    void* const pixels = rgb.grow(3 * (size_t)p.w * p.h);
    if (P == 0)  // One value for every channel: the background is black or white.
        requireCuda(cudaMemsetAsync(pixels, std::lround(255 * folder->background[0]), 3 * (size_t)p.w * p.h,
                                    p.stream), "cudaMemsetAsync");
    else if (deferred)
        p.slot = CudaRasterizer::renderDraw(FORWARD::Variant::kRender, buffers, cams, scene, image, pixels, p.stream);
    else
        Rasterizer::forwardRender(FORWARD::Variant::kRender, buffers, cams, scene, image, pixels, p.stream);
    expand(p);
}

void Renderer::render(const SharedImage& target, int width, int height, RenderQueue& queue, const IgsCamera& camera,
                      float scale) {
    auto* r = state_.get();
    State::Pending p{-1, static_cast<unsigned char*>(target.cuda_ptr), target.pitch, width, height, camera, scale,
                     queue.stream};
    r->draw(p, true);
    r->pending[r->n_pending++] = p;
}

bool Renderer::resolve() {
    auto* r = state_.get();
    if (!r->n_pending) return false;
    auto p = r->pending[0];
    if (--r->n_pending) r->pending[0] = r->pending[1];
    if (p.slot < 0 || !r->pair_replay.pairs.consumeDraw(p.slot)) return false;
    r->draw(p, false);
    return true;
}
}  // namespace igs
