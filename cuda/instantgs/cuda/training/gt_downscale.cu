#include "training/gt_downscale.h"
#include "common/math.cuh"

__shared__ float rows_x[kDownscaleTileRows][kDownscaleTileW];
#include "training/downscale_tile.h"

__global__ void __launch_bounds__(kDownscaleThreads) gtDownscaleCUDA(const __grid_constant__ DownscaleArgs args)
{
	downscaleTile(args, {(int)blockIdx.x, (int)blockIdx.y, (int)blockIdx.z}, threadIdx.x);
}

void gtDownscale(const DownscaleArgs& args, cudaStream_t stream)
{
	const dim3 tiles(blocksFor(args.sizes.out_w, kDownscaleTileW), blocksFor(args.sizes.out_h, args.sizes.tile_h), 3);
	launch_graph::launchKernel(stream, gtDownscaleCUDA, tiles, kDownscaleThreads, 0, args);
}
