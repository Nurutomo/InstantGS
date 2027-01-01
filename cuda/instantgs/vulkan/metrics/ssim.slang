#include "mean_parts.slang"
#include "metric_images.slang"

static const int kRadius = 5;
static const float kTaps[2 * kRadius + 1] = {
    0.00102838012f, 0.00759875821f, 0.0360007733f, 0.109360687f, 0.213005528f, 0.266011715f,
    0.213005528f, 0.109360687f, 0.0360007733f, 0.00759875821f, 0.00102838012f};

struct LocalMeans
{
    float2 images;
    float3 products;  // Of the first image, of the second one, of both.
    [mutating] void add(float tap, LocalMeans value)
    {
        images = fma(float2(tap), value.images, images);
        products = fma(float3(tap), value.products, products);
    }
};

LocalMeans localMeans(int3 pixel)
{
    const int width = int(args.width), height = int(args.height);
    const int2 corner = pixel.xy - kRadius;
    const int2 first = max(corner, 0), last = min(pixel.xy + kRadius, int2(width, height) - 1);
    LocalMeans means = {};
    for (int y = first.y; y <= last.y; ++y)
    {
        LocalMeans row = {};
        for (int x = first.x; x <= last.x; ++x)
        {
            const float2 v = imageValues(uint((pixel.z * height + y) * width + x));
            row.add(kTaps[x - corner.x], { v, v.xyx * v.xyy });
        }
        means.add(kTaps[y - corner.y], row);
    }
    return means;
}

float pixelValue(uint3 pixel)
{
    const LocalMeans means = localMeans(int3(pixel));
    const float3 mu = means.images.xyx * means.images.xyy, sigma = means.products - mu;
    const float numerator = (2.0f * mu.z + kSsimC1) * (2.0f * sigma.z + kSsimC2);
    const float denominator = (mu.x + mu.y + kSsimC1) * (sigma.x + sigma.y + kSsimC2);
    return numerator / denominator;
}
