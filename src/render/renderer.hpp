#ifndef INSTANTGS_RENDERER_HPP
#define INSTANTGS_RENDERER_HPP

#include "ply.hpp"

#include <string>
#include <vector>

struct camera {
    vec3 eye;
    vec3 target;
    vec3 up;
    int width = 0;
    int height = 0;
    float fov_y = 0.0f; // radians
    float fov_x = 0.0f; // radians; zero preserves aspect-derived horizontal FOV
    vec3 background;
};

struct rgb_image {
    int width = 0;
    int height = 0;
    std::vector<unsigned char> rgb;
};

struct GaussianGradient {
    vec3 color{};
    float opacity = 0.0f;
    vec3 mean{};
};

camera default_camera(const gaussian_cloud &cloud, int width, int height);
void fit_camera(const gaussian_cloud &cloud, camera &cam);
bool render_cloud(const gaussian_cloud &cloud, const camera &cam, rgb_image &out,
                  std::string &error);

// CPU reference VJP through alpha compositing and perspective-projected mean for
// activated RGB, opacity, and Gaussian mean. Covariance/scale/rotation/SH derivatives
// are not included.
bool backpropagate_composite_reference(const gaussian_cloud &cloud, const camera &cam,
                                       const std::vector<float> &pixel_gradient_chw,
                                       std::vector<GaussianGradient> &gradient,
                                       std::string &error);

#endif
