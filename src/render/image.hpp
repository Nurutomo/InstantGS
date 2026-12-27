#ifndef INSTANTGS_IMAGE_HPP
#define INSTANTGS_IMAGE_HPP

#include <cstdint>
#include <string>
#include <vector>

struct rgb_image;
bool load_image_rgb8(const std::string &path, rgb_image &out, std::string &error);
bool resize_rgb8(const rgb_image &src, int width, int height, rgb_image &out, std::string &error);
// Width-capped decode matching the original loader's 1600-pixel target.
bool load_scene_image_rgb8(const std::string &path, rgb_image &out, std::string &error,
                           int max_width = 1600);

// Writes an 8-bit RGB buffer as a PNG. Returns true on success.
bool write_png(const std::string &path, const unsigned char *rgb, int width, int height,
               std::string &error);

#endif
