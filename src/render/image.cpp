#include "image.hpp"
#include "renderer.hpp"

#include <jpeglib.h>
#include <png.h>

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace {

bool fail(std::string &error, const char *message) {
    error = message;
    return false;
}

bool load_png(FILE *file, rgb_image &out, std::string &error) {
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) return fail(error, "not enough memory for PNG decoder");
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_read_struct(&png, nullptr, nullptr);
        return fail(error, "not enough memory for PNG metadata");
    }
    unsigned char *row = nullptr;
    jmp_buf *jmp = png_set_longjmp_fn(png, longjmp, sizeof(jmp_buf));
    if (!jmp || setjmp(*jmp)) {
        std::free(row);
        out.rgb.clear();
        png_destroy_read_struct(&png, &info, nullptr);
        return fail(error, "failed to decode PNG image");
    }
    png_init_io(png, file);
    png_read_info(png, info);
    png_uint_32 width = 0, height = 0;
    int bit_depth = 0, color_type = 0;
    png_get_IHDR(png, info, &width, &height, &bit_depth, &color_type, nullptr, nullptr, nullptr);
    if (width == 0 || height == 0 || width > 16384 || height > 16384) {
        png_destroy_read_struct(&png, &info, nullptr);
        return fail(error, "image dimensions must be between 1 and 16384");
    }
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8)
        png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA)
        png_set_gray_to_rgb(png);
    if (bit_depth == 16) png_set_strip_16(png);
    png_set_strip_alpha(png);
    png_set_interlace_handling(png);
    png_read_update_info(png, info);
    if (png_get_channels(png, info) != 3) {
        png_destroy_read_struct(&png, &info, nullptr);
        return fail(error, "unsupported PNG channel layout");
    }
    const std::size_t row_bytes = png_get_rowbytes(png, info);
    if (row_bytes != static_cast<std::size_t>(width) * 3) {
        png_destroy_read_struct(&png, &info, nullptr);
        return fail(error, "unsupported PNG row layout");
    }
    out.width = static_cast<int>(width);
    out.height = static_cast<int>(height);
    out.rgb.resize(row_bytes * static_cast<std::size_t>(height));
    row = static_cast<unsigned char *>(std::malloc(row_bytes));
    if (!row) {
        out.rgb.clear();
        png_destroy_read_struct(&png, &info, nullptr);
        return fail(error, "not enough memory for PNG decoding");
    }
    for (png_uint_32 y = 0; y < height; ++y) {
        png_read_row(png, row, nullptr);
        std::memcpy(out.rgb.data() + static_cast<std::size_t>(y) * row_bytes, row, row_bytes);
    }
    png_read_end(png, nullptr);
    std::free(row);
    png_destroy_read_struct(&png, &info, nullptr);
    return true;
}

struct JpegErrorManager {
    jpeg_error_mgr base;
    jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
};

void jpeg_error_exit(j_common_ptr cinfo) {
    JpegErrorManager *manager = reinterpret_cast<JpegErrorManager *>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, manager->message);
    longjmp(manager->jump, 1);
}

void jpeg_silence_message(j_common_ptr, int) {}

bool load_jpeg(FILE *file, rgb_image &out, std::string &error) {
    jpeg_decompress_struct decoder{};
    JpegErrorManager manager{};
    decoder.err = jpeg_std_error(&manager.base);
    manager.base.error_exit = jpeg_error_exit;
    manager.base.emit_message = jpeg_silence_message;
    unsigned char *row = nullptr;
    if (setjmp(manager.jump)) {
        std::free(row);
        out.rgb.clear();
        // The decoder may not be fully created when the error jumps.
        return fail(error, "failed to decode JPEG image");
    }
    jpeg_create_decompress(&decoder);
    jpeg_stdio_src(&decoder, file);
    if (jpeg_read_header(&decoder, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&decoder);
        return fail(error, "invalid JPEG header");
    }
    if (decoder.jpeg_color_space == JCS_CMYK || decoder.jpeg_color_space == JCS_YCCK) {
        jpeg_destroy_decompress(&decoder);
        return fail(error, "CMYK JPEG images are unsupported");
    }
    decoder.out_color_space = JCS_RGB;
    if (decoder.image_width == 0 || decoder.image_height == 0 ||
        decoder.image_width > 16384 || decoder.image_height > 16384) {
        jpeg_destroy_decompress(&decoder);
        return fail(error, "image dimensions must be between 1 and 16384");
    }
    jpeg_start_decompress(&decoder);
    const std::size_t row_bytes = static_cast<std::size_t>(decoder.output_width) * 3;
    out.width = static_cast<int>(decoder.output_width);
    out.height = static_cast<int>(decoder.output_height);
    out.rgb.resize(row_bytes * static_cast<std::size_t>(out.height));
    row = static_cast<unsigned char *>(std::malloc(row_bytes));
    if (!row) {
        out.rgb.clear();
        jpeg_destroy_decompress(&decoder);
        return fail(error, "not enough memory for JPEG decoding");
    }
    JSAMPROW scanlines[1] = {row};
    while (decoder.output_scanline < decoder.output_height) {
        const int y = static_cast<int>(decoder.output_scanline);
        jpeg_read_scanlines(&decoder, scanlines, 1);
        std::memcpy(out.rgb.data() + static_cast<std::size_t>(y) * row_bytes, row, row_bytes);
    }
    jpeg_finish_decompress(&decoder);
    std::free(row);
    jpeg_destroy_decompress(&decoder);
    return true;
}

} // namespace

bool load_image_rgb8(const std::string &path, rgb_image &out, std::string &error) {
    out.width = 0;
    out.height = 0;
    out.rgb.clear();
    if (path.empty()) return fail(error, "invalid image path");
    std::ifstream probe(path, std::ios::binary);
    if (!probe) {
        error = path + ": cannot open file";
        return false;
    }
    unsigned char magic[8] = {};
    probe.read(reinterpret_cast<char *>(magic), 8);
    const std::streamsize read = probe.gcount();
    probe.close();
    FILE *file = std::fopen(path.c_str(), "rb");
    if (!file) {
        error = path + ": cannot open file";
        return false;
    }
    bool ok = false;
    if (read >= 8 && png_sig_cmp(magic, 0, 8) == 0) {
        ok = load_png(file, out, error);
    } else if (read >= 2 && magic[0] == 0xFF && magic[1] == 0xD8) {
        ok = load_jpeg(file, out, error);
    } else {
        fail(error, "unsupported image format (expected PNG or JPEG)");
    }
    std::fclose(file);
    if (!ok) {
        out.width = 0;
        out.height = 0;
        out.rgb.clear();
    }
    return ok;
}

bool resize_rgb8(const rgb_image &src, int width, int height, rgb_image &out,
                 std::string &error) {
    if (width <= 0 || height <= 0) return fail(error, "resize dimensions must be positive");
    if (width > 16384 || height > 16384) return fail(error, "resize dimensions are too large");
    if (src.width <= 0 || src.height <= 0 ||
        src.rgb.size() != static_cast<std::size_t>(src.width) * src.height * 3)
        return fail(error, "source image dimensions are invalid");
    out.width = width;
    out.height = height;
    if (width == src.width && height == src.height) {
        out.rgb = src.rgb;
        return true;
    }
    out.rgb.resize(static_cast<std::size_t>(width) * height * 3);
    const auto sample = [&](int x, int y, int c) -> float {
        const std::size_t index = (static_cast<std::size_t>(y) * src.width + x) * 3 + c;
        return static_cast<float>(src.rgb[index]);
    };
    for (int y = 0; y < height; ++y) {
        const float sy = std::min(std::max((y + 0.5f) * src.height / height - 0.5f, 0.0f),
                                  static_cast<float>(src.height - 1));
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(y0 + 1, src.height - 1);
        const float wy = sy - y0;
        for (int x = 0; x < width; ++x) {
            const float sx = std::min(std::max((x + 0.5f) * src.width / width - 0.5f, 0.0f),
                                      static_cast<float>(src.width - 1));
            const int x0 = static_cast<int>(sx);
            const int x1 = std::min(x0 + 1, src.width - 1);
            const float wx = sx - x0;
            for (int c = 0; c < 3; ++c) {
                const float top = sample(x0, y0, c) * (1.0f - wx) + sample(x1, y0, c) * wx;
                const float bottom = sample(x0, y1, c) * (1.0f - wx) + sample(x1, y1, c) * wx;
                const float value = top * (1.0f - wy) + bottom * wy;
                out.rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c] =
                    static_cast<unsigned char>(std::min(std::max(value, 0.0f), 255.0f) + 0.5f);
            }
        }
    }
    return true;
}

bool load_scene_image_rgb8(const std::string &path, rgb_image &out, std::string &error,
                           int max_width) {
    if (max_width <= 0 || max_width > 16384)
        return fail(error, "maximum image width must be between 1 and 16384");
    rgb_image decoded;
    if (!load_image_rgb8(path, decoded, error)) return false;
    if (decoded.width <= max_width) {
        out = std::move(decoded);
        return true;
    }
    const double scale = static_cast<double>(decoded.width) / max_width;
    const int width = static_cast<int>(decoded.width / scale);
    const int height = std::max(1, static_cast<int>(decoded.height / scale));
    return resize_rgb8(decoded, width, height, out, error);
}

bool write_png(const std::string &path, const unsigned char *rgb, int width, int height,
               std::string &error) {
    if (path.empty() || !rgb) return fail(error, "invalid PNG write arguments");
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384)
        return fail(error, "image size must be between 1 and 16384 pixels");

    const std::size_t row_bytes = static_cast<std::size_t>(width) * 3;
    if (static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / row_bytes)
        return fail(error, "image is too large");

    FILE *file = std::fopen(path.c_str(), "wb");
    if (!file) {
        error = "cannot open " + path + ": " + std::strerror(errno);
        return false;
    }

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) {
        std::fclose(file);
        return fail(error, "not enough memory for PNG writer");
    }
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_write_struct(&png, nullptr);
        std::fclose(file);
        return fail(error, "not enough memory for PNG metadata");
    }

    jmp_buf *jmp = png_set_longjmp_fn(png, longjmp, sizeof(jmp_buf));
    if (!jmp) {
        png_destroy_write_struct(&png, &info);
        std::fclose(file);
        std::remove(path.c_str());
        return fail(error, "failed to initialize PNG error handling");
    }
    if (setjmp(*jmp)) {
        png_destroy_write_struct(&png, &info);
        std::fclose(file);
        std::remove(path.c_str());
        return fail(error, "failed to write PNG image");
    }

    png_init_io(png, file);
    png_set_IHDR(png, info, static_cast<png_uint_32>(width), static_cast<png_uint_32>(height), 8,
                 PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
                 PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    for (int y = 0; y < height; ++y) {
        png_write_row(png, reinterpret_cast<png_const_bytep>(rgb +
                                                             static_cast<std::size_t>(y) * row_bytes));
    }
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    if (std::fclose(file) != 0) {
        std::remove(path.c_str());
        return fail(error, "failed to close PNG file");
    }
    return true;
}
