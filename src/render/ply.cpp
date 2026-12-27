#include "ply.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kMaxHeaderBytes = 1024 * 1024;
constexpr std::size_t kMaxLineLength = 4096;
constexpr std::size_t kMaxElements = 16;
constexpr std::size_t kMaxProperties = 128;

struct Property {
    std::string name;
    char type = 0; // 'f' float, 'c' int8, 'u' uint8
    std::size_t offset = 0;
};

struct Element {
    std::string name;
    std::size_t count = 0;
    std::vector<Property> props;
    std::size_t stride = 0;
    std::size_t data_offset = 0;
};

bool fail(std::string &error, const std::string &message) {
    error = message;
    return false;
}

bool parse_count(const std::string &text, std::size_t &out) {
    if (text.empty() || text[0] == '-') return false;
    try {
        std::size_t consumed = 0;
        unsigned long long value = std::stoull(text, &consumed, 10);
        if (consumed != text.size() || value > std::numeric_limits<std::size_t>::max()) return false;
        out = static_cast<std::size_t>(value);
        return true;
    } catch (...) {
        return false;
    }
}

bool read_line(std::ifstream &in, std::string &line) {
    line.clear();
    char c = 0;
    while (in.get(c)) {
        if (c == '\n') return !line.empty() && line.back() == '\r' ? (line.pop_back(), true) : true;
        if (line.size() >= kMaxLineLength) return false;
        line.push_back(c);
    }
    return !line.empty() && line.back() == '\r' ? (line.pop_back(), true) : !line.empty();
}

bool read_f32(std::ifstream &in, float &out) {
    unsigned char b[4];
    if (!in.read(reinterpret_cast<char *>(b), 4)) return false;
    const std::uint32_t bits = static_cast<std::uint32_t>(b[0]) |
                               (static_cast<std::uint32_t>(b[1]) << 8) |
                               (static_cast<std::uint32_t>(b[2]) << 16) |
                               (static_cast<std::uint32_t>(b[3]) << 24);
    std::memcpy(&out, &bits, sizeof out);
    return std::isfinite(out);
}

bool read_property(std::ifstream &in, char type, float &out) {
    if (type == 'f') return read_f32(in, out);
    unsigned char byte = 0;
    if (!in.read(reinterpret_cast<char *>(&byte), 1)) return false;
    out = type == 'c' ? static_cast<float>(static_cast<std::int8_t>(byte))
                      : static_cast<float>(byte);
    return std::isfinite(out);
}

const Property *find_prop(const Element &e, const char *name) {
    for (const Property &p : e.props)
        if (p.name == name) return &p;
    return nullptr;
}

} // namespace

bool ply_load_gaussians(const std::string &path, gaussian_cloud &out, std::string &error) {
    out.items.clear();
    out.sh_rest.clear();
    out.sh_rest_exponent.clear();
    out.raw_dc.clear();
    out.raw_opacity.clear();
    out.raw_scale.clear();
    out.raw_rotation.clear();
    if (path.empty()) return fail(error, "invalid PLY load arguments");

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = path + ": cannot open file";
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff end_pos = in.tellg();
    if (end_pos < 0) return fail(error, "cannot determine PLY file size");
    const std::size_t file_size = static_cast<std::size_t>(end_pos);
    in.seekg(0, std::ios::beg);

    std::string line;
    if (!read_line(in, line) || line != "ply") return fail(error, "not a PLY file");
    if (!read_line(in, line) || line != "format binary_little_endian 1.0")
        return fail(error, "PLY must use binary_little_endian 1.0 format");

    std::size_t header_bytes = 0;
    std::vector<Element> elements;
    std::size_t payload_start = 0;
    bool ended = false;
    while (read_line(in, line)) {
        header_bytes += line.size() + 1;
        if (header_bytes > kMaxHeaderBytes) return fail(error, "PLY header exceeds 1 MiB");

        std::istringstream fields(line);
        std::string kind;
        if (!(fields >> kind)) continue;
        if (kind == "comment" || kind == "obj_info") continue;
        if (kind == "end_header") {
            std::string extra;
            if (fields >> extra) return fail(error, "unexpected tokens after end_header");
            ended = true;
            payload_start = static_cast<std::size_t>(in.tellg());
            break;
        }
        if (kind == "element") {
            std::string name, count_text, extra;
            if (!(fields >> name >> count_text) || (fields >> extra) || name.empty() ||
                elements.size() == kMaxElements)
                return fail(error, "invalid or unsupported PLY element");
            std::size_t count = 0;
            if (!parse_count(count_text, count))
                return fail(error, "invalid or unsupported PLY element");
            for (const Element &other : elements)
                if (other.name == name) return fail(error, "duplicate PLY element");
            Element e;
            e.name = name;
            e.count = count;
            elements.push_back(e);
            continue;
        }
        if (kind == "property") {
            std::string type_text, name, extra;
            if (!(fields >> type_text >> name) || (fields >> extra) || name.empty() ||
                elements.empty() || elements.back().props.size() == kMaxProperties)
                return fail(error, "invalid or unsupported PLY property");
            Element &e = elements.back();
            Property p;
            p.name = name;
            if (type_text == "float" || type_text == "float32")
                p.type = 'f';
            else if (type_text == "char" || type_text == "int8")
                p.type = 'c';
            else if (type_text == "uchar" || type_text == "uint8")
                p.type = 'u';
            else
                return fail(error, "PLY list and non-float properties are unsupported");
            p.offset = e.stride;
            e.stride += p.type == 'f' ? 4 : 1;
            e.props.push_back(p);
            continue;
        }
        return fail(error, "unsupported PLY header entry");
    }
    if (!ended || elements.empty()) return fail(error, "PLY header is incomplete");
    if (payload_start > file_size) return fail(error, "PLY header is incomplete");

    std::size_t cursor = payload_start;
    for (Element &e : elements) {
        e.data_offset = cursor;
        if ((e.count && !e.stride) ||
            e.count > (std::numeric_limits<std::size_t>::max() - cursor) / (e.stride ? e.stride : 1))
            return fail(error, "PLY element size is invalid or too large");
        const std::size_t bytes = e.count * e.stride;
        if (bytes > file_size - cursor)
            return fail(error, "PLY element data is truncated or too large");
        cursor += bytes;
    }

    const Element *vertex = nullptr;
    const Element *exponent = nullptr;
    for (const Element &e : elements) {
        if (e.name == "vertex") vertex = &e;
        if (e.name == "f_rest_exponent") exponent = &e;
    }
    if (!vertex || !vertex->stride || !vertex->count ||
        vertex->count > std::numeric_limits<std::size_t>::max() / sizeof(gaussian))
        return fail(error, "PLY must contain at least one vertex");

    const Property *pos[3] = {find_prop(*vertex, "x"), find_prop(*vertex, "y"),
                              find_prop(*vertex, "z")};
    const Property *dc[3] = {find_prop(*vertex, "f_dc_0"), find_prop(*vertex, "f_dc_1"),
                             find_prop(*vertex, "f_dc_2")};
    const Property *opacity = find_prop(*vertex, "opacity");
    const Property *scale[3] = {find_prop(*vertex, "scale_0"), find_prop(*vertex, "scale_1"),
                                find_prop(*vertex, "scale_2")};
    const Property *rot[4] = {find_prop(*vertex, "rot_0"), find_prop(*vertex, "rot_1"),
                              find_prop(*vertex, "rot_2"), find_prop(*vertex, "rot_3")};
    for (int i = 0; i < 3; ++i) {
        if (!pos[i] || pos[i]->type != 'f' || !dc[i] || dc[i]->type != 'f' || !scale[i] ||
            scale[i]->type != 'f')
            return fail(error, "PLY is missing float position, DC color, or scale properties");
    }
    if (!opacity || opacity->type != 'f')
        return fail(error, "PLY is missing float opacity property");
    for (int i = 0; i < 4; ++i) {
        if (!rot[i] || rot[i]->type != 'f')
            return fail(error, "PLY is missing float rotation properties");
    }

    const Property *rest[45] = {};
    bool has_rest = false;
    for (int i = 0; i < 45; ++i) {
        const std::string name = "f_rest_" + std::to_string(i);
        rest[i] = find_prop(*vertex, name.c_str());
        has_rest |= rest[i] != nullptr;
    }
    if (has_rest) {
        for (const Property *property : rest)
            if (!property || property->type != 'c')
                return fail(error, "PLY SH-rest vertex properties must be 45 signed bytes");
        if (!exponent || exponent->count != (vertex->count + 31) / 32)
            return fail(error, "PLY SH-rest exponent rows must match 32-Gaussian blocks");
        for (int i = 0; i < 45; ++i) {
            const std::string name = "f_rest_" + std::to_string(i);
            const Property *property = find_prop(*exponent, name.c_str());
            if (!property || property->type != 'c')
                return fail(error, "PLY SH-rest exponents must contain 45 signed bytes");
        }
    } else if (exponent) {
        return fail(error, "PLY SH-rest exponent element has no vertex coefficients");
    }

    std::vector<int> rest_slot(vertex->props.size(), -1);
    if (has_rest) {
        for (std::size_t pi = 0; pi < vertex->props.size(); ++pi)
            for (int i = 0; i < 45; ++i)
                if (rest[i] == &vertex->props[pi]) rest_slot[pi] = i;
    }

    try {
        out.items.reserve(vertex->count);
        if (has_rest) out.sh_rest.reserve(vertex->count);
    } catch (...) {
        return fail(error, "not enough memory for Gaussian model");
    }

    for (std::size_t row = 0; row < vertex->count; ++row) {
        const std::size_t row_offset =
            vertex->data_offset + row * vertex->stride;
        if (row_offset > file_size || vertex->stride > file_size - row_offset)
            return fail(error, "PLY vertex data is truncated, invalid, or non-finite");
        in.seekg(static_cast<std::streamoff>(row_offset), std::ios::beg);
        if (!in) return fail(error, "PLY vertex data is truncated, invalid, or non-finite");

        float x = 0, y = 0, z = 0, dc0 = 0, dc1 = 0, dc2 = 0, op = 0;
        float sc0 = 0, sc1 = 0, sc2 = 0, rw = 0, rx = 0, ry = 0, rz = 0;
        std::array<std::int8_t, 45> rest_row{};
        for (std::size_t pi = 0; pi < vertex->props.size(); ++pi) {
            const Property &p = vertex->props[pi];
            float value = 0;
            if (!read_property(in, p.type, value))
                return fail(error, "PLY vertex data is truncated, invalid, or non-finite");
            if (rest_slot[pi] >= 0) {
                rest_row[rest_slot[pi]] = static_cast<std::int8_t>(value);
                continue;
            }
            if (p.name == "x") x = value;
            else if (p.name == "y") y = value;
            else if (p.name == "z") z = value;
            else if (p.name == "f_dc_0") dc0 = value;
            else if (p.name == "f_dc_1") dc1 = value;
            else if (p.name == "f_dc_2") dc2 = value;
            else if (p.name == "opacity") op = value;
            else if (p.name == "scale_0") sc0 = value;
            else if (p.name == "scale_1") sc1 = value;
            else if (p.name == "scale_2") sc2 = value;
            else if (p.name == "rot_0") rw = value;
            else if (p.name == "rot_1") rx = value;
            else if (p.name == "rot_2") ry = value;
            else if (p.name == "rot_3") rz = value;
        }

        gaussian g;
        g.position = v3(x, y, z);
        constexpr float kShC0 = 0.2820947918f;
        g.color = v3(clamp_f(0.5f + kShC0 * dc0, 0, 1),
                     clamp_f(0.5f + kShC0 * dc1, 0, 1),
                     clamp_f(0.5f + kShC0 * dc2, 0, 1));
        g.opacity = sigmoid_f(clamp_f(op, -16, 16));
        g.scale = v3(std::exp(clamp_f(sc0, -16, 8)), std::exp(clamp_f(sc1, -16, 8)),
                     std::exp(clamp_f(sc2, -16, 8)));
        g.rotation = quat_normalize({rw, rx, ry, rz});
        out.items.push_back(g);
        out.raw_dc.push_back({{dc0, dc1, dc2}});
        out.raw_opacity.push_back(op);
        out.raw_scale.push_back({{sc0, sc1, sc2}});
        out.raw_rotation.push_back({{rw, rx, ry, rz}});
        if (has_rest) out.sh_rest.push_back(rest_row);
    }

    if (has_rest) {
        try {
            out.sh_rest_exponent.reserve(exponent->count);
        } catch (...) {
            return fail(error, "not enough memory for Gaussian model");
        }
        for (std::size_t row = 0; row < exponent->count; ++row) {
            const std::size_t row_offset = exponent->data_offset + row * exponent->stride;
            if (row_offset > file_size || exponent->stride > file_size - row_offset)
                return fail(error, "PLY SH-rest exponent data is truncated or invalid");
            in.seekg(static_cast<std::streamoff>(row_offset), std::ios::beg);
            if (!in) return fail(error, "PLY SH-rest exponent data is truncated or invalid");
            std::array<std::int8_t, 45> exponent_row{};
            for (const Property &p : exponent->props) {
                float value = 0;
                if (!read_property(in, p.type, value))
                    return fail(error, "PLY SH-rest exponent data is truncated or invalid");
                if (p.name.rfind("f_rest_", 0) != 0)
                    return fail(error, "unexpected SH-rest exponent property");
                const std::string suffix = p.name.substr(7);
                std::size_t slot = 0;
                if (!parse_count(suffix, slot) || slot >= 45 ||
                    p.name != "f_rest_" + std::to_string(slot))
                    return fail(error, "invalid SH-rest exponent property");
                exponent_row[slot] = static_cast<std::int8_t>(value);
            }
            out.sh_rest_exponent.push_back(exponent_row);
        }
    }
    return true;
}

vec3 gaussian_sh_color(const gaussian_cloud &cloud, std::size_t index, vec3 camera_position,
                       int sh_degree) {
    if (index >= cloud.items.size()) return v3(0.0f, 0.0f, 0.0f);
    const gaussian &g = cloud.items[index];
    float red = 0.5f + 0.2820947918f *
        (cloud.raw_dc.size() == cloud.items.size() ? cloud.raw_dc[index][0] :
         (g.color.x - 0.5f) / 0.2820947918f);
    float green = 0.5f + 0.2820947918f *
        (cloud.raw_dc.size() == cloud.items.size() ? cloud.raw_dc[index][1] :
         (g.color.y - 0.5f) / 0.2820947918f);
    float blue = 0.5f + 0.2820947918f *
        (cloud.raw_dc.size() == cloud.items.size() ? cloud.raw_dc[index][2] :
         (g.color.z - 0.5f) / 0.2820947918f);
    const int coefficients = std::min(std::max(sh_degree, 0), 3);
    if (coefficients > 0 && index < cloud.sh_rest.size() &&
        !cloud.sh_rest_exponent.empty()) {
        const vec3 delta = v3sub(g.position, camera_position);
        const float length = v3len(delta);
        if (length > 0.0f && std::isfinite(length)) {
            const vec3 d = v3mul(delta, 1.0f / length);
            const float x = d.x, y = d.y, z = d.z;
            const float basis[15] = {
                0.4886025119029199f * -y,
                0.4886025119029199f * z,
                0.4886025119029199f * -x,
                1.0925484305920792f * x * y,
               -1.0925484305920792f * y * z,
                0.31539156525252005f * (2.0f * z * z - x * x - y * y),
               -1.0925484305920792f * x * z,
                0.5462742152960396f * (x * x - y * y),
               -0.5900435899266435f * y * (3.0f * x * x - y * y),
                2.890611442640554f * x * y * z,
               -0.4570457994644658f * y * (4.0f * z * z - x * x - y * y),
                0.3731763325901154f * z * (2.0f * z * z - 3.0f * x * x - 3.0f * y * y),
               -0.4570457994644658f * x * (4.0f * z * z - x * x - y * y),
                1.445305721320277f * z * (x * x - y * y),
               -0.5900435899266435f * x * (x * x - 3.0f * y * y)};
            const int block = static_cast<int>(index / 32);
            const auto &exponent = cloud.sh_rest_exponent[block];
            const int rest_count = (coefficients + 1) * (coefficients + 1) - 1;
            for (int coefficient = 0; coefficient < rest_count; ++coefficient) {
                const float scale_r = std::ldexp(1.0f, static_cast<int>(exponent[coefficient]));
                const float scale_g = std::ldexp(1.0f, static_cast<int>(exponent[15 + coefficient]));
                const float scale_b = std::ldexp(1.0f, static_cast<int>(exponent[30 + coefficient]));
                red += basis[coefficient] * cloud.sh_rest[index][coefficient] * scale_r;
                green += basis[coefficient] * cloud.sh_rest[index][15 + coefficient] * scale_g;
                blue += basis[coefficient] * cloud.sh_rest[index][30 + coefficient] * scale_b;
            }
        }
    }
    return v3(std::max(red, 0.0f), std::max(green, 0.0f), std::max(blue, 0.0f));
}

bool ply_save_gaussians(const std::string &path, const gaussian_cloud &cloud,
                        std::string &error) {
    if (path.empty()) return fail(error, "invalid PLY save arguments");
    if (cloud.items.empty()) return fail(error, "cannot save an empty Gaussian model");
    if ((!cloud.sh_rest.empty() && cloud.sh_rest.size() != cloud.items.size()) ||
        (!cloud.sh_rest_exponent.empty() &&
         cloud.sh_rest_exponent.size() != (cloud.items.size() + 31) / 32))
        return fail(error, "SH-rest payload does not match Gaussian count");
    const bool has_rest = !cloud.sh_rest.empty();
    if (has_rest && cloud.sh_rest_exponent.empty())
        return fail(error, "SH-rest exponents are required when coefficients are present");
    for (const gaussian &g : cloud.items) {
        const float values[] = {g.position.x, g.position.y, g.position.z, g.color.x, g.color.y,
                                g.color.z, g.scale.x, g.scale.y, g.scale.z, g.opacity,
                                g.rotation.w, g.rotation.x, g.rotation.y, g.rotation.z};
        for (float value : values)
            if (!std::isfinite(value)) return fail(error, "Gaussian contains a non-finite value");
        if (!(g.opacity > 0.0f && g.opacity < 1.0f) || !(g.scale.x > 0.0f) ||
            !(g.scale.y > 0.0f) || !(g.scale.z > 0.0f))
            return fail(error, "Gaussian opacity and scales are outside the supported range");
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return fail(error, "cannot open output PLY");
    const std::size_t count = cloud.items.size();
    out << "ply\nformat binary_little_endian 1.0\nelement vertex " << count << '\n'
        << "property float x\nproperty float y\nproperty float z\n"
        << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    if (has_rest)
        for (int i = 0; i < 45; ++i) out << "property char f_rest_" << i << '\n';
    out << "property float opacity\nproperty float scale_0\nproperty float scale_1\n"
        << "property float scale_2\nproperty float rot_0\nproperty float rot_1\n"
        << "property float rot_2\nproperty float rot_3\n";
    if (has_rest) {
        out << "element f_rest_exponent " << cloud.sh_rest_exponent.size() << '\n';
        for (int i = 0; i < 45; ++i) out << "property char f_rest_" << i << '\n';
    }
    out << "end_header\n";
    auto write_float = [&](float value) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof bits);
        const unsigned char bytes[4] = {static_cast<unsigned char>(bits),
                                        static_cast<unsigned char>(bits >> 8),
                                        static_cast<unsigned char>(bits >> 16),
                                        static_cast<unsigned char>(bits >> 24)};
        out.write(reinterpret_cast<const char *>(bytes), sizeof bytes);
    };
    constexpr float kShC0 = 0.2820947918f;
    for (std::size_t i = 0; i < count; ++i) {
        const gaussian &g = cloud.items[i];
        write_float(g.position.x); write_float(g.position.y); write_float(g.position.z);
        const bool has_raw_dc = cloud.raw_dc.size() == count;
        write_float(has_raw_dc ? cloud.raw_dc[i][0] : (g.color.x - 0.5f) / kShC0);
        write_float(has_raw_dc ? cloud.raw_dc[i][1] : (g.color.y - 0.5f) / kShC0);
        write_float(has_raw_dc ? cloud.raw_dc[i][2] : (g.color.z - 0.5f) / kShC0);
        if (has_rest)
            for (std::int8_t value : cloud.sh_rest[i]) out.put(static_cast<char>(value));
        write_float(cloud.raw_opacity.size() == count ? cloud.raw_opacity[i] : logit_f(g.opacity));
        if (cloud.raw_scale.size() == count) {
            for (float value : cloud.raw_scale[i]) write_float(value);
        } else {
            write_float(std::log(g.scale.x)); write_float(std::log(g.scale.y)); write_float(std::log(g.scale.z));
        }
        if (cloud.raw_rotation.size() == count) {
            for (float value : cloud.raw_rotation[i]) write_float(value);
        } else {
            const quat q = quat_normalize(g.rotation);
            write_float(q.w); write_float(q.x); write_float(q.y); write_float(q.z);
        }
    }
    if (has_rest) {
        for (const auto &row : cloud.sh_rest_exponent)
            for (std::int8_t value : row) out.put(static_cast<char>(value));
    }
    if (!out) {
        out.close();
        std::remove(path.c_str());
        return fail(error, "failed to write PLY checkpoint");
    }
    out.close();
    if (!out) {
        std::remove(path.c_str());
        return fail(error, "failed to close PLY checkpoint");
    }
    return true;
}
