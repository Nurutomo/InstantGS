#include "model.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include "common/formats.h"
#include "json_lite.h"

namespace fs = std::filesystem;

namespace igs {
namespace {

// read_colmap_scene_info's test split with --eval.
constexpr int kLlffHold = 8;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

[[noreturn]] void fail_file(int error, const std::string& path) { fail(std::strerror(error) + (": '" + path + "'")); }

const char* type_name(char type) { return type == 'f' ? "float32" : type == 'c' ? "int8" : "uint8"; }

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail_file(errno, path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int max_iteration(const std::string& folder) {
    int best = -1;
    const std::string prefix = "iteration_";
    std::error_code missing;
    for (const auto& e : fs::directory_iterator(folder, missing)) {
        const std::string name = e.path().filename().string();
        if (name.compare(0, prefix.size(), prefix) != 0) continue;
        const std::string tail = name.substr(prefix.size());
        if (tail.empty() || tail.find_first_not_of("0123456789") != std::string::npos) continue;
        if (tail.size() > 1 && tail.front() == '0') continue;
        if (!fs::is_regular_file(e.path() / "point_cloud.ply")) continue;
        best = std::max(best, std::stoi(tail));
    }
    if (best < 0) fail_file(ENOENT, folder + "/iteration_*/point_cloud.ply");
    return best;
}

std::vector<CameraEntry> read_cameras_json(const std::string& path) {
    const json::Value root = json::parse(read_text(path), path);
    std::vector<CameraEntry> out;
    for (const json::Value& c : root.array()) {
        CameraEntry e;
        e.width = (int)c.at("width").number();
        e.height = (int)c.at("height").number();
        const auto& pos = c.at("position").array();
        const auto& rot = c.at("rotation").array();
        for (int i = 0; i < 3; ++i) {
            e.position[i] = pos.at(i).number();
            for (int j = 0; j < 3; ++j) e.rotation[i * 3 + j] = rot.at(i).array().at(j).number();
        }
        e.fx = c.at("fx").number();
        e.fy = c.at("fy").number();
        out.push_back(e);
    }
    return out;
}

struct PlyFile {
    struct Column {
        char type;
        size_t offset;
    };
    std::string path;
    std::ifstream file;
    std::map<std::string, Column> columns;
    size_t stride = 0;
    int64_t count = -1, exponent_count = -1;
    int exponent_props = 0;
    std::vector<unsigned char> data;

    explicit PlyFile(const std::string& name) : path(name), file(name, std::ios::binary) {
        if (!file) fail_file(errno, path);
        std::string line;
        const auto refuse = [&](const char* what = "header line",
                                const char* expected = "an element or a scalar property") {
            fail(path + ": " + what + " must be " + expected + ", got '" + line.substr(0, 80) + "'");
        };
        if (!std::getline(file, line) || line != "ply") refuse("first line", "'ply'");
        if (!std::getline(file, line) || line != "format binary_little_endian 1.0")
            refuse("format line", "'format binary_little_endian 1.0'");
        for (;;) {
            if (!std::getline(file, line)) line.clear();
            std::istringstream ls(line);
            std::string kind, a, b, extra;
            ls >> kind;
            if (kind == "comment" || kind == "obj_info") continue;
            if (kind == "end_header" && !(ls >> extra)) break;
            if (!(ls >> a >> b) || ls >> extra) refuse();
            if (kind == "element") {
                int64_t rows;
                const auto result = std::from_chars(b.data(), b.data() + b.size(), rows);
                if (result.ec != std::errc{} || result.ptr != b.data() + b.size() || rows < 0) refuse();
                if (a == "vertex" && count < 0) count = rows;
                else if (a == "f_rest_exponent" && count >= 0 && exponent_count < 0) exponent_count = rows;
                else refuse();
                continue;
            }
            const char type = a == "float" || a == "float32" ? 'f'
                            : a == "char" || a == "int8" ? 'c'
                            : a == "uchar" || a == "uint8" ? 'u' : 0;
            if (kind != "property" || count < 0 || !type) refuse();
            if (exponent_count >= 0) {
                if (type != 'c' || b != "f_rest_" + std::to_string(exponent_props++)) refuse();
            } else {
                if (!columns.emplace(b, Column{type, stride}).second) refuse();
                stride += type == 'f' ? sizeof(float) : 1;
            }
        }
    }

    size_t need(const std::string& name, char type) const {
        const auto it = columns.find(name);
        if (it == columns.end()) fail(path + ": no field of name " + name);
        if (it->second.type != type)
            fail(path + ": " + name + " must be " + type_name(type) + ", got " + type_name(it->second.type));
        return it->second.offset;
    }

    void read() {
        const auto start = file.tellg();
        file.seekg(0, std::ios::end);
        const auto remaining = file.tellg() - start;
        const size_t bytes = count * stride;
        const size_t blocks = exponent_count < 0 ? 0 : exponent_count;
        if (remaining < 0 || size_t(count) > size_t(remaining) / std::max<size_t>(stride, 1)
            || (exponent_props && blocks > (remaining - bytes) / exponent_props))
            fail(path + ": file is truncated");
        data.resize(bytes + blocks * exponent_props);
        file.seekg(start);
        if (!file.read(reinterpret_cast<char*>(data.data()), data.size())) fail_file(errno, path);
    }

    const unsigned char* row(size_t r) const { return data.data() + r * stride; }

    template <typename T>
    void gather(const std::vector<std::string>& names, std::vector<T>& out) const {
        std::vector<size_t> places, offsets;
        for (size_t k = 0; k < names.size(); ++k) {
            if (names[k].empty()) continue;
            offsets.push_back(need(names[k], sizeof(T) == sizeof(float) ? 'f' : 'c'));
            places.push_back(k);
        }
        out.resize(count * names.size());
        if (offsets.empty()) return;
        size_t adjacent = 1;
        while (adjacent < offsets.size() && places[adjacent] == adjacent
               && offsets[adjacent] == offsets[0] + adjacent * sizeof(T)) ++adjacent;
        for (size_t r = 0; r < size_t(count); ++r) {
            const auto* source = row(r);
            auto* values = &out[r * names.size()];
            std::memcpy(values, source + offsets[0], adjacent * sizeof(T));
            for (size_t k = adjacent; k < offsets.size(); ++k)
                std::memcpy(values + places[k], source + offsets[k], sizeof(T));
        }
    }
};

void load_sh_rest(const PlyFile& file, PlyGaussians& g) {
    const int count = std::count_if(file.columns.begin(), file.columns.end(),
                                    [](const auto& column) { return column.first.rfind("f_rest_", 0) == 0; });
    while (g.sh_degree < kShMaxDegree && kShChannels * shRestCoefficients(g.sh_degree) < count) ++g.sh_degree;
    const int coefficients = shRestCoefficients(g.sh_degree);
    if (kShChannels * coefficients != count)
        fail(file.path + ": f_rest property count must be 0, 9, 24 or 45, got " + std::to_string(count));
    std::vector<std::string> names(kShRestValues);
    for (int i = 0; i < count; ++i)
        names[i / coefficients * kShRestCoefficients + i % coefficients] = "f_rest_" + std::to_string(i);
    const auto first = file.columns.find("f_rest_0");
    if (first == file.columns.end() || first->second.type != 'c') return file.gather(names, g.f_rest);

    const auto blocks = exponentBlocks(file.count);
    if (file.exponent_count != blocks)
        fail(file.path + ": f_rest_exponent count must be " + std::to_string(blocks) + ", got "
             + std::to_string(std::max<int64_t>(file.exponent_count, 0)));
    if (file.exponent_props != count)
        fail(file.path + ": f_rest_exponent property count must be " + std::to_string(count) + ", got "
             + std::to_string(file.exponent_props));
    file.gather(names, g.f_rest_codes);
    g.f_rest_exponents.resize(blocks * kShRestValues);
    const auto* exponents = file.row(file.count);
    for (int64_t i = 0; i < blocks * kShChannels; ++i)
        std::memcpy(&g.f_rest_exponents[i * kShRestCoefficients], exponents + i * coefficients, coefficients);
    for (const int exponent : g.f_rest_exponents)
        if (exponent < kMinBlockExponent)
            fail(file.path + ": f_rest_exponent values must be at least " + std::to_string(kMinBlockExponent)
                 + ", got " + std::to_string(exponent));
}

// scene/dataset_readers.py's get_scene_radius.
double cameras_extent_of(const std::vector<CameraEntry>& train) {
    std::array<float, 3> mean{};
    for (const CameraEntry& e : train)
        for (int k = 0; k < 3; ++k) mean[k] += (float)e.position[k] / train.size();
    float largest = 0;
    for (const CameraEntry& e : train)
        largest = std::max(largest,
            std::hypot((float)e.position[0] - mean[0], (float)e.position[1] - mean[1], (float)e.position[2] - mean[2]));
    return 1.1 * largest;
}

}  // namespace

std::vector<Point> load_points(const std::string& path) {
    PlyFile file(path);
    const size_t xyz[] = {file.need("x", 'f'), file.need("y", 'f'), file.need("z", 'f')};
    const size_t rgb[] = {file.need("red", 'u'), file.need("green", 'u'), file.need("blue", 'u')};
    file.read();
    std::vector<Point> points(file.count);
    for (size_t r = 0; r < points.size(); ++r) {
        const auto* row = file.row(r);
        for (int i = 0; i < 3; ++i) {
            std::memcpy(&points[r].xyz[i], row + xyz[i], sizeof(float));
            points[r].rgb[i] = row[rgb[i]] / 255.f;
        }
    }
    return points;
}

PlyGaussians load_ply(const std::string& path) {
    PlyFile file(path);
    file.read();
    PlyGaussians g;
    g.count = file.count;
    file.gather({"x", "y", "z"}, g.xyz);
    file.gather({"f_dc_0", "f_dc_1", "f_dc_2"}, g.f_dc);
    load_sh_rest(file, g);
    file.gather({"opacity"}, g.opacity);
    file.gather({"scale_0", "scale_1", "scale_2"}, g.scale);
    file.gather({"rot_0", "rot_1", "rot_2", "rot_3"}, g.rotation);
    return g;
}

ModelFolder load_model_folder(const std::string& model_dir, int iteration) {
    ModelFolder m;
    m.model_path = model_dir;
    const std::string config_path = m.model_path + "/config.json";
    const auto config = json::parse(read_text(config_path), config_path);
    m.compact_box_mult = config.at("compact_box_mult").number();
    const bool eval = config.at("eval").boolean();
    if (config.at("white_background").boolean()) m.background.fill(1.f);

    const int saved = iteration == -1 ? max_iteration(m.model_path + "/point_cloud") : iteration;
    m.ply_path = m.model_path + "/point_cloud/iteration_" + std::to_string(saved) + "/point_cloud.ply";

    const std::string cams_path = m.model_path + "/cameras.json";
    const std::vector<CameraEntry> cams = read_cameras_json(cams_path);
    // Scene writes the test cameras first: with eval every kLlffHold-th.
    const size_t n_test = eval ? (cams.size() + kLlffHold - 1) / kLlffHold : 0;
    m.train_cameras.assign(cams.begin() + (long)n_test, cams.end());
    // Models of the first release do not store the extent.
    m.cameras_extent = config.obj.count("cameras_extent") ? config.at("cameras_extent").number()
                                                          : cameras_extent_of(m.train_cameras);
    return m;
}

}  // namespace igs
