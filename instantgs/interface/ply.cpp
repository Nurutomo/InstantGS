#include "interface/ply.h"
#include <ATen/ops/empty.h>
#include <c10/util/bit_cast.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include "common/formats.h"
#include "training/storage/bbox_faces.h"

namespace instantgs {

using namespace STORAGE;

static void checkShRestExponents(const py::array& records, const std::vector<int64_t>& offsets, int64_t gaussian_count,
                                 const std::string& path, const std::string& exponent_name)
{
  const int64_t blocks = exponentBlocks(gaussian_count);
  if (records.size() != blocks)
    throw py::value_error(c10::str(path, ": ", exponent_name, " count must be ", blocks, ", got ", records.size()));
  const auto* values = static_cast<const int8_t*>(records.data());
  int minimum = std::numeric_limits<int8_t>::max();
  for (int64_t block = 0; block < blocks; ++block) {
    for (const auto offset : offsets)
      minimum = std::min(minimum, static_cast<int>(values[offset]));
    values += records.itemsize();
  }
  if (minimum < kMinBlockExponent)
    throw py::value_error(c10::str(path, ": ", exponent_name, " values must be at least ",
                                   kMinBlockExponent, ", got ", minimum));
}

// The PLY column (all coefficients of a channel, then the next channel) of each SH-rest value (coefficient, channel).
static std::vector<int64_t> shRestColumns(int64_t values)
{
  const int64_t coefficients = values / kShChannels;
  std::vector<int64_t> columns;
  for (int64_t coefficient = 0; coefficient < coefficients; ++coefficient)
    for (int channel = 0; channel < kShChannels; ++channel)
      columns.push_back(channel * coefficients + coefficient);
  return columns;
}

using ShRestBlock = float[kExponentBlockGaussians][kShRestValues];

static void shRestBlockExponents(const ShRestBlock& values, int8_t* exponents)
{
  for (int k = 0; k < kShRestValues; ++k) {
    uint32_t largest = 0;
    for (const auto& row : values)
      largest = std::max(largest, c10::bit_cast<uint32_t>(std::abs(row[k])));
    exponents[k] = static_cast<int8_t>(shRestExponent(largest));
  }
}

struct Columns
{
  const uint8_t* rows;
  int64_t stride;
  std::vector<int64_t> offsets;

  Columns(const py::array& records, std::vector<int64_t> columns)
      : rows(static_cast<const uint8_t*>(records.data())), stride(records.itemsize()), offsets(std::move(columns))
  {}

  template <class Value>
  void copy(size_t row, Value* out) const
  {
    const uint8_t* from = rows + stride * row;
    for (const auto offset : offsets)
      std::memcpy(out++, from + offset, sizeof(Value));
  }
};

static Columns shRestTable(const py::array& records, const std::vector<int64_t>& properties)
{
  std::vector<int64_t> offsets;
  for (const auto column : shRestColumns(properties.size()))
    offsets.push_back(properties[column]);
  return {records, std::move(offsets)};
}

GaussianParameters loadModelPly(const py::array& vertex, const std::vector<std::vector<int64_t>>& properties,
                                const std::optional<py::array>& exponent_records,
                                const std::vector<int64_t>& exponent_offsets, const std::string& path,
                                const std::string& exponent_name)
{
  std::optional<Columns> exponents;
  if (exponent_records) {
    checkShRestExponents(*exponent_records, exponent_offsets, vertex.size(), path, exponent_name);
    exponents = shRestTable(*exponent_records, exponent_offsets);
  }
  const auto columns = [&](PlyGroup group) { return Columns(vertex, properties[group]); };
  const auto xyz = columns(kPlyXyz), dc = columns(kPlyDc), opacity = columns(kPlyOpacity),
             scaling = columns(kPlyScaling), rotation = columns(kPlyRotation);
  const auto rest = shRestTable(vertex, properties[kPlyShRest]);
  return uploadParameters(vertex.size(), [&](size_t begin, size_t part_count, uint32_t* const* words) {
    constexpr size_t kBlock = kExponentBlockGaussians;
    constexpr float kRound = 0x1.8p23f;  // The low bits of a sum with it are the nearest integer.
    for (size_t first = 0; first < part_count; first += kBlock) {
      const size_t row = begin + first, count = std::min(kBlock, part_count - first);
      int8_t block_exponents[kShRestValues] = {};
      for (int k = 0; k < kParameterCount; ++k)
        std::memset(words[k] + tensorBytes(StorageTensor(k), first) / 4, 0, tensorBytes(StorageTensor(k), kBlock));
      ShRestBlock values;
      float scales[kShRestValues];
      if (exponents)
        exponents->copy(row / kBlock, block_exponents);
      else {
        std::memset(values, 0, sizeof(values));
        for (size_t i = 0; i < count; ++i)
          rest.copy(row + i, values[i]);
        shRestBlockExponents(values, block_exponents);
        for (int k = 0; k < kShRestValues; ++k)
          scales[k] = std::ldexp(1.0f, -block_exponents[k]);
      }
      for (size_t i = 0; i < count; ++i) {
        uint32_t* const position = words[kPosOpacity] + 4 * (first + i);
        xyz.copy(row + i, position);
        opacity.copy(row + i, position + 3);
        rotation.copy(row + i, words[kRotation] + 4 * (first + i));
        scaling.copy(row + i, words[kScale] + 3 * (first + i));
        dc.copy(row + i, words[kDc] + 3 * (first + i));
        int8_t codes[kShRestValues] = {};
        if (exponents)
          rest.copy(row + i, codes);
        else
          for (int k = 0; k < kShRestValues; ++k)
            codes[k] = static_cast<int8_t>(c10::bit_cast<uint32_t>(values[i][k] * scales[k] + kRound));
        for (int w = 0; w < kShRestWords; ++w)
          std::memcpy(shRestCode(words[kRest], first + i, 4 * w), codes + 4 * w, 4);
        *shRestCode(words[kRest], first + i, kShRestValues - 1) = codes[kShRestValues - 1];
      }
      for (int c = 0; c < kShRestCoefficients; ++c)
        std::memcpy(shRestExponents(words[kRest], first, c), block_exponents + kShChannels * c, kShChannels);
    }
  });
}

static std::pair<at::Tensor, at::Tensor> packModelPly(const GaussianParameters& parameters, int64_t vertex_width,
                                                      int64_t sh_rest_values)
{
  const int64_t gaussian_count = parameters.size();
  auto vertex = at::empty({gaussian_count, vertex_width}, at::kByte);
  auto exponents = at::empty({exponentBlocks(gaussian_count), sh_rest_values}, at::kByte);
  const auto rest_columns = shRestColumns(sh_rest_values);
  const auto copyRest = [&](uint8_t* out, const void* from) {
    for (int64_t k = 0; k < sh_rest_values; ++k)
      out[rest_columns[k]] = static_cast<const uint8_t*>(from)[k];
  };
  auto *vertices = vertex.data_ptr<uint8_t>(), *blocks = exponents.data_ptr<uint8_t>();
  downloadParameters(parameters, [&](size_t first, size_t count, uint32_t* const* words) {
    uint8_t* out = vertices + first * vertex_width;
    const auto append = [&](const uint32_t* from, size_t bytes) {
      std::memcpy(out, from, bytes);
      out += bytes;
    };
    for (size_t i = 0; i < count; ++i) {
      const uint32_t* position = words[kPosOpacity] + 4 * i;
      int8_t codes[kShRestValues];
      for (int w = 0; w < kShRestWords; ++w)
        std::memcpy(codes + 4 * w, shRestCode(words[kRest], i, 4 * w), 4);
      codes[kShRestValues - 1] = *shRestCode(words[kRest], i, kShRestValues - 1);
      append(position, 12);
      append(words[kDc] + 3 * i, 12);
      copyRest(out, codes);
      out += sh_rest_values;
      append(position + 3, 4);
      append(words[kScale] + 3 * i, 12);
      append(words[kRotation] + 4 * i, 16);
    }
    for (size_t i = 0; i < count; i += kExponentBlockGaussians) {
      int8_t block_exponents[kShRestValues];
      for (int c = 0; c < kShRestCoefficients; ++c)
        std::memcpy(block_exponents + kShChannels * c, shRestExponents(words[kRest], i, c), kShChannels);
      copyRest(blocks + (first + i) / kExponentBlockGaussians * sh_rest_values, block_exponents);
    }
  });
  return {vertex, exponents};
}

static GaussianParameters pointCloudParameters(const at::Tensor& host_points, const at::Tensor& host_colors,
                                               double opacity)
{
  const auto gaussian_count = host_points.size(0);
  const float *xyz = host_points.data_ptr<float>(), *rgb = host_colors.data_ptr<float>();
  const float opacity_raw = logit(static_cast<float>(opacity));
  const auto parameters = uploadParameters(gaussian_count, [&](size_t first, size_t count, uint32_t* const* words) {
    for (int slot = 0; slot < kParameterCount; ++slot)
      std::memset(words[slot], 0, tensorBytes(StorageTensor(slot), count));
    float *pos_opacity = (float*)words[kPosOpacity], *rotation = (float*)words[kRotation], *dc = (float*)words[kDc];
    for (size_t i = 0; i < count; ++i) {
      const size_t row = first + i;
      std::memcpy(pos_opacity + 4 * i, xyz + 3 * row, 12);
      pos_opacity[4 * i + 3] = opacity_raw;
      rotation[4 * i] = 1.0f;
      for (int k = 0; k < 3; ++k)
        dc[3 * i + k] = (rgb[3 * row + k] - 0.5f) * (1.0f / SH_C0);
    }
  });
  initialScales(parameters);
  return parameters;
}

void bindGaussianParameters(py::module_& raster)
{
  py::class_<GaussianParameters>(raster, "GaussianParameters")
    .def("__len__", &GaussianParameters::size)
    .def_property_readonly("device", &GaussianParameters::device)
    .def_property_readonly("xyz", &positions)
    .def_property_readonly("opacity", &opacities)
    .def_property_readonly("scaling", &scalings)
    .def_property_readonly("rotation", &rotations)
    .def_property_readonly("dc", &baseColors);
}

void bindModelParameters(py::module_& gaussian_model)
{
  gaussian_model.def("pack_model_ply", &packModelPly, py::arg("parameters"), py::kw_only(), py::arg("vertex_width"),
                     py::arg("sh_rest_values"));
  gaussian_model.def("load_model_ply", &loadModelPly, py::arg("vertex"), py::arg("properties"),
                py::kw_only(), py::arg("exponents"), py::arg("offsets"), py::arg("path"), py::arg("exponent_name"));
  gaussian_model.def("features", &features, py::arg("parameters"), py::kw_only(), py::arg("include_dc"));
  gaussian_model.def("covariance", &covariance);
  gaussian_model.def("point_cloud_parameters", [](const at::Tensor& points, const at::Tensor& colors, double opacity) {
    if (points.size(0) < 4)
      throw py::value_error(c10::str("point count must be at least 4, got ", points.size(0)));
    const py::gil_scoped_release release;
    return pointCloudParameters(points, colors, opacity);
  }, py::kw_only(), py::arg("points"), py::arg("colors"), py::arg("opacity"));
}
}
