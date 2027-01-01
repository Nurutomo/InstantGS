#pragma once

#include "renderer.h"

namespace igs {

void run_window(const ModelFolder& model, const PlyGaussians& ply, Renderer& renderer, int device);

}  // namespace igs
