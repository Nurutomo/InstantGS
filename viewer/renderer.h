#pragma once
#include <memory>
#include "camera.h"
#include "handover.h"
#include "model.h"

namespace igs {
class Renderer {
public:
    Renderer(const ModelFolder& model, const PlyGaussians& gaussians, int device);
    ~Renderer();
    void render(const SharedImage& target, int width, int height, RenderQueue& queue, const IgsCamera& camera,
                float scale);
    bool resolve();

private:
    struct State;
    std::unique_ptr<State> state_;
};
}  // namespace igs
