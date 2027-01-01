#include <charconv>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include "window.h"

namespace {
constexpr auto usage = "instantgs-viewer -m MODEL [--iteration N] [--device N]";

[[noreturn]] void option_error(const std::string& what) {
    std::cerr << "usage: " << usage << "\ninstantgs-viewer: error: " << what << '\n';
    std::exit(2);
}

int number(const std::string& option, const std::string& text) {
    int value;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    const int least = option == "--iteration" ? -1 : 0;
    if (result.ec != std::errc{} || result.ptr != end)
        option_error("argument " + option + ": invalid int value: '" + text + "'");
    if (value < least)
        option_error("argument " + option + ": must be at least " + std::to_string(least) + ", got " + text);
    return value;
}
}

int main(int argc, char** argv) {
    try {
        std::string path;
        int iteration = -1, device = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--help" || key == "-h") {
                std::cout << usage << "\nOpen an InstantGS model. Defaults to the latest saved iteration on GPU 0.\n";
                return 0;
            }
            const bool model = key == "-m" || key == "--model_path";
            if (!model && key != "--iteration" && key != "--device")
                option_error("unrecognized arguments: " + key);
            if (++i >= argc) option_error("argument " + key + ": expected one argument");
            if (model) path = argv[i];
            else (key == "--device" ? device : iteration) = number(key, argv[i]);
        }
        if (path.empty()) option_error("the following arguments are required: --model_path/-m");
        const auto model = igs::load_model_folder(path, iteration);
        auto ply = igs::load_ply(model.ply_path);
        igs::Renderer renderer(model, ply, device);
        // The GPU holds these now. The ellipsoids still read the other arrays.
        ply.f_rest = std::vector<float>();
        ply.f_rest_codes = std::vector<signed char>();
        ply.f_rest_exponents = std::vector<signed char>();
        ply.opacity = std::vector<float>();
        igs::run_window(model, ply, renderer, device);
    } catch (const std::exception& e) {
        std::cerr << "instantgs-viewer: " << e.what() << '\n';
        return 1;
    }
}
