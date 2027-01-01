cmake_minimum_required(VERSION 3.16)
project(InstantGS VERSION 1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(EMSCRIPTEN)
  add_executable(instantgs_ply_wasm src/render/common.cpp src/render/ply.cpp src/web/ply_wasm.cpp)
  target_include_directories(instantgs_ply_wasm PRIVATE src)
  target_compile_definitions(instantgs_ply_wasm PRIVATE INSTANTGS_WASM=1)
  target_compile_options(instantgs_ply_wasm PRIVATE -fexceptions)
  target_link_options(instantgs_ply_wasm PRIVATE
    -fexceptions --no-entry -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,node
    -sALLOW_MEMORY_GROWTH=1 -sFILESYSTEM=1 "-sEXPORTED_FUNCTIONS=['_malloc','_free','_igs_parse_ply']"
  )
  set_target_properties(instantgs_ply_wasm PROPERTIES
    OUTPUT_NAME instantgs SUFFIX .mjs RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/wasm")
  return()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)

find_package(Vulkan QUIET)
find_program(GLSLANG_VALIDATOR NAMES glslangValidator glslang HINTS "$ENV{VULKAN_SDK}/Bin")

add_library(instantgs_render
    src/render/common.cpp
    src/render/image.cpp
    src/render/ply.cpp
    src/render/renderer.cpp
)
target_include_directories(instantgs_render PUBLIC src/render)
target_link_libraries(instantgs_render PUBLIC PNG::PNG JPEG::JPEG)
if(WIN32)
  target_compile_definitions(instantgs_render PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
  target_compile_options(instantgs_render PRIVATE /W4)
else()
  target_compile_options(instantgs_render PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

add_library(instantgs_setup
    src/setup/colmap.cpp
)
target_include_directories(instantgs_setup PUBLIC src/setup src/render)
target_link_libraries(instantgs_setup PUBLIC instantgs_render)
if(MSVC)
  target_compile_options(instantgs_setup PRIVATE /W4)
else()
  target_compile_options(instantgs_setup PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

add_library(instantgs_train
    src/train/adam.cpp
    src/train/densification.cpp
    src/train/loss.cpp
    src/train/python_random.cpp
    src/train/schedule.cpp
    src/train/benchmark.cpp
    src/train/trainer.cpp
)
target_include_directories(instantgs_train PUBLIC src/train src/setup src/render)
target_link_libraries(instantgs_train PUBLIC instantgs_setup instantgs_render)
if(MSVC)
  target_compile_options(instantgs_train PRIVATE /W4)
else()
  target_compile_options(instantgs_train PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

option(INSTANTGS_BUILD_VULKAN "Build the Vulkan compute foundation" ON)
option(INSTANTGS_REQUIRE_VULKAN "Fail configuration if Vulkan training cannot be built" OFF)
if(INSTANTGS_REQUIRE_VULKAN AND (NOT INSTANTGS_BUILD_VULKAN OR NOT Vulkan_FOUND OR NOT EXISTS "${GLSLANG_VALIDATOR}"))
  message(FATAL_ERROR "Vulkan training requires INSTANTGS_BUILD_VULKAN=ON, Vulkan headers and loader, and glslangValidator or glslang")
endif()
if(INSTANTGS_BUILD_VULKAN AND Vulkan_FOUND AND GLSLANG_VALIDATOR)
  set(INSTANTGS_HAVE_VULKAN ON)
  # Eigen 5's package config rejects version requests from earlier major releases.
  find_package(Eigen3 REQUIRED NO_MODULE)
  if(Eigen3_VERSION VERSION_LESS 3.3)
    message(FATAL_ERROR "Vulkan SfM requires Eigen 3.3 or newer (found ${Eigen3_VERSION})")
  endif()
  add_library(instantgs_vulkan
      src/sfm/colmap_writer.cpp
      src/sfm/features.cpp
      src/sfm/reconstruction.cpp
      src/sfm/refine.cpp
      src/train/vulkan_context.cpp
      src/train/vulkan_forward.cpp
      src/train/tile_walk_reference.cpp
      src/train/vulkan_adam.cpp
      src/train/vulkan_loss.cpp
      src/train/vulkan_prune.cpp
      src/train/structure_stats.cpp
      src/train/training_loop.cpp
      src/train/lpips.cpp
      src/train/evaluate.cpp
  )
  target_include_directories(instantgs_vulkan PUBLIC src/train src/render src/sfm)
  target_link_libraries(instantgs_vulkan PRIVATE Eigen3::Eigen)
  find_package(Threads REQUIRED)
  target_link_libraries(instantgs_vulkan PUBLIC Vulkan::Vulkan instantgs_render instantgs_train Threads::Threads)
  target_include_directories(instantgs_vulkan PRIVATE "${CMAKE_BINARY_DIR}/shaders")
  if(MSVC)
    target_compile_options(instantgs_vulkan PRIVATE /W4)
  else()
    target_compile_options(instantgs_vulkan PRIVATE -Wall -Wextra -Wno-unused-parameter)
  endif()
endif()

set(INSTANTGS_SHADER_SOURCES
    src/sfm/shaders/scale_space.comp
    src/sfm/shaders/extrema.comp
    src/sfm/shaders/orientation.comp
    src/sfm/shaders/descriptor.comp
    src/sfm/shaders/match.comp
    src/train/shaders/adam.comp
    src/train/shaders/adam_subgroup.comp
    src/train/shaders/loss.comp
    src/train/shaders/optimizer_prune.comp
    src/train/shaders/forward_project.comp
    src/train/shaders/forward_binning.comp
    src/train/shaders/forward_binning_emit.comp
    src/train/shaders/forward_composite.comp
    src/train/shaders/forward_composite_backward.comp
)
if(TARGET instantgs_vulkan)
  set(shader_headers "")
  set(shader_entries "")
  foreach(shader IN LISTS INSTANTGS_SHADER_SOURCES)
    get_filename_component(shader_name "${shader}" NAME)
    set(shader_output "${CMAKE_BINARY_DIR}/shaders/${shader_name}.spv")
    get_filename_component(symbol "${shader}" NAME_WE)
    string(APPEND shader_headers "#include \"${shader_name}.spv.inc\"\n")
    string(APPEND shader_entries "  if (name == \"${shader_name}.spv\") return {${symbol}, sizeof(${symbol})};\n")
    set(shader_flags -V)
    if(shader_name STREQUAL "adam_subgroup.comp")
      list(APPEND shader_flags --target-env vulkan1.1)
    endif()
    add_custom_command(
      OUTPUT "${shader_output}" "${shader_output}.inc"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shaders"
      COMMAND "${GLSLANG_VALIDATOR}" ${shader_flags} "${CMAKE_CURRENT_SOURCE_DIR}/${shader}" -o "${shader_output}"
      COMMAND ${CMAKE_COMMAND} "-DINPUT=${shader_output}" "-DOUTPUT=${shader_output}.inc"
              "-DSYMBOL=${symbol}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shader.cmake"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${shader}" cmake/embed_shader.cmake
      VERBATIM
    )
    list(APPEND INSTANTGS_SHADER_OUTPUTS "${shader_output}" "${shader_output}.inc")
  endforeach()
  file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/shaders/embedded.hpp" CONTENT
    "${shader_headers}struct ShaderCode { const std::uint32_t *data; std::size_t bytes; };
ShaderCode embedded_shader(const std::string &name) {
${shader_entries}  return {};
}")
  add_custom_target(instantgs_shaders ALL DEPENDS ${INSTANTGS_SHADER_OUTPUTS})
  if(TARGET instantgs_vulkan)
    add_dependencies(instantgs_vulkan instantgs_shaders)
  endif()
endif()

add_executable(instantgs src/render/main.cpp src/train.cpp src/full_eval.cpp)
target_link_libraries(instantgs PRIVATE instantgs_render instantgs_train)
if(TARGET instantgs_vulkan)
  target_link_libraries(instantgs PRIVATE instantgs_vulkan)
  target_compile_definitions(instantgs PRIVATE INSTANTGS_HAVE_VULKAN=1)
endif()
set_target_properties(instantgs PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

include(CTest)
if(BUILD_TESTING)
  # Tests use assert for both execution and verification in every configuration.
  if(MSVC)
    add_compile_options(/UNDEBUG)
  else()
    add_compile_options(-UNDEBUG)
  endif()
  add_executable(test_renderer tests/render/test_renderer.cpp)
  target_link_libraries(test_renderer PRIVATE instantgs_render)
  add_test(NAME renderer COMMAND test_renderer)

  add_executable(test_schedule tests/train/schedule.cpp)
  target_link_libraries(test_schedule PRIVATE instantgs_train)
  add_test(NAME schedule COMMAND test_schedule)

  add_executable(test_python_random tests/train/test_python_random.cpp)
  target_link_libraries(test_python_random PRIVATE instantgs_train)
  add_test(NAME python_random COMMAND test_python_random)

  add_executable(test_adam src/train/test_adam.cpp)
  target_link_libraries(test_adam PRIVATE instantgs_train)
  add_test(NAME adam COMMAND test_adam)

  add_executable(test_densification src/train/test_densification.cpp)
  target_link_libraries(test_densification PRIVATE instantgs_train)
  add_test(NAME densification COMMAND test_densification)

  add_executable(test_loss tests/train/test_loss.cpp)
  target_link_libraries(test_loss PRIVATE instantgs_train)
  add_test(NAME loss_gradient COMMAND test_loss)

  add_executable(test_colmap tests/setup/colmap.cpp)
  target_link_libraries(test_colmap PRIVATE instantgs_train)
  add_test(NAME colmap COMMAND test_colmap)

  add_test(NAME full_eval_skip_training_options COMMAND instantgs full-eval --scene nonexistent --skip-training)
  set_tests_properties(full_eval_skip_training_options PROPERTIES PASS_REGULAR_EXPRESSION "Unknown benchmark scene")
  add_test(NAME full_eval_metrics_only_options COMMAND instantgs full-eval --scene nonexistent --metrics-only)
  set_tests_properties(full_eval_metrics_only_options PROPERTIES PASS_REGULAR_EXPRESSION "Unknown benchmark scene")

  if(TARGET instantgs_vulkan)
    foreach(name IN ITEMS geometry refine features photos)
      add_executable(test_sfm_${name} tests/sfm/${name}.cpp)
      target_link_libraries(test_sfm_${name} PRIVATE instantgs_vulkan Eigen3::Eigen)
      if(NOT name STREQUAL "photos")
        add_test(NAME sfm_${name} COMMAND test_sfm_${name})
      endif()
    endforeach()
    set_tests_properties(sfm_features PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME sfm_cli COMMAND ${CMAKE_COMMAND}
      "-Dcli=$<TARGET_FILE:instantgs>" "-Dphotos=$<TARGET_FILE:test_sfm_photos>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/sfm/cli.cmake")
    set_tests_properties(sfm_cli PROPERTIES SKIP_REGULAR_EXPRESSION "No Vulkan device for SfM")
    foreach(name IN ITEMS vulkan_adam vulkan_loss structure_stats)
      add_executable(test_${name} tests/train/test_${name}.cpp)
      target_link_libraries(test_${name} PRIVATE instantgs_vulkan)
      add_test(NAME ${name} COMMAND test_${name})
    endforeach()
    add_executable(test_vulkan_context src/train/test_vulkan_context.cpp)
    target_link_libraries(test_vulkan_context PRIVATE instantgs_vulkan)
    add_test(NAME vulkan_context COMMAND test_vulkan_context)

    add_executable(test_training_loop src/train/test_training_loop.cpp)
    target_link_libraries(test_training_loop PRIVATE instantgs_vulkan)
    add_test(NAME training_loop COMMAND test_training_loop)

    set(INSTANTGS_STUMP_SCENE "" CACHE PATH "Optional Stump scene with images_8 for training and resume verification")
    if(INSTANTGS_STUMP_SCENE)
      add_executable(test_stump tests/train/test_stump.cpp)
      target_link_libraries(test_stump PRIVATE instantgs_vulkan)
      add_test(NAME stump_resume COMMAND test_stump "${INSTANTGS_STUMP_SCENE}")
    endif()

    add_executable(test_lpips tests/train/test_lpips.cpp)
    target_link_libraries(test_lpips PRIVATE instantgs_vulkan)
    add_test(NAME lpips COMMAND test_lpips)
    add_executable(test_evaluation src/train/test_training_loop.cpp)
    target_link_libraries(test_evaluation PRIVATE instantgs_vulkan)
    target_compile_definitions(test_evaluation PRIVATE INSTANTGS_TEST_EVALUATION=1)
    add_test(NAME evaluation COMMAND test_evaluation)

    add_executable(test_sh_convergence src/train/test_training_loop.cpp)
    target_link_libraries(test_sh_convergence PRIVATE instantgs_vulkan)
    target_compile_definitions(test_sh_convergence PRIVATE INSTANTGS_TEST_SH_CONVERGENCE=1)
    add_test(NAME sh_convergence COMMAND test_sh_convergence)
    set_tests_properties(vulkan_adam vulkan_loss vulkan_context training_loop evaluation sh_convergence
                         PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()

if(TARGET instantgs_vulkan)
  message(STATUS "Vulkan SDK and glslangValidator found; Vulkan context and shader targets enabled")
  message(STATUS "Vulkan training pipeline enabled (experimental differentiable rasterizer; CPU training fallback disabled)")
else()
  message(STATUS "Vulkan targets disabled by configuration or missing SDK/compiler")
endif()
