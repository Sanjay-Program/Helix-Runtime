cmake_minimum_required(VERSION 3.16)
project(bdna VERSION 2.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Options
option(BDNA_BUILD_TESTS "Build tests" ON)
option(BDNA_BUILD_BENCHMARKS "Build benchmarks" ON)
option(BDNA_BUILD_PYTHON "Build Python bindings" OFF)
option(BDNA_USE_OPENMP "Use OpenMP for multi-threading" OFF)
option(BDNA_USE_CUDA "Build CUDA backend" OFF)
option(BDNA_USE_METAL "Build Metal backend (macOS)" OFF)
set(BDNA_TINYSTORIES_MODEL "" CACHE FILEPATH
    "Path to an external TinyStories model.safetensors checkpoint")
set(BDNA_TINYSTORIES_REFERENCE_DIR "" CACHE PATH
    "Directory containing the pinned TinyStories gpt.py reference implementation")

# Compiler flags
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -Wextra -O3 -fPIC -ffast-math")
set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} -g -O0 -fsanitize=address")
set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O3 -DNDEBUG -ffast-math -funroll-loops -fomit-frame-pointer")

# Detect architecture and SIMD
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=native")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=armv8.2-a+fp16+dotprod")
endif()

if(BDNA_USE_OPENMP)
    find_package(OpenMP REQUIRED)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fopenmp")
endif()
find_package(Threads REQUIRED)

# Source files
set(BDNA_CORE_SRC
    src/core/tensor.c
    src/core/memory.c
    src/core/thread.c
    src/core/math.c
    src/core/fp16.c
    src/core/amp.c
    src/core/dist.c
    src/simd/detect.c
    src/simd/simd_avx2.c
    src/simd/simd_neon.c
    src/simd/simd_scalar.c
    src/simd/simd_dispatch.c
    src/simd/generated_kernels.c
    src/ops/blas.c
    src/nn/layers.c
    src/nn/activations.c
    src/cv/image.c
    src/cv/detect.c
    src/cv/track.c
    src/graph/graph_ir.c
    src/ml/classic_ml.c
    src/quant/quantize.c
    src/tree/isolation_forest.c
    src/tree/gbdt.c
    src/nn/optimizer.c
    src/nn/moe.c
    src/nn/ssm.c
    src/nn/lora.c
    src/pipeline/decoding.c
    src/nlp/tokenizer.c
    src/rl/rl_core.c
    src/speech/speech_core.c
    src/gnn/gnn_core.c
    src/cv_adv/cv_core.c
    src/math_adv/decomp.c
    src/graphml/tgn.c
    src/cv/image.c
    src/onnx/onnx_parser.c
    src/pipeline/pipeline.c
    src/pipeline/dataloader.c
    src/model/model.c
)

# Static library
add_library(bdna_static STATIC ${BDNA_CORE_SRC})
target_include_directories(bdna_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(bdna_static PROPERTIES OUTPUT_NAME bdna)

# Shared library
add_library(bdna_shared SHARED ${BDNA_CORE_SRC})
target_include_directories(bdna_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(bdna_shared PROPERTIES OUTPUT_NAME bdna)

# Link math library
find_library(MATH_LIBRARY m)
if(MATH_LIBRARY)
    target_link_libraries(bdna_static PUBLIC ${MATH_LIBRARY})
    target_link_libraries(bdna_shared PUBLIC ${MATH_LIBRARY})
endif()

if(THREADS_FOUND)
    target_link_libraries(bdna_static PUBLIC Threads::Threads)
    target_link_libraries(bdna_shared PUBLIC Threads::Threads)
endif()

if(BDNA_USE_OPENMP AND OpenMP_C_FOUND)
    target_link_libraries(bdna_static PUBLIC OpenMP::OpenMP_C)
    target_link_libraries(bdna_shared PUBLIC OpenMP::OpenMP_C)
endif()

# Tests
if(BDNA_BUILD_TESTS)
    enable_testing()
    # Core Unit Tests
    add_executable(test_tensor tests/test_tensor.c)
    target_link_libraries(test_tensor PRIVATE bdna_static m)
    add_test(NAME tensor COMMAND test_tensor)

    add_executable(test_memory tests/test_memory.c)
    target_link_libraries(test_memory PRIVATE bdna_static pthread m)
    add_test(NAME memory COMMAND test_memory)

    add_executable(test_thread tests/test_thread.c)
    target_link_libraries(test_thread PRIVATE bdna_static pthread m)
    add_test(NAME thread COMMAND test_thread)

    add_executable(test_gemm tests/test_gemm.c)
    target_link_libraries(test_gemm PRIVATE bdna_static m)
    add_test(NAME gemm COMMAND test_gemm)

    add_executable(test_graph tests/test_graph.c)
    target_link_libraries(test_graph bdna_static)
    add_test(NAME graph COMMAND test_graph)

    add_executable(test_quant tests/test_quant.c)
    target_link_libraries(test_quant bdna_static)
    add_test(NAME quant COMMAND test_quant)

    add_executable(test_model tests/test_model.c)
    target_link_libraries(test_model PRIVATE bdna_static m)
    add_test(NAME model COMMAND test_model)

    add_executable(test_external_model tests/test_external_model.c)
    target_link_libraries(test_external_model PRIVATE bdna_static m)
    add_executable(test_safetensors tests/test_safetensors.c)
    target_link_libraries(test_safetensors PRIVATE bdna_static m)
    if(BDNA_TINYSTORIES_MODEL)
        add_test(NAME safetensors_loader_rejects_malformed
            COMMAND test_safetensors "${BDNA_TINYSTORIES_MODEL}")
    else()
        add_test(NAME safetensors_loader_rejects_malformed
            COMMAND test_safetensors)
    endif()
    if(BDNA_TINYSTORIES_MODEL)
        string(REPEAT "a" 255 BDNA_TINYSTORIES_LONG_PROMPT)
        add_test(NAME external_model_loader COMMAND test_external_model
            "${BDNA_TINYSTORIES_MODEL}"
            "${CMAKE_CURRENT_BINARY_DIR}/tiny-stories-logits.bin"
            "Once upon a time"
            "Tamil: தமிழ்; emoji: 😀"
            "${BDNA_TINYSTORIES_LONG_PROMPT}")
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        add_test(NAME external_model_python_api
            COMMAND ${CMAKE_COMMAND} -E env
                "BDNA_LIBRARY_PATH=$<TARGET_FILE:bdna_shared>"
                "PYTHONPATH=${CMAKE_SOURCE_DIR}/python"
                ${Python3_EXECUTABLE}
                "${CMAKE_SOURCE_DIR}/tests/test_python_external_model.py"
                --weights "${BDNA_TINYSTORIES_MODEL}")
        set_tests_properties(external_model_python_api PROPERTIES
            ENVIRONMENT "OMP_NUM_THREADS=1")
        if(BDNA_TINYSTORIES_REFERENCE_DIR)
            add_test(NAME external_model_reference
                COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_SOURCE_DIR}/tests/reference_tinystories.py"
                    --binary $<TARGET_FILE:test_external_model>
                    --weights "${BDNA_TINYSTORIES_MODEL}"
                    --reference-dir "${BDNA_TINYSTORIES_REFERENCE_DIR}")
            set_tests_properties(external_model_reference PROPERTIES
                ENVIRONMENT "OMP_NUM_THREADS=1"
                SKIP_RETURN_CODE 77)
        endif()
    endif()

    add_executable(test_tree tests/test_tree.c)
    target_link_libraries(test_tree bdna_static)
    add_test(NAME tree COMMAND test_tree)

    add_executable(test_cv tests/test_cv.c)
    target_link_libraries(test_cv bdna_static)
    add_test(NAME cv COMMAND test_cv)
    
    add_executable(test_scikit tests/test_scikit.c)
    target_link_libraries(test_scikit bdna_static)
    add_test(NAME scikit COMMAND test_scikit)

    add_executable(test_unification tests/test_unification.c)
    target_link_libraries(test_unification PRIVATE bdna_static pthread m)
    add_test(NAME unification COMMAND test_unification)

    add_executable(test_benchmark tests/test_benchmark.c)
    target_link_libraries(test_benchmark PRIVATE bdna_static pthread m)
    add_test(NAME test_benchmark COMMAND test_benchmark)
    set_tests_properties(test_benchmark PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

add_executable(test_universal tests/test_universal.c)
target_link_libraries(test_universal PRIVATE bdna_static pthread m)

add_executable(bench_cv_processing tests/bench_cv_processing.c)
target_link_libraries(bench_cv_processing bdna_static pthread m)

add_executable(bench_cv_advanced tests/bench_cv_advanced.c)
target_link_libraries(bench_cv_advanced bdna_static pthread m)

add_executable(bench_cv_supremacy tests/bench_cv_supremacy.c)
target_link_libraries(bench_cv_supremacy bdna_static pthread m)

# Benchmarks
if(BDNA_BUILD_BENCHMARKS)
    add_executable(bench_real benchmarks/bench_real.c)
    target_link_libraries(bench_real PRIVATE bdna_static pthread m)

    add_executable(bench_weather benchmarks/weather_bdna.c)
    target_link_libraries(bench_weather PRIVATE bdna_static pthread m)

    add_executable(bench_text benchmarks/text_bdna.c)
    target_link_libraries(bench_text PRIVATE bdna_static pthread m)

    add_executable(bench_external_model benchmarks/bench_external_model.c)
    target_link_libraries(bench_external_model PRIVATE bdna_static m)
endif()

# --- BENCHMARKS (Phase 16) ---
add_executable(bench_memory benchmarks/bench_memory.c)
target_link_libraries(bench_memory bdna_static pthread m)

# Examples
add_executable(example_mlp examples/example_mlp.c)
target_link_libraries(example_mlp bdna_static)

add_executable(example_quantize examples/example_quantize.c)
target_link_libraries(example_quantize bdna_static)

add_executable(example_pipeline examples/example_pipeline.c)
target_link_libraries(example_pipeline bdna_static)

install(TARGETS bdna_static bdna_shared
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)
install(FILES include/bdna.h include/bdna_memory.h include/bdna_model.h include/bdna_tensor.h DESTINATION include)
