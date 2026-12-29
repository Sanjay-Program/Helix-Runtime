cmake_minimum_required(VERSION 3.16)
project(bdna VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Options
option(BDNA_BUILD_TESTS "Build tests" ON)
option(BDNA_BUILD_BENCHMARKS "Build benchmarks" ON)
option(BDNA_BUILD_EXAMPLES "Build examples" ON)
option(BDNA_BUILD_PYTHON "Build Python bindings" OFF)
option(BDNA_USE_OPENMP "Use OpenMP for multi-threading" OFF)
option(BDNA_USE_CUDA "Build CUDA backend" OFF)
option(BDNA_USE_METAL "Build Metal backend (macOS)" OFF)
option(HELIX_ENABLE_VULKAN "Enable Vulkan compute backend (runtime dlopen loader)" ON)
option(HELIX_ENABLE_CUDA "Enable optional NVIDIA CUDA backend probe/build" OFF)
option(HELIX_ENABLE_ROCM "Enable optional AMD ROCm backend probe/build" OFF)
option(HELIX_ENABLE_INTEL_GPU "Enable optional Intel GPU backend alias" ON)
set(BDNA_TINYSTORIES_MODEL "" CACHE FILEPATH
    "Path to an external TinyStories model.safetensors checkpoint")
set(BDNA_TINYSTORIES_REFERENCE_DIR "" CACHE PATH
    "Directory containing the pinned TinyStories gpt.py reference implementation")
set(BDNA_LLAMA_MODEL "" CACHE FILEPATH
    "Path to an external Llama-family F32 Safetensors checkpoint")
set(BDNA_LLAMA_CONFIG "" CACHE FILEPATH
    "Path to the checkpoint's Hugging Face config.json")
set(BDNA_LLAMA_REFERENCE_DIR "" CACHE PATH
    "Directory containing the pinned Llama-family tokenizer assets")

# Compiler flags
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -Wextra -O3 -fPIC -ffast-math")
set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} -g -O0 -fsanitize=address")
set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O3 -DNDEBUG -ffast-math -funroll-loops -fomit-frame-pointer")

# Compile portable code for the compiler's default target. Keep AVX2 code in
# target-specific translation units and select it only after runtime checks.
set(BDNA_BUILD_AVX2_KERNELS OFF)
set(BDNA_BUILD_AVX512_VNNI_KERNELS OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        set(BDNA_BUILD_AVX2_KERNELS ON)
        set_source_files_properties(
            src/simd/simd_avx2.c
            src/simd/generated_kernels.c
            src/gguf/qwen_quant_avx2.c
            PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        set(BDNA_BUILD_AVX512_VNNI_KERNELS ON)
        set_source_files_properties(
            src/gguf/qwen_quant_vnni.c
            src/gguf/qwen_quant_p16.c
            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni")
    endif()
endif()

if(BDNA_USE_OPENMP)
    find_package(OpenMP REQUIRED)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fopenmp")
endif()
find_package(Threads REQUIRED)
find_path(PCRE2_INCLUDE_DIR pcre2.h)
find_library(PCRE2_8_LIBRARY NAMES pcre2-8)
if(NOT PCRE2_INCLUDE_DIR OR NOT PCRE2_8_LIBRARY)
    message(FATAL_ERROR "PCRE2 8-bit development files are required")
endif()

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
    src/onnx/onnx_parser.c
    src/pipeline/pipeline.c
    src/pipeline/dataloader.c
    src/model/model.c
    src/gguf/gguf.c
    src/gguf/qwen_quant.c
    src/gguf/qwen_quant_avx2.c
    src/gguf/qwen_quant_vnni.c
    src/gguf/qwen_quant_p16.c
    src/gguf/qwen3_tokenizer.c
    src/gguf/qwen3.c
    src/runtime/helix_runtime.c
    src/scheduler/kv_paged.c
    src/scheduler/batch_scheduler.c
    src/platform/helix_registry.c
    src/platform/helix_model_mgr.c
    src/platform/helix_client.c
    src/platform/helix_batch_engine.c
    src/backend/backend_detect.c
    src/backend/backend_registry.c
    src/backend/cpu/cpu_backend.c
    src/backend/vulkan/vulkan_backend.c
    src/backend/cuda/cuda_backend.c
    src/backend/rocm/rocm_backend.c
    src/backend/intel/intel_backend.c
    src/backend/metal/metal_backend.c
    src/telemetry/energy.c
    src/arch/arch_registry.c
    src/quant/quant_registry.c
    src/backend/mem_manager.c
    src/graph/exec_planner.c
    src/format/model_format.c
    src/arch/arch_validate.c
    src/graph/op_graph.c
    src/scheduler/kv_prefix.c
    src/scheduler/kv_mla.c
    src/moe/moe_engine.c
    src/dist/dist_runtime.c
    src/model/st_runner.c
    src/model/moe_runner.c
)

# Static library
add_library(bdna_static STATIC ${BDNA_CORE_SRC})
target_include_directories(bdna_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(bdna_static PRIVATE ${PCRE2_INCLUDE_DIR})
target_link_libraries(bdna_static PUBLIC ${PCRE2_8_LIBRARY} ${CMAKE_DL_LIBS})
set_target_properties(bdna_static PROPERTIES OUTPUT_NAME bdna)

# Shared library
add_library(bdna_shared SHARED ${BDNA_CORE_SRC})
target_include_directories(bdna_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(bdna_shared PRIVATE ${PCRE2_INCLUDE_DIR})
target_link_libraries(bdna_shared PUBLIC ${PCRE2_8_LIBRARY} ${CMAKE_DL_LIBS})
set_target_properties(bdna_shared PROPERTIES OUTPUT_NAME bdna)
if(BDNA_BUILD_AVX2_KERNELS)
    target_compile_definitions(bdna_static PRIVATE BDNA_HAVE_AVX2_KERNELS=1)
    target_compile_definitions(bdna_shared PRIVATE BDNA_HAVE_AVX2_KERNELS=1)
endif()
if(BDNA_BUILD_AVX512_VNNI_KERNELS)
    target_compile_definitions(bdna_static PRIVATE BDNA_HAVE_AVX512_VNNI_KERNELS=1)
    target_compile_definitions(bdna_shared PRIVATE BDNA_HAVE_AVX512_VNNI_KERNELS=1)
endif()

if(HELIX_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90" CACHE STRING "Target CUDA SM architectures")
    target_sources(bdna_static PRIVATE src/backend/cuda/helix_cuda_kernels.cu)
    target_sources(bdna_shared PRIVATE src/backend/cuda/helix_cuda_kernels.cu)
    target_compile_definitions(bdna_static PUBLIC HELIX_HAVE_CUDA=1)
    target_compile_definitions(bdna_shared PUBLIC HELIX_HAVE_CUDA=1)
    target_link_libraries(bdna_static PUBLIC CUDA::cudart CUDA::cublas)
    target_link_libraries(bdna_shared PUBLIC CUDA::cudart CUDA::cublas)
endif()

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

    add_executable(test_public_api tests/test_public_api.c)
    target_link_libraries(test_public_api PRIVATE bdna_static m)
    add_test(NAME public_api COMMAND test_public_api)

    add_executable(test_gguf tests/test_gguf.c)
    target_link_libraries(test_gguf PRIVATE bdna_static m)
    add_test(NAME gguf COMMAND test_gguf)

    add_executable(test_qwen_quant tests/test_qwen_quant.c)
    target_link_libraries(test_qwen_quant PRIVATE bdna_static m)
    if(BDNA_BUILD_AVX2_KERNELS)
        target_compile_definitions(test_qwen_quant PRIVATE BDNA_HAVE_AVX2_KERNELS=1)
    endif()
    if(BDNA_BUILD_AVX512_VNNI_KERNELS)
        target_compile_definitions(test_qwen_quant PRIVATE BDNA_HAVE_AVX512_VNNI_KERNELS=1)
    endif()
    add_test(NAME qwen_quant COMMAND test_qwen_quant)

    add_executable(test_helix_api tests/test_helix_api.c)
    target_link_libraries(test_helix_api PRIVATE bdna_static m pthread)
    add_test(NAME helix_api COMMAND test_helix_api)

    add_executable(test_scheduler tests/test_scheduler.c)
    target_link_libraries(test_scheduler PRIVATE bdna_static m pthread)
    add_test(NAME scheduler COMMAND test_scheduler)

    add_executable(test_registry tests/test_registry.c)
    target_link_libraries(test_registry PRIVATE bdna_static m pthread)
    add_test(NAME registry COMMAND test_registry)

    add_executable(test_model_mgr tests/test_model_mgr.c)
    target_link_libraries(test_model_mgr PRIVATE bdna_static m pthread)
    add_test(NAME model_mgr COMMAND test_model_mgr)

    add_executable(test_continuous_batch tests/test_continuous_batch.c)
    target_link_libraries(test_continuous_batch PRIVATE bdna_static m pthread)
    add_test(NAME continuous_batch COMMAND test_continuous_batch)

    add_executable(test_backends tests/test_backends.c)
    target_link_libraries(test_backends PRIVATE bdna_static m pthread ${CMAKE_DL_LIBS})
    add_test(NAME backends COMMAND test_backends)

    add_executable(test_vulkan_qwen3 tests/test_vulkan_qwen3.c)
    target_link_libraries(test_vulkan_qwen3 PRIVATE bdna_static m pthread ${CMAKE_DL_LIBS})
    add_test(NAME vulkan_qwen3 COMMAND test_vulkan_qwen3)

    add_executable(test_helix50_foundation tests/test_helix50_foundation.c)
    target_link_libraries(test_helix50_foundation PRIVATE bdna_static m pthread ${CMAKE_DL_LIBS})
    add_test(NAME helix50_foundation COMMAND test_helix50_foundation)
    set_tests_properties(helix50_foundation PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_model_format tests/test_model_format.c)
    target_link_libraries(test_model_format PRIVATE bdna_static m pthread ${CMAKE_DL_LIBS})
    add_test(NAME model_format COMMAND test_model_format)
    set_tests_properties(model_format PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_arch_graph tests/test_arch_graph.c)
    target_link_libraries(test_arch_graph PRIVATE bdna_static m pthread ${CMAKE_DL_LIBS})
    add_test(NAME arch_graph COMMAND test_arch_graph)
    set_tests_properties(arch_graph PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(test_kv_advanced tests/test_kv_advanced.c)
    target_link_libraries(test_kv_advanced PRIVATE bdna_static m pthread)
    add_test(NAME kv_advanced COMMAND test_kv_advanced)

    add_executable(test_moe_engine tests/test_moe_engine.c)
    target_link_libraries(test_moe_engine PRIVATE bdna_static m pthread)
    add_test(NAME moe_engine COMMAND test_moe_engine)

    add_executable(test_dist_runtime tests/test_dist_runtime.c)
    target_link_libraries(test_dist_runtime PRIVATE bdna_static m pthread)
    add_test(NAME dist_runtime COMMAND test_dist_runtime)

    add_executable(test_st_e2e tests/test_st_e2e.c)
    target_link_libraries(test_st_e2e PRIVATE bdna_static m pthread)
    add_test(NAME st_e2e COMMAND test_st_e2e)

    add_executable(test_moe_e2e tests/test_moe_e2e.c)
    target_link_libraries(test_moe_e2e PRIVATE bdna_static m pthread)
    add_test(NAME moe_e2e COMMAND test_moe_e2e)

    add_executable(test_dist_multiproc tests/test_dist_multiproc.c)
    target_link_libraries(test_dist_multiproc PRIVATE bdna_static m pthread)
    add_test(NAME dist_multiproc COMMAND test_dist_multiproc)

    add_executable(test_helix60_core tests/test_helix60_core.c)
    target_link_libraries(test_helix60_core PRIVATE bdna_static m pthread ${CMAKE_DL_LIBS})
    add_test(NAME helix60_core COMMAND test_helix60_core)

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME python_api
            COMMAND ${CMAKE_COMMAND} -E env
                "BDNA_LIBRARY_PATH=$<TARGET_FILE:bdna_shared>"
                "PYTHONPATH=${CMAKE_SOURCE_DIR}/python"
                ${Python3_EXECUTABLE}
                "${CMAKE_SOURCE_DIR}/tests/test_python_api.py")
    endif()

    add_executable(test_external_model tests/test_external_model.c)
    target_link_libraries(test_external_model PRIVATE bdna_static m)
    add_executable(test_llama_model tests/test_llama_model.c)
    target_link_libraries(test_llama_model PRIVATE bdna_static m)
    add_executable(test_llama_quantized tests/test_llama_quantized.c)
    target_link_libraries(test_llama_quantized PRIVATE bdna_static m)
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
    if(BDNA_LLAMA_MODEL OR BDNA_LLAMA_CONFIG OR BDNA_LLAMA_REFERENCE_DIR)
        if(NOT BDNA_LLAMA_MODEL OR NOT BDNA_LLAMA_CONFIG OR
           NOT BDNA_LLAMA_REFERENCE_DIR)
            message(FATAL_ERROR
                "Set BDNA_LLAMA_MODEL, BDNA_LLAMA_CONFIG, and "
                "BDNA_LLAMA_REFERENCE_DIR together")
        endif()
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        add_test(NAME llama_smollm_reference
            COMMAND ${Python3_EXECUTABLE}
                "${CMAKE_SOURCE_DIR}/tests/reference_smollm.py"
                --binary $<TARGET_FILE:test_llama_model>
                --library $<TARGET_FILE:bdna_shared>
                --weights "${BDNA_LLAMA_MODEL}"
                --config "${BDNA_LLAMA_CONFIG}"
                --reference-dir "${BDNA_LLAMA_REFERENCE_DIR}")
        set_tests_properties(llama_smollm_reference PROPERTIES
            ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;PYTHONPATH=${CMAKE_SOURCE_DIR}/python"
            TIMEOUT 900)
        add_test(NAME llama_smollm_q8_format
            COMMAND test_llama_quantized
                "${BDNA_LLAMA_MODEL}" "${BDNA_LLAMA_CONFIG}"
                "${CMAKE_CURRENT_BINARY_DIR}/smollm-test.bdq8")
        add_test(NAME llama_smollm_q8_quality
            COMMAND ${Python3_EXECUTABLE}
                "${CMAKE_SOURCE_DIR}/tests/reference_smollm.py"
                --binary $<TARGET_FILE:test_llama_model>
                --library $<TARGET_FILE:bdna_shared>
                --weights "${BDNA_LLAMA_MODEL}"
                --config "${BDNA_LLAMA_CONFIG}"
                --reference-dir "${BDNA_LLAMA_REFERENCE_DIR}"
                --native-q8)
        set_tests_properties(llama_smollm_q8_quality PROPERTIES
            ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;PYTHONPATH=${CMAKE_SOURCE_DIR}/python"
            TIMEOUT 900)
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

if(BDNA_BUILD_TESTS)
    add_executable(test_universal tests/test_universal.c)
    target_link_libraries(test_universal PRIVATE bdna_static pthread m)
endif()

# Release defines NDEBUG, but test checks must remain active in every build type.
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    foreach(test_target IN ITEMS
            test_tensor
            test_memory
            test_thread
            test_gemm
            test_graph
            test_quant
            test_model
            test_public_api
            test_external_model
            test_llama_model
            test_llama_quantized
            test_safetensors
            test_tree
            test_cv
            test_scikit
            test_vulkan_qwen3
            test_helix50_foundation
            test_model_format
            test_arch_graph
            test_kv_advanced
            test_moe_engine
            test_dist_runtime
            test_st_e2e
            test_moe_e2e
            test_dist_multiproc
            test_helix60_core
            test_unification
            test_benchmark
            test_universal)
        if(TARGET ${test_target})
            target_compile_options(${test_target} PRIVATE -UNDEBUG)
        endif()
    endforeach()
endif()

# Benchmarks
if(BDNA_BUILD_BENCHMARKS)
    add_executable(bench_cv_processing tests/bench_cv_processing.c)
    target_link_libraries(bench_cv_processing bdna_static pthread m)

    add_executable(bench_cv_advanced tests/bench_cv_advanced.c)
    target_link_libraries(bench_cv_advanced bdna_static pthread m)

    add_executable(bench_cv_supremacy tests/bench_cv_supremacy.c)
    target_link_libraries(bench_cv_supremacy bdna_static pthread m)

    add_executable(bench_real benchmarks/bench_real.c)
    target_link_libraries(bench_real PRIVATE bdna_static pthread m)

    add_executable(bench_weather benchmarks/weather_bdna.c)
    target_link_libraries(bench_weather PRIVATE bdna_static pthread m)

    add_executable(bench_text benchmarks/text_bdna.c)
    target_link_libraries(bench_text PRIVATE bdna_static pthread m)

    add_executable(bench_external_model benchmarks/bench_external_model.c)
    target_link_libraries(bench_external_model PRIVATE bdna_static m)

    add_executable(phase3_memory_probe benchmarks/phase3_memory_probe.c)
    target_link_libraries(phase3_memory_probe PRIVATE bdna_static m)

    add_executable(bench_qwen_kernels benchmarks/bench_qwen_kernels.c)
    target_link_libraries(bench_qwen_kernels PRIVATE bdna_static m)

    # --- BENCHMARKS (Phase 16) ---
    add_executable(bench_memory benchmarks/bench_memory.c)
    target_link_libraries(bench_memory bdna_static pthread m)
endif()

# Examples
if(BDNA_BUILD_EXAMPLES)
    add_executable(example_mlp examples/example_mlp.c)
    target_link_libraries(example_mlp bdna_static)

    add_executable(example_quantize examples/example_quantize.c)
    target_link_libraries(example_quantize bdna_static)

    add_executable(example_pipeline examples/example_pipeline.c)
    target_link_libraries(example_pipeline bdna_static)
endif()

add_executable(helix src/cli/helix_cli.c src/cli/helix_platform_cli.c)
target_link_libraries(helix PRIVATE bdna_static m pthread)

add_executable(helix-server server/helix_server.c)
target_link_libraries(helix-server PRIVATE bdna_static m pthread)

install(TARGETS bdna_static bdna_shared helix helix-server
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)
install(FILES include/bdna.h include/bdna_memory.h include/bdna_model.h include/bdna_tensor.h include/bdna_gguf.h include/bdna_qwen_quant.h include/bdna_qwen3.h DESTINATION include)
install(FILES include/helix/version.h include/helix/model.h include/helix/runtime.h include/helix/server.h DESTINATION include/helix)
