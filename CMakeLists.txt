cmake_minimum_required(VERSION 3.18)

project(MiniInfer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MINI_INFER_WITH_TRT "Build TensorRT backend" ON)

add_library(mini_infer_tensor src/tensor.cpp)
target_include_directories(mini_infer_tensor PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

enable_testing()
add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE mini_infer_tensor)
add_test(NAME tensor COMMAND test_tensor)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(Threads REQUIRED)
    add_executable(test_request_queue tests/test_request_queue.cpp)
    target_include_directories(test_request_queue PRIVATE src)
    target_link_libraries(test_request_queue PRIVATE mini_infer_tensor Threads::Threads)
    add_test(NAME request_queue COMMAND test_request_queue)
    set_tests_properties(request_queue PROPERTIES TIMEOUT 15)
endif()

if(MINI_INFER_WITH_TRT)
    set(MINI_INFER_TEST_ENGINE "" CACHE FILEPATH "Dynamic 1/4/16 engine for GPU tests")
    find_package(CUDAToolkit REQUIRED)

    set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}"
        CACHE PATH "TensorRT installation directory")

    find_path(TENSORRT_INCLUDE_DIR
        NAMES NvInfer.h
        PATHS "${TENSORRT_ROOT}/include"
        NO_DEFAULT_PATH
        REQUIRED
    )

    find_library(TENSORRT_LIBRARY
        NAMES nvinfer
        PATHS "${TENSORRT_ROOT}/lib"
        NO_DEFAULT_PATH
        REQUIRED
    )

    add_library(mini_infer_trt src/trt_backend.cpp)
    target_include_directories(mini_infer_trt SYSTEM PRIVATE "${TENSORRT_INCLUDE_DIR}")
    target_link_libraries(mini_infer_trt
        PUBLIC mini_infer_tensor
        PRIVATE "${TENSORRT_LIBRARY}" CUDA::cudart
    )

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_library(mini_infer_async src/async_backend.cpp src/worker_group.cpp src/worker_events.cpp)
        target_include_directories(mini_infer_async SYSTEM PRIVATE "${TENSORRT_INCLUDE_DIR}")
        target_link_libraries(mini_infer_async PUBLIC mini_infer_trt Threads::Threads
            PRIVATE CUDA::cudart "${TENSORRT_LIBRARY}" ${CMAKE_DL_LIBS})

        add_executable(mini_infer_async_bench benchmarks/async_benchmark.cpp)
        target_link_libraries(mini_infer_async_bench PRIVATE mini_infer_async CUDA::cudart ${CMAKE_DL_LIBS})
        add_executable(mini_infer_submission_bench benchmarks/submission_benchmark.cpp)
        target_link_libraries(mini_infer_submission_bench PRIVATE mini_infer_async CUDA::cudart ${CMAKE_DL_LIBS})
        add_executable(test_async tests/test_async.cpp)
        target_link_libraries(test_async PRIVATE mini_infer_async)
        if(MINI_INFER_TEST_ENGINE)
            add_test(NAME async_inference COMMAND test_async "${MINI_INFER_TEST_ENGINE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/data/input.bin" "${CMAKE_CURRENT_SOURCE_DIR}/data/input_b.bin")
            foreach(mode direct dispatched direct_plus dispatched_plus)
                add_test(NAME async_${mode} COMMAND test_async "${MINI_INFER_TEST_ENGINE}"
                         "${CMAKE_CURRENT_SOURCE_DIR}/data/input.bin" "${CMAKE_CURRENT_SOURCE_DIR}/data/input_b.bin" ${mode})
            endforeach()
            set_tests_properties(async_inference async_direct async_dispatched async_direct_plus async_dispatched_plus PROPERTIES TIMEOUT 60)

            # Only the test executable interposes CUDA calls for fault injection.
            if(NOT BUILD_SHARED_LIBS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                add_executable(test_async_notifications tests/test_async_notifications.cpp)
                target_link_libraries(test_async_notifications PRIVATE mini_infer_async CUDA::cudart)
                target_link_options(test_async_notifications PRIVATE
                    -Wl,--wrap=cudaLaunchHostFunc -Wl,--wrap=cudaStreamQuery)
                add_test(NAME async_notifications COMMAND test_async_notifications
                    "${MINI_INFER_TEST_ENGINE}" "${CMAKE_CURRENT_SOURCE_DIR}/data/input.bin")
                set_tests_properties(async_notifications PROPERTIES TIMEOUT 30)

                add_executable(test_worker_submission tests/test_worker_submission.cpp)
                target_link_libraries(test_worker_submission PRIVATE mini_infer_async CUDA::cudart)
                target_link_options(test_worker_submission PRIVATE -Wl,--wrap=cudaMemcpyAsync)
                add_test(NAME worker_submission COMMAND test_worker_submission "${MINI_INFER_TEST_ENGINE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/data/input.bin" "${CMAKE_CURRENT_SOURCE_DIR}/data/input_b.bin")
                set_tests_properties(worker_submission PROPERTIES TIMEOUT 45)

                add_executable(test_plus_progress tests/test_plus_progress.cpp)
                target_link_libraries(test_plus_progress PRIVATE mini_infer_async CUDA::cudart)
                target_link_options(test_plus_progress PRIVATE -Wl,--wrap=epoll_wait
                    -Wl,--wrap=cudaLaunchHostFunc -Wl,--wrap=cudaStreamSynchronize)
                add_test(NAME plus_progress COMMAND test_plus_progress "${MINI_INFER_TEST_ENGINE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/data/input.bin" "${CMAKE_CURRENT_SOURCE_DIR}/data/input_b.bin")
                set_tests_properties(plus_progress PROPERTIES TIMEOUT 35)

                add_executable(test_order3 tests/test_order3.cpp)
                target_link_libraries(test_order3 PRIVATE mini_infer_async CUDA::cudart)
                target_link_options(test_order3 PRIVATE -Wl,--wrap=epoll_wait -Wl,--wrap=cudaMemcpyAsync)
                add_test(NAME async_order3 COMMAND test_order3 "${MINI_INFER_TEST_ENGINE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/data/input.bin" "${CMAKE_CURRENT_SOURCE_DIR}/data/input_b.bin")
                set_tests_properties(async_order3 PROPERTIES TIMEOUT 45)
            endif()
        endif()
    endif()

    add_executable(mini_infer_demo examples/resnet18.cpp)
    target_link_libraries(mini_infer_demo PRIVATE mini_infer_trt)

    # GPU integration test. scripts/verify_dynamic.py supplies the engine and test data.
    add_executable(test_dynamic_batch tests/test_dynamic_batch.cpp)
    target_link_libraries(test_dynamic_batch PRIVATE mini_infer_trt CUDA::cudart)

    add_executable(test_buffer_pool tests/test_buffer_pool.cpp)
    target_link_libraries(test_buffer_pool PRIVATE mini_infer_trt CUDA::cudart)
    # Opt in with an existing, trusted dynamic ResNet-18 engine.
    if(MINI_INFER_TEST_ENGINE)
        add_test(NAME buffer_pool COMMAND test_buffer_pool "${MINI_INFER_TEST_ENGINE}"
                 "${CMAKE_CURRENT_SOURCE_DIR}/data/input.bin" "${CMAKE_CURRENT_SOURCE_DIR}/data/input_b.bin")
    endif()

    add_executable(mini_infer_bench benchmarks/benchmark.cpp)
    target_link_libraries(mini_infer_bench PRIVATE mini_infer_trt CUDA::cudart)
endif()

# Optional standalone CUDA operators. The TensorRT build does not require nvcc.
option(MINI_INFER_WITH_CUDA_HEAD "Build the standalone FP32 CUDA classifier and GPU test" OFF)
if(MINI_INFER_WITH_CUDA_HEAD)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(mini_infer_cuda_head STATIC src/cuda_head.cu)
    target_include_directories(mini_infer_cuda_head PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(mini_infer_cuda_head PUBLIC CUDA::cudart)
    set_target_properties(mini_infer_cuda_head PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    add_executable(test_cuda_head tests/test_cuda_head.cpp)
    target_link_libraries(test_cuda_head PRIVATE mini_infer_cuda_head)
    add_test(NAME cuda_head COMMAND test_cuda_head)
    set_tests_properties(cuda_head PROPERTIES TIMEOUT 60)
    add_executable(mini_infer_head_bench benchmarks/cuda_head_benchmark.cpp)
    target_link_libraries(mini_infer_head_bench PRIVATE mini_infer_cuda_head mini_infer_tensor)
endif()
