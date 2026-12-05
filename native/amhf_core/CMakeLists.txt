cmake_minimum_required(VERSION 3.25)
project(amhf_native_core LANGUAGES CXX)

option(AMHF_NATIVE_CUDA "Build the cuSPARSE backend and the CUDA capability probe" OFF)

add_library(amhf_native_core SHARED src/core.cpp)
target_compile_features(amhf_native_core PRIVATE cxx_std_20)
set_target_properties(amhf_native_core PROPERTIES CXX_EXTENSIONS OFF CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(amhf_native_core PUBLIC include)
target_compile_definitions(amhf_native_core PRIVATE AMHF_NATIVE_BUILD)

if(AMHF_NATIVE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(amhf_native_core PRIVATE src/cuda_backend.cpp src/cuda_probe.cu src/trial_kernels.cu)
    target_link_libraries(amhf_native_core PRIVATE CUDA::cudart CUDA::cusparse CUDA::cublas)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.4)
        find_path(AMHF_NATIVE_CCCL_INCLUDE cub/device/device_segmented_scan.cuh
            HINTS ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES cccl NO_DEFAULT_PATH)
        if(AMHF_NATIVE_CCCL_INCLUDE)
            target_sources(amhf_native_core PRIVATE src/affine_scan_cuda.cu)
            target_include_directories(amhf_native_core PRIVATE ${AMHF_NATIVE_CCCL_INCLUDE})
            target_compile_definitions(amhf_native_core PRIVATE AMHF_NATIVE_HAS_CUB_SCAN)
            if(MSVC)
                target_compile_options(amhf_native_core PRIVATE
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
            endif()
        endif()
    endif()
    target_compile_options(amhf_native_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    target_compile_definitions(amhf_native_core PRIVATE AMHF_NATIVE_HAS_CUDA)
    set_target_properties(amhf_native_core PROPERTIES CUDA_ARCHITECTURES "120-real"
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO CUDA_RUNTIME_LIBRARY Shared)
endif()

option(AMHF_NATIVE_TORCH "Register resident ATen operators in the existing native core" OFF)
set(AMHF_NATIVE_TORCH_ROOT "" CACHE PATH "Installed torch package root with include/ and lib/")
if(AMHF_NATIVE_TORCH)
    if(NOT EXISTS "${AMHF_NATIVE_TORCH_ROOT}/include/torch/library.h")
        message(FATAL_ERROR "AMHF_NATIVE_TORCH_ROOT must identify the installed Torch ABI")
    endif()
    target_sources(amhf_native_core PRIVATE src/torch_resident.cpp)
    target_compile_definitions(amhf_native_core PRIVATE AMHF_NATIVE_HAS_TORCH)
    target_include_directories(amhf_native_core SYSTEM PRIVATE "${AMHF_NATIVE_TORCH_ROOT}/include")
    set(torch_components c10 torch_cpu torch)
    if(AMHF_NATIVE_CUDA)
        list(APPEND torch_components c10_cuda torch_cuda)
        target_sources(amhf_native_core PRIVATE src/torch_resident_cuda.cu)
    endif()
    foreach(component IN LISTS torch_components)
        find_library(AMHF_LIB_${component} NAMES "${component}"
            PATHS "${AMHF_NATIVE_TORCH_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
        target_link_libraries(amhf_native_core PRIVATE "${AMHF_LIB_${component}}")
    endforeach()
    if(MSVC)
        target_compile_options(amhf_native_core PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus;/Zc:preprocessor;/bigobj;/utf-8>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus,-Zc:preprocessor,-bigobj,-utf-8>)
    endif()
endif()

set(AMHF_NATIVE_CUTE_ROOT "" CACHE PATH "Optional CUTLASS C++ root for the local FP64 port tile")
if(AMHF_NATIVE_CUTE_ROOT)
    if(NOT AMHF_NATIVE_TORCH OR NOT AMHF_NATIVE_CUDA
            OR NOT EXISTS "${AMHF_NATIVE_CUTE_ROOT}/include/cute/tensor.hpp")
        message(FATAL_ERROR "The CuTe port tile requires CUDA, resident Torch and CUTLASS C++ headers")
    endif()
    target_sources(amhf_native_core PRIVATE src/cute_port_cuda.cu)
    target_include_directories(amhf_native_core SYSTEM PRIVATE "${AMHF_NATIVE_CUTE_ROOT}/include")
    target_compile_definitions(amhf_native_core PRIVATE AMHF_NATIVE_HAS_CUTE)
endif()

if(MSVC)
    target_compile_options(amhf_native_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4;/fp:precise>)
else()
    target_compile_options(amhf_native_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-ffp-contract=off>)
endif()
