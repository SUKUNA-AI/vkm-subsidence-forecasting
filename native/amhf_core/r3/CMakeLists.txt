cmake_minimum_required(VERSION 3.25)
project(amhf_r3_normalization LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
set(AMHF_NATIVE_TORCH_ROOT "" CACHE PATH "Torch package root containing include/ and lib/")
add_library(amhf_r3_normalization SHARED ../src/r3_normalization.cpp ../src/r3_normalization.cu)
set_target_properties(amhf_r3_normalization PROPERTIES CUDA_ARCHITECTURES "120-real"
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO CUDA_RUNTIME_LIBRARY Shared
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_include_directories(amhf_r3_normalization SYSTEM PRIVATE "${AMHF_NATIVE_TORCH_ROOT}/include")
target_link_libraries(amhf_r3_normalization PRIVATE CUDA::cudart)
foreach(component c10 c10_cuda torch torch_cpu torch_cuda)
    find_library(LIB_${component} NAMES "${component}"
        PATHS "${AMHF_NATIVE_TORCH_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    target_link_libraries(amhf_r3_normalization PRIVATE "${LIB_${component}}")
endforeach()
target_compile_options(amhf_r3_normalization PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>)
if(MSVC)
    target_compile_options(amhf_r3_normalization PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus;/Zc:preprocessor;/bigobj;/utf-8;/fp:strict>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus,-Zc:preprocessor,-bigobj,-utf-8>)
else()
    target_compile_options(amhf_r3_normalization PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>)
endif()
