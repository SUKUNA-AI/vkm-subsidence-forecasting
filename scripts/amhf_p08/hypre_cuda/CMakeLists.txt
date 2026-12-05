cmake_minimum_required(VERSION 3.25)
project(amhf_hypre_cuda LANGUAGES CXX)

find_package(CUDAToolkit REQUIRED)
find_package(HYPRE 3.2.1 CONFIG REQUIRED)

add_executable(amhf_hypre_cuda ../../amhf_p07/hypre_ij.cpp)
target_compile_features(amhf_hypre_cuda PRIVATE cxx_std_20)
target_compile_definitions(amhf_hypre_cuda PRIVATE AMHF_HYPRE_CUDA)
target_link_libraries(amhf_hypre_cuda PRIVATE HYPRE::HYPRE CUDA::cudart)
if(WIN32)
    target_link_libraries(amhf_hypre_cuda PRIVATE Psapi)
endif()
