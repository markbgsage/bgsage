cmake_minimum_required(VERSION 3.18)
project(nn_arch_exp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    set(OPT_FLAGS /O2 /fp:fast /GL /arch:AVX2 /DNOMINMAX)
else()
    set(OPT_FLAGS -O3 -ffast-math -funroll-loops -mavx2 -mfma)
endif()

set(BGSAGE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

find_package(Threads REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(nn_arch_micro baseline_micro.cpp)
target_include_directories(nn_arch_micro PRIVATE "${BGSAGE_ROOT}/cpp/include")
target_compile_options(nn_arch_micro PRIVATE ${OPT_FLAGS})
target_link_libraries(nn_arch_micro PRIVATE
    "${BGSAGE_ROOT}/build/multi_ply_baseline/bgbot_lib.lib"
    Threads::Threads
)
