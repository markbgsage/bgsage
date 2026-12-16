# bgsage — top-level CMakeLists.txt for the pip (scikit-build-core) build.
#
# This file delegates the compiled-extension build to cpp/CMakeLists_cpu.txt
# (the CPU-only engine build) and then adds the install steps that place the
# pybind11 module, model weights, and bearoff database into the wheel.
#
# The dev / Docker builds continue to use cpp/CMakeLists_cpu.txt directly and
# are unaffected by this file.

cmake_minimum_required(VERSION 3.18)
project(bgsage LANGUAGES CXX)

# Don't build the benchmark / profiler executables in the wheel — just the
# pybind11 module. Dev builds leave this ON (the default in CMakeLists_cpu.txt).
set(BGBOT_BUILD_APPS OFF CACHE BOOL "Build benchmark/profiler executables")

include("${CMAKE_CURRENT_SOURCE_DIR}/cpp/CMakeLists_cpu.txt")

# Install the Python extension at the wheel root so `import bgbot_cpp` works.
# scikit-build-core's default install prefix is the site-packages root.
if(TARGET bgbot_cpp)
    install(TARGETS bgbot_cpp
        LIBRARY DESTINATION .
        RUNTIME DESTINATION .)
endif()

# Bundle the production model's weights and the bearoff database into the
# wheel, inside the `bgsage` package under `_assets/`.  `weights.py` discovers
# them there when running from an installed wheel.
#
# By default only the production model is packaged.  `stage13` (PRODUCTION_MODEL in
# python/bgsage/weights.py) is a single-file direct cubeful engine, so it
# resolves to sl_s13_cubeful.dcfn alone.  The historical comparison models --
# stage12's `.hnfl` pair and the Stage 9/11 `.weights.best` families -- stay in
# git for development but are deliberately NOT shipped: they added ~17 MB to
# every `pip install` and the production engine never loads them.  A pip user
# who asks for one of those models by name gets a FileNotFoundError out of
# WeightConfig.validate(); a source checkout still has all of them.
#
# WHEN PROMOTING A NEW PRODUCTION MODEL: list its weight files here.  This is an
# exact by-name list rather than a glob plus a file-count floor, because such a
# floor cannot say WHICH family is missing.  A renamed weight family slipped
# past it twice (sl_s11_* -> sl_s11r_*, then the move to a new file format)
# while the stale files kept the count above the threshold, and the wheel would
# have shipped without the nets the production model actually needs -- a
# failure the C++ compile itself never sees, because it surfaces only when
# BgBotAnalyzer() tries to load them at runtime.
set(BGSAGE_MODEL_WEIGHTS "")
option(BGSAGE_INCLUDE_STAGE14 "Include the experimental Stage 14 search weights" OFF)
set(BGSAGE_MODEL_FILES sl_s13_cubeful.dcfn)
if(BGSAGE_INCLUDE_STAGE14)
    list(APPEND BGSAGE_MODEL_FILES sl_s14_search.s14)
endif()
foreach(BGSAGE_WEIGHT_FILE IN LISTS BGSAGE_MODEL_FILES)
    set(BGSAGE_WEIGHT_PATH "${CMAKE_CURRENT_SOURCE_DIR}/models/${BGSAGE_WEIGHT_FILE}")
    if(NOT EXISTS "${BGSAGE_WEIGHT_PATH}")
        message(FATAL_ERROR
            "models/${BGSAGE_WEIGHT_FILE} is required for the selected wheel build.")
    endif()
    list(APPEND BGSAGE_MODEL_WEIGHTS "${BGSAGE_WEIGHT_PATH}")
endforeach()

list(LENGTH BGSAGE_MODEL_WEIGHTS BGSAGE_N_WEIGHTS)
message(STATUS "bgsage: bundling ${BGSAGE_N_WEIGHTS} model weight file(s)")

install(FILES ${BGSAGE_MODEL_WEIGHTS}
    DESTINATION bgsage/_assets/models)

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/data/bearoff_1sided.db"
    DESTINATION bgsage/_assets/data)
