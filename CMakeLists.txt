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
# The production model is `stage11r3` (PRODUCTION_MODEL in python/bgsage/weights.py),
# a 24-NN layout: Stage 9's 17 standard pair NNs (sl_s9_*), with nets 00
# (purerace) and 05 (att_race) replaced by their S11R3 retrainings
# (sl_s11r3_*), plus 7 backgame/containment specialists (sl_s11r_bg_*).  All
# three families are required — omitting any makes BgBotAnalyzer() fail at
# runtime ("Failed to load weights"), which the build itself would not catch.
#
# WHEN PROMOTING A NEW PRODUCTION MODEL: add its weight-file pattern here, and
# keep the BGSAGE_MIN_WEIGHTS floor below in step with the new file count.
file(GLOB BGSAGE_MODEL_WEIGHTS
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s9_*.weights.best"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s11_*.weights.best"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s11r_*.weights.best"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s11r3_*.weights.best")

# Drop training artifacts the registry never loads (e.g. the TD-init variant
# sl_s11_bg_deep_tdinit) — they'd be dead weight in every wheel.
list(FILTER BGSAGE_MODEL_WEIGHTS EXCLUDE REGEX "_tdinit\\.weights\\.best$")

# stage11r3 resolves to 21 distinct files (12 sl_s9_* after NN sharing, 2
# sl_s11r3_* and 7 sl_s11r_bg_*); stage11r and stage11 (kept for comparison)
# add the two sl_s9_* nets S11R3 replaces and the 7 sl_s11_bg_*.  The glob
# picks up all 19 sl_s9_* files, so 35 is the expected count; require at least
# 28 so a partial checkout, or one specialist family missing altogether, fails
# the build loudly rather than shipping a wheel that cannot construct an
# analyzer.  The two S11R3 nets are too few for that floor to notice, so they
# are required by name below.
set(BGSAGE_MIN_WEIGHTS 28)
list(LENGTH BGSAGE_MODEL_WEIGHTS BGSAGE_N_WEIGHTS)

if(BGSAGE_N_WEIGHTS LESS BGSAGE_MIN_WEIGHTS)
    message(FATAL_ERROR
        "Only ${BGSAGE_N_WEIGHTS} model weight files found under "
        "${CMAKE_CURRENT_SOURCE_DIR}/models/ (need at least ${BGSAGE_MIN_WEIGHTS}). "
        "The production model needs both sl_s9_*.weights.best and "
        "sl_s11r_*.weights.best to be present for the wheel build.")
endif()

foreach(BGSAGE_NET sl_s11r3_purerace sl_s11r3_att_race)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/${BGSAGE_NET}.weights.best")
        message(FATAL_ERROR
            "models/${BGSAGE_NET}.weights.best is missing; the production model "
            "stage11r3 needs it for the wheel build.")
    endif()
endforeach()

message(STATUS "bgsage: bundling ${BGSAGE_N_WEIGHTS} model weight files")

install(FILES ${BGSAGE_MODEL_WEIGHTS}
    DESTINATION bgsage/_assets/models)

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/data/bearoff_1sided.db"
    DESTINATION bgsage/_assets/data)
