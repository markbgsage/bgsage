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
# The production model is `stage12` (PRODUCTION_MODEL in python/bgsage/weights.py),
# a 2-file HybridNNUE-Funnel layout (`sl_s12_purerace.hnfl` + `sl_s12_contact_20h.hnfl`).
# Historical Stage 11 comparison models (`stage11r3`, `stage11r`, `stage11`:
# Stage 9's 17 standard pair NNs `sl_s9_*`, S11R3 retrainings `sl_s11r3_*`, and
# 7 backgame/containment specialists `sl_s11_bg_*` / `sl_s11r_bg_*`) remain
# bundled for comparison. Omitting any required production file makes
# BgBotAnalyzer() fail at runtime, which the C++ compile itself would not catch.
#
# WHEN PROMOTING A NEW PRODUCTION MODEL: add its weight-file pattern here, and
# keep the BGSAGE_MIN_WEIGHTS floor below in step with the new file count.
file(GLOB BGSAGE_MODEL_WEIGHTS
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s9_*.weights.best"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s11_*.weights.best"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s11r_*.weights.best"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s11r3_*.weights.best"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s12_*.hnfl"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s13_*.hnfl"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/sl_s13_*.dcfn")

# Drop training artifacts the registry never loads (e.g. the TD-init variant
# sl_s11_bg_deep_tdinit) — they'd be dead weight in every wheel.
list(FILTER BGSAGE_MODEL_WEIGHTS EXCLUDE REGEX "_tdinit\\.weights\\.best$")

# stage12 resolves to 2 `.hnfl` files; stage11r3, stage11r and stage11 (kept for
# comparison) resolve across 19 sl_s9_*, 2 sl_s11r3_*, 7 sl_s11r_bg_* and 7
# sl_s11_bg_* files (37 files total). Require at least 30 overall plus explicit
# by-name checks on both small families (`sl_s12_*` and `sl_s11r3_*`) so a
# partial checkout fails loudly at configure time rather than shipping a broken wheel.
set(BGSAGE_MIN_WEIGHTS 30)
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
            "models/${BGSAGE_NET}.weights.best is missing; stage11r3 needs it "
            "for the wheel build.")
    endif()
endforeach()

foreach(BGSAGE_HNFL sl_s12_purerace sl_s12_contact_20h)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/${BGSAGE_HNFL}.hnfl")
        message(FATAL_ERROR
            "models/${BGSAGE_HNFL}.hnfl is missing; the production model "
            "stage12 needs it for the wheel build.")
    endif()
endforeach()

foreach(BGSAGE_S13_FILE sl_s13_purerace.hnfl sl_s13_contact_20h.hnfl sl_s13_cubeful.dcfn)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/${BGSAGE_S13_FILE}")
        message(FATAL_ERROR
            "models/${BGSAGE_S13_FILE} is missing; experimental model "
            "stage13 needs it for the wheel build.")
    endif()
endforeach()

message(STATUS "bgsage: bundling ${BGSAGE_N_WEIGHTS} model weight files")

install(FILES ${BGSAGE_MODEL_WEIGHTS}
    DESTINATION bgsage/_assets/models)

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/data/bearoff_1sided.db"
    DESTINATION bgsage/_assets/data)
