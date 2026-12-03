# Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for oblinfer.
add_library(oblinfer_third_party_spdlog STATIC
  src/async.cpp
  src/bundled_fmtlib_format.cpp
  src/cfg.cpp
  src/color_sinks.cpp
  src/file_sinks.cpp
  src/spdlog.cpp
  src/stdout_sinks.cpp)
add_library(spdlog::spdlog ALIAS oblinfer_third_party_spdlog)

target_compile_features(oblinfer_third_party_spdlog PUBLIC cxx_std_11)
target_compile_definitions(oblinfer_third_party_spdlog PUBLIC SPDLOG_COMPILED_LIB)
target_include_directories(oblinfer_third_party_spdlog SYSTEM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(oblinfer_third_party_spdlog PUBLIC Threads::Threads)
