# Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for oblinfer.
add_library(oblinfer_jinja STATIC
  jinja/json.cpp
  jinja/lexer.cpp
  jinja/parser.cpp
  jinja/runtime.cpp
  jinja/string.cpp
  jinja/value.cpp
  jinja/unicode.cpp
  jinja/utf8_support.cpp
)
target_include_directories(oblinfer_jinja PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(oblinfer_jinja PUBLIC oblinfer_utf8proc nlohmann_json::nlohmann_json)
