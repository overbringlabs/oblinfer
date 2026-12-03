# oblinfer_text: tokenizer, Jinja adapter, ChatFormat, StreamParser (CUDA-free).
add_library(oblinfer_text STATIC
  unicode.cpp
  tokenizer.cpp
  pyjson.cpp
  jinja.cpp
  chat.cpp
)
oblinfer_internal_includes(oblinfer_text)
target_include_directories(oblinfer_text PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(oblinfer_text PUBLIC nlohmann_json::nlohmann_json PRIVATE oblinfer_jinja oblinfer_utf8proc)
