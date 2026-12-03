# oblinfer_serve: the OpenAI-compatible HTTP server (cpp-httplib, SSE) over the scheduler. CUDA-free.
add_library(oblinfer_serve STATIC
  chat_server.cpp
  cli.cpp
  http_transport.cpp
  openai.cpp
)
oblinfer_internal_includes(oblinfer_serve)
target_link_libraries(oblinfer_serve
  PUBLIC oblinfer_engine oblinfer_text oblinfer_image httplib::httplib nlohmann_json::nlohmann_json spdlog::spdlog Threads::Threads)
