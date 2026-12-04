# Text goldens (CPU): tokenizer, chat renders, StreamParser, Python-compat JSON helpers.
oblinfer_add_test(NAME text_tokenizer SOURCES test_tokenizer.cpp LIBS oblinfer_text TIMEOUT 300)
oblinfer_add_test(NAME text_nemotron_tokenizer SOURCES test_nemotron_tokenizer.cpp LIBS oblinfer_text TIMEOUT 300)
oblinfer_add_test(NAME text_chat SOURCES test_chat.cpp LIBS oblinfer_text TIMEOUT 300)
oblinfer_add_test(NAME text_stream SOURCES test_stream.cpp LIBS oblinfer_text TIMEOUT 300)
oblinfer_add_test(NAME text_pyjson SOURCES test_pyjson.cpp LIBS oblinfer_text)
# Render cache: incremental renders of growing, edited and interleaved conversations against cold renders.
oblinfer_add_test(NAME text_render_cache SOURCES test_render_cache.cpp LIBS oblinfer_text TIMEOUT 600)
# Captured chat requests (optional local data): cold vs incremental renders; skipped when no directory is set.
set(OBLINFER_TRACE_DIRS "" CACHE STRING "Directories of captured chat requests for text_traces (;-separated)")
oblinfer_add_test(NAME text_traces SOURCES trace_render.cpp LIBS oblinfer_text ARGS ${OBLINFER_TRACE_DIRS} TIMEOUT 600)

# Plain-mode (Qwen-family) tool calls: synthetic model dir, no Qwen checkpoint needed.
oblinfer_add_test(NAME text_tool_plain SOURCES test_tool_plain.cpp LIBS oblinfer_text TIMEOUT 300)
oblinfer_add_test(NAME text_qwen38_tokenizer SOURCES test_qwen38_tokenizer.cpp LIBS oblinfer_text TIMEOUT 300)
