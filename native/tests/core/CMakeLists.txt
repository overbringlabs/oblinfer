oblinfer_add_test(NAME core_safetensors SOURCES test_safetensors.cpp LIBS oblinfer_core)
oblinfer_add_test(NAME core_gguf SOURCES test_gguf.cpp LIBS oblinfer_core)
oblinfer_add_test(NAME core_safetensors_model SOURCES test_safetensors_model.cpp LIBS oblinfer_core
  LABELS model)
oblinfer_add_test(NAME core_arena SOURCES test_arena.cpp LIBS oblinfer_core GPU)
oblinfer_add_test(NAME core_upload SOURCES test_upload.cpp LIBS oblinfer_core GPU)
