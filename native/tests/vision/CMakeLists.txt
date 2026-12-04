# Vision tower: kernels against FP64 oracles and the reference processor (GPU, small).
oblinfer_add_test(NAME vision_kernels SOURCES test_vision_kernels.cpp LIBS oblinfer_kernels_vision
                LABELS vision GPU ORACLE TIMEOUT 600)
# The whole tower with the checkpoint's vision weights (636 MB of the model file, about 1.5 GB of GPU memory)
# against the transformers goldens; skipped without the model directory.
if(TARGET oblinfer_model AND TARGET oblinfer_image)
  oblinfer_add_test(NAME vision_model SOURCES test_vision_model.cpp LIBS oblinfer_model oblinfer_image
                  LABELS vision GPU TIMEOUT 900)
endif()
# Shared Qwen3.5 tower: elementwise kernels + MRoPE against FP64 oracles and the torch goldens (GPU, small).
oblinfer_add_test(NAME qwen3vl_kernels SOURCES test_qwen3vl_kernels.cu LIBS oblinfer_qwen3vl_vision
                  LABELS vision GPU ORACLE TIMEOUT 600)
# The whole tower with each checkpoint's vision weights (893/921 MB) against the tools/qwen3vl_vision_oracle.py
# stage goldens; skipped without OBLINFER_MODEL_DIR (or QWEN3VL_MODEL_DIR) and QWEN3VL_ORACLE_DIR.
oblinfer_add_test(NAME qwen3vl_model SOURCES test_qwen3vl_model.cpp LIBS oblinfer_qwen3vl_vision
                  LABELS vision GPU MODEL TIMEOUT 900)
