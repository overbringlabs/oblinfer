oblinfer_add_test(NAME spec_draft_kernels SOURCES test_draft_kernels.cpp LIBS oblinfer_kernels_draft CUDA::cudart
                GPU ORACLE TIMEOUT 300)
oblinfer_add_test(NAME spec_accept SOURCES test_accept.cpp LIBS oblinfer_kernels_draft CUDA::cudart GPU ORACLE
                TIMEOUT 300)
# Sampling fidelity at the full vocabulary: plain draws and the speculative accept + residual path against the
# exact tail mass of golden rows (one-CTA and multi-block kernels; ~200 MB of GPU memory).
oblinfer_add_test(NAME spec_sampling_fidelity SOURCES test_sampling_fidelity.cpp
                LIBS oblinfer_kernels_draft oblinfer_kernels_head nlohmann_json::nlohmann_json CUDA::cudart GPU TIMEOUT 900)
# The Drafter with the real mtp.safetensors (about 1.2 GB of GPU memory) and a synthetic 4096-token target.
# drafter.cpp is compiled in directly so the test needs only the dense and draft kernels.
if(TARGET oblinfer_kernels_dense)
  oblinfer_add_test(NAME spec_drafter
                  SOURCES test_drafter.cpp ${PROJECT_SOURCE_DIR}/src/arch/inkling/model/drafter.cpp
                  LIBS oblinfer_kernels_draft oblinfer_kernels_dense oblinfer_core CUDA::cudart
                  GPU MODEL TIMEOUT 600)
endif()
# Teacher-forced replay through the Generator (full model).
if(TARGET oblinfer_model)
  oblinfer_add_test(NAME spec_forced SOURCES test_forced.cpp LIBS oblinfer_model CUDA::cudart GPU MODEL TIMEOUT 600)
endif()
