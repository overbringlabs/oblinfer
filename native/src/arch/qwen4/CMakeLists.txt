# qwen4: header-only for now (T-20261205-01 slice 1). The INTERFACE target carries the pack's include root and
# the constants header; the OBJECT targets compile them on every build so they cannot rot. Nothing here is linked
# into oblinfer unless OBLINFER_ARCH_PACK=qwen4. QSA/GR/PLE kernels and the placement/uploader land in later
# slices and append their targets here, the way qwen35moe grew.
add_library(qwen4_data INTERFACE)
target_include_directories(qwen4_data INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_sources(qwen4_data INTERFACE model/model_data.h)

add_library(qwen4_data_check OBJECT model/model_data_check.cpp)
target_link_libraries(qwen4_data_check PRIVATE qwen4_data)

# Host-only tensor-name classifier: compiled on every build so it cannot rot, and not linked into oblinfer.
# The model_qwen4_names test links it.
add_library(qwen4_names OBJECT model/tensor_names.cpp)
target_include_directories(qwen4_names PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_names PRIVATE qwen4_data)

# Slice 2 (T-20261205-01): QSA decode kernels - indexer query norm+rope, per-block scores, radix block
# selection, block-sparse gated attend - and their FP64 host oracles. OBJECT library, built on every build
# like the pack's header targets; the kernels_qwen4_qsa test links it.
add_library(qwen4_qsa OBJECT kernels/qsa/qsa_indexer.cu kernels/qsa/qsa_ref.cpp)
oblinfer_cuda_target(qwen4_qsa)
target_include_directories(qwen4_qsa PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_qsa PRIVATE qwen4_data CUDA::cudart)

# Slice 3 (T-20261205-01): gated residual (hyper-connection) decode kernels - build_hc_mix / build_hc_combine
# - and their FP64 host oracles with the rival-reading switches. OBJECT library; the kernels_qwen4_gr test
# links it. Shapes are runtime arguments, so no qwen4_data dependency.
add_library(qwen4_gr OBJECT kernels/gr/gr.cu kernels/gr/gr_ref.cpp)
oblinfer_cuda_target(qwen4_gr)
target_include_directories(qwen4_gr PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_gr PRIVATE qwen4_data CUDA::cudart)

# Slice 4 (T-20261205-01): PLE host path - FP8 E4M3 n-gram row dequant, the fused device-side hash +
# gather from the VRAM-resident table variant, the gated value / dilated conv mixer, and the
# conv-state fold speculative rollback commits with - and their bit/host oracles. The CUDA half skips
# off sm_120; OBJECT library like the other kernel targets, the kernels_qwen4_ple test links it.
add_library(qwen4_ple OBJECT kernels/ple/ple.cu kernels/ple/ple_ref.cpp)
oblinfer_cuda_target(qwen4_ple)
target_include_directories(qwen4_ple PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_ple PRIVATE qwen4_data CUDA::cudart)

# The RAM/mmap-backed PLE row store (the 2x16 GB deployment's host path, D-20261205-01): parse, mmap,
# prewarm, parallel gather. Host only; model_qwen4_ple_store and the kernel test's hash cross-check
# link it.
add_library(qwen4_ple_store OBJECT model/ple_store.cpp)
target_include_directories(qwen4_ple_store PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_ple_store PUBLIC qwen4_data oblinfer_core)

# Slice 5 PR-5a (T-20261205-01): the placement planner - dense slots, expert blocks, the host-resident PLE
# block validated and excluded from the arena, and the expert-split arithmetic. Host only; the
# model_qwen4_placement test links it.
add_library(qwen4_placement OBJECT model/placement.cpp)
target_include_directories(qwen4_placement PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_placement PRIVATE qwen4_data)

# Slice 5 PR-5b (T-20261205-01): the loading layer. The capacity ladder is pure host arithmetic (identical KV
# geometry to qwen35moe); the collective is the two-card exchange ring, ported shape-agnostic; the uploader
# streams the checkpoint into the planned arenas and opens the host PLE store. The model_qwen4_upload test
# links all three.
add_library(qwen4_capacity OBJECT model/capacity.cpp)
target_include_directories(qwen4_capacity PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_capacity PRIVATE qwen4_data)

add_library(qwen4_collective OBJECT model/collective.cu)
oblinfer_cuda_target(qwen4_collective)
target_include_directories(qwen4_collective PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_collective PRIVATE qwen4_data CUDA::cudart)

add_library(qwen4_uploader OBJECT model/uploader.cpp)
oblinfer_cuda_target(qwen4_uploader)
target_include_directories(qwen4_uploader PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_uploader PUBLIC qwen4_placement qwen4_names qwen4_ple_store qwen4_capacity
                      qwen4_collective oblinfer_core PRIVATE qwen4_data CUDA::cudart)

# Slice 5 PR-5c (T-20261205-01): the pack's own router. qwen35moe's renormalizes the top-8 weights
# (norm_topk_prob=true there); this export leaves norm_topk_prob unset and the reference uses raw
# full-softmax probabilities rounded to bf16 - the anchor bug L-... see kernels/moe/router.h.
add_library(qwen4_moe OBJECT kernels/moe/router.cu)
oblinfer_cuda_target(qwen4_moe)
target_include_directories(qwen4_moe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_moe PRIVATE qwen4_data CUDA::cudart)

# Slice 5 PR-5c-i (T-20261205-01): the eager decode step (correctness path). Reuses the shared GDN /
# dense / quant kernels and qwen35moe's router + fused-MoE + rope/split TUs - the expert dialect and
# trunk geometry are identical between the packs (the nemotron dflash link is the precedent) - and the
# pack's own QSA / GR / PLE kernels. The model_qwen4_decoder test links it.
add_library(qwen4_decoder OBJECT model/decoder.cu)
oblinfer_cuda_target(qwen4_decoder)
target_include_directories(qwen4_decoder PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_decoder PUBLIC qwen4_qsa qwen4_gr qwen4_ple qwen4_ple_store qwen4_uploader
                      qwen4_moe qwen4_batch qwen35moe_attn qwen35moe_moe oblinfer_kernels_gdn
                      oblinfer_kernels_dense_ops oblinfer_kernels_quant oblinfer_core
                      PRIVATE qwen4_data CUDA::cudart)

# Slice 5 PR-5f (D-20261207-11): the jmeans-MXFP6 exact-argmax lm_head - side-table build, fused
# Cauchy-Schwarz scan on the native sm_120a block-scaled mma, exact survivor verify in the
# dense::gemv_bf16 order. Ported from chenwainuo/qwen4_fast (Apache-2.0); the host mirrors live in
# lmhead_ref.cpp; the kernels_qwen4_lmhead test links it.
# Moved to the shared home kernels/lmhead/ by the funded cross-pack port (D-20261208-03,
# P-20261208-02 step 1); this INTERFACE alias keeps every `qwen4_head` consumer (tests/kernels,
# tests/model) unchanged - the forwarding header keeps their includes and namespace working too.
add_library(qwen4_head INTERFACE)
target_link_libraries(qwen4_head INTERFACE oblinfer_kernels_lmhead)

# PR-5c-ii step_batch increment 2: the verify-width (n-row) batched GEMV kernels - fp8 / nvfp4 / bf16, one
# weight read serves all n positions of a speculative verify block. Pack copy of qwen38's batch_gemv (the same
# NVFP4 dialect and lane->column assignment), namespaced to qwen4. OBJECT library; qwen4_decoder links it for
# the batched forward, whose correctness the QWEN4_STEPBATCH gate proves (batched forward == serial greedy).
add_library(qwen4_batch OBJECT kernels/batch/batch_gemv.cu)
oblinfer_cuda_target(qwen4_batch)
target_include_directories(qwen4_batch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_batch PRIVATE qwen4_data CUDA::cudart)

# Slice 5 PR-5d (T-20261205-01): the MTP drafter. The layer body is the trunk's full_layer + moe with the mtp
# name prefix and a single-slot cache; the packed BF16 routed experts reuse qwen35moe's bf16_moe_apply
# (qwen35moe_mtp_kernels), the rope/split/axpy its attn/moe TUs - the same cross-pack link the decoder uses.
add_library(qwen4_mtp OBJECT model/mtp.cu)
oblinfer_cuda_target(qwen4_mtp)
target_include_directories(qwen4_mtp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen4_mtp PUBLIC qwen4_decoder qwen4_qsa qwen4_gr qwen4_moe qwen4_uploader
                      qwen35moe_attn qwen35moe_moe qwen35moe_mtp_kernels oblinfer_kernels_dense_ops
                      oblinfer_core PRIVATE qwen4_data CUDA::cudart)