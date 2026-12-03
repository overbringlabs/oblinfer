# oblinfer_image: image decoding and preprocessing for the vision tower (CUDA-free).
add_library(oblinfer_image STATIC
  image.cpp
  resize.cpp
  stb_image_impl.cpp
)
oblinfer_internal_includes(oblinfer_image)
target_include_directories(oblinfer_image PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(oblinfer_image PRIVATE oblinfer_stb oblinfer_webp)
