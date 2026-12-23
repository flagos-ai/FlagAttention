# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

function(flag_attn_add_fa2 target pytorch_root host_include)
  set(generator "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/codegen_nvidia_fa2.py")
  set(api "${pytorch_root}/aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp")
  set(fa "${pytorch_root}/third_party/flash-attention")
  set(output "${CMAKE_CURRENT_BINARY_DIR}/torch_fl_fa2")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${generator}" "${api}")
  execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" "${generator}" --api "${api}"
      --kernels "${fa}/csrc/flash_attn/src" --output "${output}"
    COMMAND_ERROR_IS_FATAL ANY)
  set(kernels "")
  foreach(width 64 128)
    foreach(direction fwd fwd_split bwd)
      set(prefix "${output}/flash_${direction}_hdim${width}_bf16")
      list(APPEND kernels "${prefix}_sm80.cu" "${prefix}_causal_sm80.cu")
    endforeach()
  endforeach()
  add_library(torch_fl_fa2_objects OBJECT "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/fa2.cc" ${kernels})
  set_target_properties(torch_fl_fa2_objects PROPERTIES POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17 CUDA_STANDARD 17 CUDA_ARCHITECTURES 90-real)
  target_include_directories(torch_fl_fa2_objects PRIVATE "${output}"
    "${pytorch_root}/third_party/cutlass/include" "${host_include}"
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(torch_fl_fa2_objects PRIVATE torch_cpu_library)
  target_compile_definitions(torch_fl_fa2_objects PRIVATE FLASH_NAMESPACE=flagos_flash
    FLASHATTENTION_DISABLE_ALIBI FLASHATTENTION_DISABLE_SOFTCAP UNFUSE_FMA)
  target_compile_options(torch_fl_fa2_objects PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda>")
  target_sources("${target}" PRIVATE $<TARGET_OBJECTS:torch_fl_fa2_objects>)
  target_include_directories("${target}" PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/include")
  install(FILES "${fa}/LICENSE" DESTINATION "${CMAKE_INSTALL_LIBDIR}" RENAME LICENSE.FA2)
  install(FILES "${pytorch_root}/LICENSE" DESTINATION "${CMAKE_INSTALL_LIBDIR}" RENAME LICENSE.PYTORCH)
  install(FILES "${pytorch_root}/third_party/cutlass/LICENSE.txt"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}" RENAME LICENSE.FA2_CUTLASS)
endfunction()
