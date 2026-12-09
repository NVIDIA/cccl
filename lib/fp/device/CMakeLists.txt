# Device archives of libcufp. Each object carries the host code and the device
# code of every entry point.
enable_language(CUDA)

cccl_fp_get_sources(_cccl_fp_device_sources)
set_source_files_properties(${_cccl_fp_device_sources} PROPERTIES LANGUAGE CUDA)

foreach (kind IN ITEMS static lto)
  add_library(cccl.fp.${kind} STATIC ${_cccl_fp_device_sources})
  _cccl_fp_configure_target(cccl.fp.${kind})
  set_target_properties(
    cccl.fp.${kind}
    PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      CUDA_SEPARABLE_COMPILATION ON
      ARCHIVE_OUTPUT_DIRECTORY "${CCCL_FP_BINARY_DIR}/lib"
  )
endforeach()

# Relocatable device code for the architectures in CMAKE_CUDA_ARCHITECTURES.
set_target_properties(cccl.fp.static PROPERTIES OUTPUT_NAME cufp_static)

# LTO-IR for the virtual architecture(s) in CCCL_FP_LTO_ARCH, which the device
# linker carries forward to any newer architecture, so one archive serves them
# all and the entry points can be inlined into the caller at link time. PTX of
# the first architecture is embedded as well, for a program linked without LTO.
# nvcc rejects -dlto next to -gencode, hence the explicit code=lto_<arch> form
# and no flags from CMAKE_CUDA_ARCHITECTURES.
list(GET CCCL_FP_LTO_ARCH 0 _cccl_fp_lto_ptx_arch)
set(_cccl_fp_lto_options)
foreach (arch IN LISTS CCCL_FP_LTO_ARCH)
  list(
    APPEND _cccl_fp_lto_options
    "SHELL:-gencode arch=compute_${arch},code=lto_${arch}"
  )
endforeach()
list(
  APPEND _cccl_fp_lto_options
  "SHELL:-gencode arch=compute_${_cccl_fp_lto_ptx_arch},code=compute_${_cccl_fp_lto_ptx_arch}"
)
string(REPLACE ";" "_" _cccl_fp_lto_suffix "${CCCL_FP_LTO_ARCH}")
set_target_properties(
  cccl.fp.lto
  PROPERTIES
    CUDA_ARCHITECTURES OFF
    OUTPUT_NAME "cufp_lto_cc${_cccl_fp_lto_suffix}"
)
target_compile_options(cccl.fp.lto PRIVATE ${_cccl_fp_lto_options})
