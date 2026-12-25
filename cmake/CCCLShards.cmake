# CI can split a build and its tests into shards: jobs that each do one part of the work.
# A project splits its work when it passes each list of tests to cccl_shard_list.

set(
  CCCL_NUM_SHARDS
  1
  CACHE STRING
  "Number of shards that the tests are split into."
)
set(
  CCCL_SHARD
  1
  CACHE STRING
  "The shard to build and test, from 1 to CCCL_NUM_SHARDS."
)

if (
  NOT CCCL_NUM_SHARDS MATCHES "^[1-9][0-9]*$"
  OR NOT CCCL_SHARD MATCHES "^[1-9][0-9]*$"
  OR CCCL_SHARD GREATER CCCL_NUM_SHARDS
)
  message(
    FATAL_ERROR
    "CCCL_SHARD must be a number from 1 to CCCL_NUM_SHARDS. "
    "Got CCCL_NUM_SHARDS=${CCCL_NUM_SHARDS} and CCCL_SHARD=${CCCL_SHARD}."
  )
endif()

# Keeps the items of this shard in the list `list_var`: item CCCL_SHARD, then
# every CCCL_NUM_SHARDS-th item after it.
function(cccl_shard_list list_var)
  set_property(GLOBAL PROPERTY CCCL_SHARDS_USED TRUE)

  set(shard_items)
  set(item_index 0)
  foreach (item IN LISTS ${list_var})
    math(EXPR item_shard "${item_index} % ${CCCL_NUM_SHARDS} + 1")
    if (item_shard EQUAL CCCL_SHARD)
      list(APPEND shard_items "${item}")
    endif()
    math(EXPR item_index "${item_index} + 1")
  endforeach()

  set(${list_var} "${shard_items}" PARENT_SCOPE)
endfunction()

# Without this check, each shard of a project that does not split its work
# builds and runs everything.
function(cccl_check_shards_used)
  get_property(shards_used GLOBAL PROPERTY CCCL_SHARDS_USED)
  if (CCCL_NUM_SHARDS GREATER 1 AND NOT shards_used)
    message(
      FATAL_ERROR
      "CCCL_NUM_SHARDS=${CCCL_NUM_SHARDS}, but no enabled project splits its tests into shards."
    )
  endif()
endfunction()
