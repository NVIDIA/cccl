/*
 * NVIDIA_COPYRIGHT_BEGIN
 *
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * NVIDIA CORPORATION and its licensors retain all intellectual property
 * and proprietary rights in and to this software, related documentation
 * and any modifications thereto.  Any use, reproduction, disclosure or
 * distribution of this software and related documentation without an express
 * license agreement from NVIDIA CORPORATION is strictly prohibited.
 *
 * NVIDIA_COPYRIGHT_END
 */

#ifndef TILEIR_BYTECODE_BUILDER_H
#define TILEIR_BYTECODE_BUILDER_H

#include "tile_ir/linkage_provider/LinkageProviderAPI.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TileIRModule_s* TileIRModule;
typedef struct TileIRExternFuncBuilder_s* TileIRExternFuncBuilder;
typedef struct TileIRImplBuilder_s* TileIRImplBuilder;

typedef enum TileIRImplSynchronization
{
  TILEIR_IMPL_SYNC_NONE      = 0,
  TILEIR_IMPL_SYNC_WARP      = 1,
  TILEIR_IMPL_SYNC_WARPGROUP = 2,
  TILEIR_IMPL_SYNC_CTA       = 3,
} TileIRImplSynchronization;

typedef struct TileIRExpr_s* TileIRExpr;

TileIRExpr tileir_expr_int(TileIRModule mod, int64_t value);

TileIRExpr tileir_expr_string(TileIRModule mod, const char* value);

TileIRExpr tileir_expr_var(TileIRModule mod, const char* name, uint32_t index);

TileIRExpr tileir_expr_add(TileIRModule mod, TileIRExpr lhs, TileIRExpr rhs);

TileIRExpr tileir_expr_mul(TileIRModule mod, TileIRExpr lhs, TileIRExpr rhs);

TileIRExpr tileir_expr_neg(TileIRModule mod, TileIRExpr operand);

TileIRExpr tileir_expr_floordiv(TileIRModule mod, TileIRExpr lhs, TileIRExpr rhs);

TileIRExpr tileir_expr_ceildiv(TileIRModule mod, TileIRExpr lhs, TileIRExpr rhs);

TileIRExpr tileir_expr_tuple(TileIRModule mod, const TileIRExpr* elements, size_t count);

TileIRExpr tileir_expr_type(TileIRModule mod, const char* type_str);

TileIRExpr tileir_expr_pointer_type(TileIRModule mod, TileIRExpr pointee);

TileIRExpr tileir_expr_builtin(TileIRModule mod, const char* name, const char* type_str);

TileIRExpr tileir_expr_context_num_threads(TileIRModule mod);

TileIRExpr tileir_expr_context_warp_size(TileIRModule mod);

typedef struct TileIRType_s* TileIRType;

TileIRType tileir_type_tile(TileIRModule mod, TileIRExpr shape, TileIRExpr dtype);

TileIRType tileir_type_ptr(TileIRModule mod, TileIRType pointee);

TileIRType tileir_type_scalar(TileIRModule mod, const char* type_str);

typedef struct TileIRLayout_s* TileIRLayout;

TileIRLayout tileir_layout(TileIRModule mod, TileIRExpr shapes, TileIRExpr strides);

typedef enum
{
  TILEIR_PARAM_INT    = 0,
  TILEIR_PARAM_DTYPE  = 1,
  TILEIR_PARAM_SHAPE  = 2,
  TILEIR_PARAM_STRING = 3,
} TileIRConstParamKind;

typedef enum
{
  TILEIR_ACCESS_IN    = 0,
  TILEIR_ACCESS_OUT   = 1,
  TILEIR_ACCESS_INOUT = 2,
} TileIRAccess;

typedef enum
{
  TILEIR_MEMORY_SPACE_RMEM = 1,
  TILEIR_MEMORY_SPACE_SMEM = 2,
  TILEIR_MEMORY_SPACE_TMEM = 3,
} TileIRMemorySpace;

TileIRType tileir_type_fragment(
  TileIRModule mod,
  TileIRExpr shape,
  TileIRExpr dtype,
  TileIRMemorySpace memory_space,
  TileIRLayout mem_layout,
  TileIRLayout fragmap);

TileIRType tileir_type_fragment_with_alignment(
  TileIRModule mod,
  TileIRExpr shape,
  TileIRExpr dtype,
  TileIRMemorySpace memory_space,
  TileIRLayout mem_layout,
  TileIRLayout fragmap,
  TileIRExpr alignment);

TileIRModule tileir_module_create(void);

void tileir_module_destroy(TileIRModule mod);

TileIRExternFuncBuilder tileir_module_add_extern_func(TileIRModule mod, const char* sym_name);

void tileir_extern_func_add_const_param(TileIRExternFuncBuilder d, const char* name, TileIRConstParamKind kind);

void tileir_extern_func_add_arg(TileIRExternFuncBuilder d, const char* name, TileIRType type);

void tileir_extern_func_add_arg_with_access(
  TileIRExternFuncBuilder d, const char* name, TileIRType type, TileIRAccess access);

void tileir_extern_func_add_result(TileIRExternFuncBuilder d, TileIRType type);

void tileir_extern_func_set_resources(TileIRExternFuncBuilder d, TileIRExpr thread_count, TileIRExpr shared_memory);

TileIRImplBuilder tileir_module_add_impl(TileIRModule mod, const char* sym_name, const char* extern_func_sym_name);

void tileir_impl_add_const_param(TileIRImplBuilder b, const char* name, TileIRConstParamKind kind);

void tileir_impl_add_const_arg(TileIRImplBuilder b, TileIRExpr value);

void tileir_impl_add_arg(TileIRImplBuilder b, const char* name, TileIRType type);

void tileir_impl_add_arg_with_access(TileIRImplBuilder b, const char* name, TileIRType type, TileIRAccess access);

void tileir_impl_add_result(TileIRImplBuilder b, TileIRType type);

void tileir_impl_set_exec_context(
  TileIRImplBuilder b, TileIRExecutionScope scope, int64_t num_warps_per_cta, int64_t num_ctas_per_cga);

void tileir_impl_add_operand_constraint(
  TileIRImplBuilder b, TileIRMemorySpace mem_space, TileIRLayout mem_layout, TileIRLayout tv_layout);

void tileir_impl_add_result_constraint(
  TileIRImplBuilder b, TileIRMemorySpace mem_space, TileIRLayout mem_layout, TileIRLayout tv_layout);

void tileir_impl_add_frontend_abi(TileIRImplBuilder b, const char* tile_type, const char* frontend_type);

void tileir_impl_set_synchronization(TileIRImplBuilder b, TileIRImplSynchronization synchronization);

void tileir_impl_set_scratch_smem(TileIRImplBuilder b, TileIRExpr size, TileIRExpr alignment);

void tileir_impl_set_provider_score(TileIRImplBuilder b, int64_t score);

void tileir_impl_add_arch(TileIRImplBuilder b, const char* arch);

TileIRLPResult tileir_module_serialize(TileIRModule mod, const void** out_data, size_t* out_size);

#ifdef __cplusplus
}
#endif

#endif
