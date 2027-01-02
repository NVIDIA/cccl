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

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  define TILEIR_LINKAGE_PROVIDER_SYMBOL_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#  define TILEIR_LINKAGE_PROVIDER_SYMBOL_EXPORT __attribute__((visibility("default")))
#else
#  define TILEIR_LINKAGE_PROVIDER_SYMBOL_EXPORT
#endif

#ifdef __cplusplus
#  define TILEIR_LINKAGE_PROVIDER_EXPORT extern "C" TILEIR_LINKAGE_PROVIDER_SYMBOL_EXPORT
extern "C" {
#else
#  define TILEIR_LINKAGE_PROVIDER_EXPORT TILEIR_LINKAGE_PROVIDER_SYMBOL_EXPORT
#endif

// NOLINTBEGIN(cppcoreguidelines-use-enum-class,modernize-use-using,readability-enum-initial-value)
typedef struct
{
  uint32_t major;
  uint32_t minor;
  uint32_t patch;
} TileIRLinkageProviderAPIVersion;

#define TILEIR_LINKAGE_PROVIDER_API_VERSION_MAJOR 0u
#define TILEIR_LINKAGE_PROVIDER_API_VERSION_MINOR 0u
#define TILEIR_LINKAGE_PROVIDER_API_VERSION_PATCH 1u

#define TILEIR_LINKAGE_PROVIDER_API_VERSION   \
  {TILEIR_LINKAGE_PROVIDER_API_VERSION_MAJOR, \
   TILEIR_LINKAGE_PROVIDER_API_VERSION_MINOR, \
   TILEIR_LINKAGE_PROVIDER_API_VERSION_PATCH}

typedef struct TileIRLinkageProvider_s* TileIRLinkageProviderHandle;

typedef enum
{
  TILEIR_LP_SUCCESS                   = 0,
  TILEIR_LP_ERROR                     = 1,
  TILEIR_LP_ERROR_INVALID_ARGUMENT    = 2,
  TILEIR_LP_ERROR_UNSUPPORTED_VERSION = 3,
  TILEIR_LP_ERROR_OUT_OF_MEMORY       = 4,
  TILEIR_LP_ERROR_NOT_IMPLEMENTED     = 5,
  TILEIR_LP_ERROR_UNRESOLVED_CALLS    = 6,
} TileIRLPResult;

typedef enum
{
  TILEIR_EXEC_SCOPE_ELEMENT   = 0,
  TILEIR_EXEC_SCOPE_THREAD    = 1,
  TILEIR_EXEC_SCOPE_WARP      = 2,
  TILEIR_EXEC_SCOPE_WARPGROUP = 3,
  TILEIR_EXEC_SCOPE_CTA       = 4,
  TILEIR_EXEC_SCOPE_CGA       = 5,
} TileIRExecutionScope;

typedef struct
{
  const char* data;
  size_t len;
} TileIRStringView;

typedef enum
{
  TILEIR_LP_ERROR_KIND_GENERIC          = 0,
  TILEIR_LP_ERROR_KIND_UNRESOLVED_CALLS = 1,
} TileIRLPErrorKind;

typedef struct
{
  size_t call_index;
  TileIRStringView reason;
} TileIRLPUnresolvedCall;

typedef struct
{
  const TileIRLPUnresolvedCall* calls;
  size_t num_calls;
} TileIRLPUnresolvedCallsError;

typedef struct
{
  TileIRLPResult code;
  TileIRLPErrorKind kind;
  TileIRStringView message;
  TileIRStringView details;
  union
  {
    TileIRLPUnresolvedCallsError unresolved_calls;
  };
} TileIRLPError;

typedef struct
{
  TileIRExecutionScope scope;
  int64_t num_warps_per_cta;
  int64_t num_ctas_per_cga;
  TileIRStringView architecture;
} TileIRExecutionContext;

typedef enum
{
  TILEIR_DIM_SYMBOLIC = 0,
  TILEIR_DIM_CONCRETE = 1,
} TileIRDimKind;

typedef struct
{
  TileIRDimKind kind;
  union
  {
    TileIRStringView name;
    int64_t value;
  };
} TileIRDim;

typedef enum
{
  TILEIR_DTYPE_INVALID   = 0,
  TILEIR_DTYPE_I1        = 1,
  TILEIR_DTYPE_I8        = 2,
  TILEIR_DTYPE_I16       = 3,
  TILEIR_DTYPE_I32       = 4,
  TILEIR_DTYPE_I64       = 5,
  TILEIR_DTYPE_F16       = 6,
  TILEIR_DTYPE_BF16      = 7,
  TILEIR_DTYPE_F32       = 8,
  TILEIR_DTYPE_TF32      = 9,
  TILEIR_DTYPE_F64       = 10,
  TILEIR_DTYPE_F8E4M3FN  = 11,
  TILEIR_DTYPE_F8E5M2    = 12,
  TILEIR_DTYPE_F8E8M0FNU = 13,
  TILEIR_DTYPE_F4E2M1FN  = 14,
  TILEIR_DTYPE_POINTER   = 15,
} TileIRDataTypeKind;

typedef struct
{
  TileIRDataTypeKind kind;
} TileIRDataType;

typedef enum
{
  TILEIR_TYPE_TILE = 0,
} TileIRForeignTypeKind;

typedef struct
{
  TileIRForeignTypeKind kind;
  const TileIRDim* shape;
  size_t num_shape;
  TileIRDataType dtype;
} TileIRForeignType;

typedef enum
{
  TILEIR_CONSTANT_ARGUMENT_INT    = 0,
  TILEIR_CONSTANT_ARGUMENT_FLOAT  = 1,
  TILEIR_CONSTANT_ARGUMENT_STRING = 2,
  TILEIR_CONSTANT_ARGUMENT_DTYPE  = 3,
  TILEIR_CONSTANT_ARGUMENT_TUPLE  = 4,
} TileIRConstantArgumentKind;

typedef struct TileIRConstantArgument TileIRConstantArgument;

typedef struct
{
  const TileIRConstantArgument* values;
  size_t num_values;
} TileIRConstantArgumentTuple;

struct TileIRConstantArgument
{
  TileIRConstantArgumentKind kind;
  union
  {
    int64_t int_val;
    double float_val;
    TileIRStringView string_val;
    TileIRDataType dtype_val;
    TileIRConstantArgumentTuple tuple_val;
  };
};

typedef enum
{
  TILEIR_CONSTANT_PARAMETER_INT    = 0,
  TILEIR_CONSTANT_PARAMETER_SHAPE  = 1,
  TILEIR_CONSTANT_PARAMETER_DTYPE  = 2,
  TILEIR_CONSTANT_PARAMETER_STRING = 3,
} TileIRConstantParameterKind;

typedef struct
{
  TileIRStringView name;
  TileIRConstantParameterKind kind;
} TileIRConstantParameter;

typedef enum
{
  TILEIR_SYMBOLIC_EXPRESSION_INT       = 0,
  TILEIR_SYMBOLIC_EXPRESSION_STRING    = 1,
  TILEIR_SYMBOLIC_EXPRESSION_DTYPE     = 2,
  TILEIR_SYMBOLIC_EXPRESSION_VARIABLE  = 3,
  TILEIR_SYMBOLIC_EXPRESSION_BUILTIN   = 4,
  TILEIR_SYMBOLIC_EXPRESSION_TUPLE     = 5,
  TILEIR_SYMBOLIC_EXPRESSION_MUL       = 6,
  TILEIR_SYMBOLIC_EXPRESSION_DIV       = 7,
  TILEIR_SYMBOLIC_EXPRESSION_ADD       = 8,
  TILEIR_SYMBOLIC_EXPRESSION_NEG       = 9,
  TILEIR_SYMBOLIC_EXPRESSION_SUB       = 10,
  TILEIR_SYMBOLIC_EXPRESSION_FLOOR_DIV = 11,
  TILEIR_SYMBOLIC_EXPRESSION_CEIL_DIV  = 12,
} TileIRSymbolicExpressionKind;

typedef struct TileIRSymbolicExpression TileIRSymbolicExpression;

typedef struct
{
  const TileIRSymbolicExpression* values;
  size_t num_values;
} TileIRSymbolicExpressionTuple;

typedef struct
{
  const TileIRSymbolicExpression* lhs;
  const TileIRSymbolicExpression* rhs;
} TileIRSymbolicExpressionBinary;

typedef struct
{
  TileIRStringView name;
  TileIRConstantParameterKind result_kind;
} TileIRSymbolicExpressionBuiltin;

struct TileIRSymbolicExpression
{
  TileIRSymbolicExpressionKind kind;
  union
  {
    int64_t int_val;
    TileIRStringView string_val;
    TileIRDataType dtype_val;
    TileIRStringView variable_name;
    TileIRSymbolicExpressionBuiltin builtin_val;
    TileIRSymbolicExpressionTuple tuple_val;
    TileIRSymbolicExpressionBinary binary_val;
    const TileIRSymbolicExpression* operand;
  };
};

typedef enum
{
  TILEIR_LP_ACCESS_IN    = 0,
  TILEIR_LP_ACCESS_OUT   = 1,
  TILEIR_LP_ACCESS_INOUT = 2,
} TileIRLPAccessKind;

typedef struct
{
  TileIRStringView symbol;
  const TileIRConstantParameter* const_params;
  size_t num_const_params;
  const TileIRForeignType* params;
  size_t num_params;
  const TileIRForeignType* results;
  size_t num_results;
  const TileIRLPAccessKind* param_access;
  size_t num_param_access;
} TileIRForeignDecl;

#define TILEIR_LP_REQUEST_FORMAT_VERSION 1u

typedef struct
{
  uint64_t id;
  uint64_t ir_preorder;
  const TileIRForeignDecl* decl;
  const TileIRSymbolicExpression* const_arguments;
  size_t num_const_arguments;
  const TileIRForeignType* arguments;
  size_t num_arguments;
  const TileIRForeignType* results;
  size_t num_results;
} TileIRLPCallsite;

typedef enum
{
  TILEIR_LP_CONTEXT_VALUE_SYMBOLIC = 0,
  TILEIR_LP_CONTEXT_VALUE_I64      = 1,
} TileIRLPContextValueKind;

typedef struct
{
  TileIRStringView name;
  TileIRLPContextValueKind kind;
  int64_t i64;
} TileIRLPContextValue;

typedef struct
{
  TileIRStringView target_architecture;
  int64_t num_warps_per_cta;
  int64_t num_ctas_per_cga;
  const TileIRLPContextValue* context_values;
  size_t num_context_values;
} TileIRLPCompilationContext;

typedef struct
{
  TileIRStringView key;
  TileIRStringView value;
} TileIRLPHint;

typedef struct
{
  uint32_t format_version;
  const TileIRLPCallsite* callsites;
  size_t num_callsites;
  TileIRLPCompilationContext compilation_context;
  const TileIRLPHint* hints;
  size_t num_hints;
} TileIRLPProvideImplsRequest;

typedef struct
{
  TileIRStringView symbol;
  TileIRStringView decl_symbol;
  TileIRExecutionContext execution_context_constraints;
} TileIRForeignImpl;

typedef struct
{
  const TileIRForeignDecl* decl;
  const TileIRForeignImpl* impl;
  TileIRExecutionContext resolved_execution_context;
  const TileIRConstantArgument* const_arguments;
  size_t num_const_arguments;
  const TileIRForeignType* arguments;
  size_t num_arguments;
} TileIRResolvedCall;

typedef enum
{
  TILEIR_LP_CANDIDATE_FRONTEND = 0,
  TILEIR_LP_CANDIDATE_PROVIDER = 1,
} TileIRLPCandidateProvenance;

typedef struct
{
  uint64_t callsite_id;
  uint64_t stable_ordinal;
  TileIRLPCandidateProvenance provenance;
  int64_t baseline_score;
  TileIRResolvedCall resolved_call;
} TileIRLPFilterCandidate;

typedef struct
{
  uint32_t format_version;
  TileIRLPCompilationContext compilation_context;
  const TileIRLPFilterCandidate* candidates;
  size_t num_candidates;
} TileIRLPFilterAndRankRequest;

typedef enum
{
  TILEIR_LP_RANK_INVALID  = 0,
  TILEIR_LP_RANK_FILTERED = 1,
  TILEIR_LP_RANK_SCORED   = 2,
} TileIRLPRankDisposition;

typedef struct
{
  TileIRLPRankDisposition disposition;
  int64_t score;
} TileIRLPRankResult;

typedef enum
{
  TILEIR_OUTPUT_CUBIN   = 0,
  TILEIR_OUTPUT_LTO_IR  = 1,
  TILEIR_OUTPUT_PTX     = 2,
  TILEIR_OUTPUT_FATBIN  = 3,
  TILEIR_OUTPUT_UNKNOWN = 4,
} TileIROutputType;

typedef struct
{
  const void* data;
  size_t size;
  TileIROutputType output_type;
  const TileIRStringView* symbols;
  size_t num_symbols;
  TileIRStringView name;
} TileIRCodeBuffer;

typedef struct
{
  size_t call_index;
  TileIRStringView symbol;
} TileIRResolvedCallSymbol;

typedef struct
{
  const TileIRCodeBuffer* code_buffers;
  size_t num_code_buffers;
  const TileIRResolvedCallSymbol* call_symbols;
  size_t num_call_symbols;
} TileIRForeignModule;

typedef struct
{
  TileIRLinkageProviderAPIVersion api_version;

  TileIRLPResult (*provide_impls)(
    TileIRLinkageProviderHandle provider,
    const TileIRLPProvideImplsRequest* request,
    const void** out_data,
    size_t* out_size,
    TileIRLPError** out_error);
  TileIRLPResult (*filter_and_rank)(
    TileIRLinkageProviderHandle provider,
    const TileIRLPFilterAndRankRequest* request,
    TileIRLPRankResult* out_results,
    size_t num_results,
    TileIRLPError** out_error);
  TileIRLPResult (*instantiate)(
    TileIRLinkageProviderHandle provider,
    const TileIRResolvedCall* calls,
    size_t num_calls,
    TileIRForeignModule** out_module,
    TileIRLPError** out_error);

  void (*free_impls)(const void* data);
  void (*free_module)(TileIRForeignModule* module);
  void (*free_error)(TileIRLPError* error);
  void (*destroy)(TileIRLinkageProviderHandle provider);
} TileIRLinkageProviderVTable;

typedef struct
{
  TileIRLinkageProviderHandle handle;
  TileIRLinkageProviderVTable vtable;
  TileIRStringView name;
} TileIRLinkageProviderInstance;
// NOLINTEND(cppcoreguidelines-use-enum-class,modernize-use-using,readability-enum-initial-value)

#define TILEIR_DEFINE_LINKAGE_PROVIDER_ENTRY(create_fn)                                                \
  TILEIR_LINKAGE_PROVIDER_EXPORT TileIRLPResult tileir_create_linkage_provider(                        \
    TileIRLinkageProviderAPIVersion compiler_api_version, TileIRLinkageProviderInstance* out_instance) \
  {                                                                                                    \
    return (create_fn) (compiler_api_version, out_instance);                                           \
  }

#ifdef __cplusplus
}
#endif
