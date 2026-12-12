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

#include "tile_ir/linkage_provider/TileIRBytecodeBuilder.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory_resource>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef TILEIR_BYTECODE_MINOR_VERSION
#  define TILEIR_BYTECODE_MINOR_VERSION 5
#endif

#define TILEIR_VERSION_TAG_CONTAINS_PREVIEW 0x1

using Arena = std::pmr::monotonic_buffer_resource;

template <typename T>
static T* arena_array(Arena* arena, size_t count = 1)
{
  static_assert(std::is_trivially_destructible_v<T>);
  if (count > SIZE_MAX / sizeof(T))
  {
    abort();
  }
  return ::new (arena->allocate(count * sizeof(T), alignof(T))) T[count]{};
}

static char* arena_strdup(Arena* a, const char* s)
{
  if (!s)
  {
    return nullptr;
  }
  const size_t len = strlen(s) + 1;
  char* copy       = arena_array<char>(a, len);
  memcpy(copy, s, len);
  return copy;
}

static size_t checked_grown_array_size(size_t capacity, size_t element_size, size_t* new_capacity)
{
  if (capacity > SIZE_MAX / 2)
  {
    assert(false && "array capacity overflow");
    abort();
  }
  *new_capacity = capacity ? capacity * 2 : 8;
  if (element_size && *new_capacity > SIZE_MAX / element_size)
  {
    assert(false && "array allocation size overflow");
    abort();
  }
  return *new_capacity * element_size;
}

template <typename T>
static T* arena_grow_array(Arena* arena, T* data, size_t count, size_t* capacity)
{
  size_t new_capacity;
  checked_grown_array_size(*capacity, sizeof(T), &new_capacity);
  if (count > new_capacity)
  {
    abort();
  }
  T* next = arena_array<T>(arena, new_capacity);
  if (count != 0)
  {
    std::copy_n(data, count, next);
  }
  *capacity = new_capacity;
  return next;
}

using DynBuf = std::vector<uint8_t>;

static void dynbuf_write_byte(DynBuf* b, uint8_t v)
{
  b->push_back(v);
}

static void dynbuf_write_bytes(DynBuf* b, const void* data, size_t len)
{
  if (len != 0)
  {
    const auto* bytes = static_cast<const uint8_t*>(data);
    b->insert(b->end(), bytes, bytes + len);
  }
}

static void dynbuf_write_varint(DynBuf* b, uint64_t value)
{
  while (value >= 0x80)
  {
    dynbuf_write_byte(b, (uint8_t) (value | 0x80));
    value >>= 7;
  }
  dynbuf_write_byte(b, (uint8_t) value);
}

static void dynbuf_write_signed_varint(DynBuf* b, int64_t value)
{
  const uint64_t zigzag = ((uint64_t) value << 1) ^ (uint64_t) (value >> 63);
  dynbuf_write_varint(b, zigzag);
}

static void dynbuf_write_u32_le(DynBuf* b, uint32_t v)
{
  uint8_t buf[4];
  buf[0] = static_cast<uint8_t>(v);
  buf[1] = (uint8_t) (v >> 8);
  buf[2] = (uint8_t) (v >> 16);
  buf[3] = (uint8_t) (v >> 24);
  dynbuf_write_bytes(b, buf, 4);
}

static void dynbuf_write_i64_le(DynBuf* b, int64_t v)
{
  uint64_t bits = (uint64_t) v;
  uint8_t buf[8];
  for (auto& byte : buf)
  {
    byte = (uint8_t) (bits & 0xff);
    bits >>= 8;
  }
  dynbuf_write_bytes(b, buf, sizeof(buf));
}

enum class ExprKind
{
  integer,
  string,
  var,
  add,
  mul,
  neg,
  floordiv,
  ceildiv,
  tuple,
  type,
  pointer_type,
  builtin,
};

struct TileIRExpr_s
{
  ExprKind kind;
  struct VarPayload
  {
    const char* name;
    uint32_t index;
  };
  struct BinaryPayload
  {
    TileIRExpr lhs;
    TileIRExpr rhs;
  };
  struct UnaryPayload
  {
    TileIRExpr operand;
  };
  struct TuplePayload
  {
    TileIRExpr* elements;
    size_t count;
  };
  struct TypePayload
  {
    const char* type_str;
  };
  struct PointerTypePayload
  {
    TileIRExpr pointee;
  };
  struct BuiltinPayload
  {
    const char* name;
    const char* type_str;
  };
  union
  {
    int64_t int_val;
    const char* string_val;
    VarPayload var;
    BinaryPayload binary;
    UnaryPayload unary;
    TuplePayload tuple;
    TypePayload type;
    PointerTypePayload pointer_type;
    BuiltinPayload builtin;
  };
};

enum class TypeKind
{
  tile,
  fragment,
  ptr,
  scalar,
};

struct TileIRType_s
{
  TypeKind kind;
  struct TilePayload
  {
    TileIRExpr shape;
    TileIRExpr dtype;
  };
  struct FragmentPayload
  {
    TileIRExpr shape;
    TileIRExpr dtype;
    TileIRExpr alignment;
    TileIRMemorySpace memory_space;
    TileIRLayout mem_layout;
    TileIRLayout fragmap;
  };
  struct ScalarPayload
  {
    const char* type_str;
  };
  struct PointerPayload
  {
    TileIRType pointee;
  };
  union
  {
    TilePayload tile;
    FragmentPayload fragment;
    ScalarPayload scalar;
    PointerPayload pointer;
  };
};

struct TileIRLayout_s
{
  TileIRExpr shapes;
  TileIRExpr strides;
};

struct Constraint
{
  TileIRMemorySpace mem_space;
  TileIRLayout mem_layout;
  TileIRLayout tv_layout;
};

struct ConstParam
{
  const char* name;
  TileIRConstParamKind kind;
};

struct TileIRArgument
{
  const char* name;
  TileIRType type;
  TileIRAccess access;
};

struct FrontendABIEntry
{
  const char* tile_type;
  const char* frontend_type;
};

struct TileIRExternFuncBuilder_s
{
  Arena* arena;
  const char* sym_name;
  ConstParam* const_params;
  size_t num_const_params;
  size_t const_params_capacity;
  TileIRArgument* args;
  size_t num_args;
  size_t args_capacity;
  TileIRType* results;
  size_t num_results;
  size_t results_capacity;
  TileIRExpr thread_count;
  TileIRExpr shared_memory;
};

struct TileIRImplBuilder_s
{
  Arena* arena;
  const char* sym_name;
  const char* extern_func_sym_name;
  ConstParam* const_params;
  size_t num_const_params;
  size_t const_params_capacity;
  TileIRExpr* const_args;
  size_t num_const_args;
  size_t const_args_capacity;
  TileIRArgument* args;
  size_t num_args;
  size_t args_capacity;
  TileIRType* results;
  size_t num_results;
  size_t results_capacity;
  TileIRExecutionScope exec_scope;
  int64_t num_warps_per_cta;
  int64_t num_ctas_per_cga;
  Constraint* operand_constraints;
  size_t num_operand_constraints;
  size_t operand_constraints_capacity;
  Constraint* result_constraints;
  size_t num_result_constraints;
  size_t result_constraints_capacity;
  int has_synchronization;
  TileIRImplSynchronization synchronization;
  TileIRExpr scratch_smem_size;
  TileIRExpr scratch_smem_alignment;
  int has_provider_score;
  int64_t provider_score;
  const char** archs;
  size_t num_archs;
  size_t archs_capacity;
  FrontendABIEntry* frontend_abi;
  size_t num_frontend_abi;
  size_t frontend_abi_capacity;
};

struct TileIRModule_s
{
  Arena arena;

  TileIRExternFuncBuilder* extern_funcs;
  size_t num_extern_funcs;
  size_t extern_funcs_capacity;

  TileIRImplBuilder* impls;
  size_t num_impls;
  size_t impls_capacity;

  std::vector<uint8_t> serialized_data;

  bool invalid_builder_state;
};

struct StringTable
{
  std::vector<const char*> strings;
};

static uint32_t strtab_intern(StringTable* st, const char* s)
{
  if (!s)
  {
    s = "";
  }
  for (size_t i = 0; i < st->strings.size(); i++)
  {
    if (strcmp(st->strings[i], s) == 0)
    {
      return (uint32_t) i;
    }
  }
  const auto index = static_cast<uint32_t>(st->strings.size());
  st->strings.push_back(s);
  return index;
}

enum class TypeTableEntryKind
{
  scalar,
  function,
  tile,
  fragment,
  symbolic_type,
  ptr,
  dtype_param,
  shape_param,
  string_param,
};

struct TypeTableEntry
{
  TypeTableEntryKind kind;
  struct ScalarPayload
  {
    const char* name;
  };
  struct FuncPayload
  {
    uint32_t* input_type_ids;
    size_t num_inputs;
    uint32_t* result_type_ids;
    size_t num_results;
  };
  struct TilePayload
  {
    TileIRExpr shape;
    TileIRExpr dtype;
  };
  struct FragmentPayload
  {
    TileIRExpr shape;
    TileIRExpr dtype;
    TileIRExpr alignment;
    TileIRMemorySpace memory_space;
    TileIRLayout mem_layout;
    TileIRLayout fragmap;
  };
  struct SymbolicTypePayload
  {
    TileIRExpr expr;
  };
  struct PointerPayload
  {
    uint32_t pointee_type_id;
  };
  union
  {
    ScalarPayload scalar;
    FuncPayload func;
    TilePayload tile;
    FragmentPayload fragment;
    SymbolicTypePayload symbolic_type;
    PointerPayload pointer;
  };
};

struct TypeTable
{
  Arena arena;
  TypeTableEntry* entries{};
  size_t count{};
  size_t capacity{};
};

static uint32_t typetab_add_scalar(TypeTable* tt, const char* name);
static uint32_t typetab_add_tile(TypeTable* tt, TileIRExpr shape, TileIRExpr dtype);
static uint32_t typetab_add_fragment(
  TypeTable* tt,
  TileIRExpr shape,
  TileIRExpr dtype,
  TileIRMemorySpace memory_space,
  TileIRLayout mem_layout,
  TileIRLayout fragmap,
  TileIRExpr alignment);
static uint32_t typetab_add_symbolic_type(TypeTable* tt, TileIRExpr expr);
static uint32_t typetab_add_ptr(TypeTable* tt, uint32_t pointee_type_id);
static uint32_t typetab_add_dtype_param(TypeTable* tt);
static uint32_t typetab_add_shape_param(TypeTable* tt);
static uint32_t typetab_add_string_param(TypeTable* tt);
static uint32_t
typetab_add_func(TypeTable* tt, const uint32_t* inputs, size_t num_inputs, const uint32_t* results, size_t num_results);

static bool shape_has_symbolic_dimensions(TileIRExpr shape)
{
  if (!shape || shape->kind != ExprKind::tuple)
  {
    return true;
  }
  for (size_t i = 0; i < shape->tuple.count; ++i)
  {
    if (shape->tuple.elements[i]->kind != ExprKind::integer)
    {
      return true;
    }
  }
  return false;
}

static uint32_t type_to_id(TypeTable* tt, TileIRType t);
static uint32_t dtype_to_id(TypeTable* tt, TileIRExpr dtype);
static int scalar_name_to_tag(const char* name);
static bool is_supported_pointer_pointee_name(const char* name);

static void invalidate_module(TileIRModule mod)
{
  if (mod)
  {
    mod->invalid_builder_state = true;
  }
}

TileIRExpr tileir_expr_int(TileIRModule mod, int64_t value)
{
  TileIRExpr e = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind      = ExprKind::integer;
  e->int_val   = value;
  return e;
}

TileIRExpr tileir_expr_string(TileIRModule mod, const char* value)
{
  TileIRExpr e  = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind       = ExprKind::string;
  e->string_val = arena_strdup(&mod->arena, value);
  return e;
}

TileIRExpr tileir_expr_var(TileIRModule mod, const char* name, uint32_t index)
{
  TileIRExpr e = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind      = ExprKind::var;
  e->var.name  = arena_strdup(&mod->arena, name);
  e->var.index = index;
  return e;
}

TileIRExpr tileir_expr_add(TileIRModule mod, TileIRExpr lhs, TileIRExpr rhs)
{
  TileIRExpr e  = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind       = ExprKind::add;
  e->binary.lhs = lhs;
  e->binary.rhs = rhs;
  return e;
}

TileIRExpr tileir_expr_mul(TileIRModule mod, TileIRExpr lhs, TileIRExpr rhs)
{
  TileIRExpr e  = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind       = ExprKind::mul;
  e->binary.lhs = lhs;
  e->binary.rhs = rhs;
  return e;
}

TileIRExpr tileir_expr_neg(TileIRModule mod, TileIRExpr operand)
{
  TileIRExpr e     = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind          = ExprKind::neg;
  e->unary.operand = operand;
  return e;
}

TileIRExpr tileir_expr_floordiv(TileIRModule mod, TileIRExpr lhs, TileIRExpr rhs)
{
  TileIRExpr e  = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind       = ExprKind::floordiv;
  e->binary.lhs = lhs;
  e->binary.rhs = rhs;
  return e;
}

TileIRExpr tileir_expr_ceildiv(TileIRModule mod, TileIRExpr lhs, TileIRExpr rhs)
{
  TileIRExpr e  = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind       = ExprKind::ceildiv;
  e->binary.lhs = lhs;
  e->binary.rhs = rhs;
  return e;
}

TileIRExpr tileir_expr_tuple(TileIRModule mod, const TileIRExpr* elements, size_t count)
{
  TileIRExpr e      = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind           = ExprKind::tuple;
  e->tuple.count    = count;
  e->tuple.elements = arena_array<TileIRExpr>(&mod->arena, count);
  if (count != 0)
  {
    std::copy_n(elements, count, e->tuple.elements);
  }
  return e;
}

TileIRExpr tileir_expr_type(TileIRModule mod, const char* type_str)
{
  if (!mod || !type_str)
  {
    invalidate_module(mod);
    return nullptr;
  }

  const size_t length = strlen(type_str);
  if (length > 5 && strncmp(type_str, "ptr<", 4) == 0 && type_str[length - 1] == '>')
  {
    const size_t pointee_length = length - 5;
    char* pointee_name          = arena_array<char>(&mod->arena, pointee_length + 1);
    memcpy(pointee_name, type_str + 4, pointee_length);
    pointee_name[pointee_length] = '\0';
    TileIRExpr pointee           = tileir_expr_type(mod, pointee_name);
    if (!pointee)
    {
      return nullptr;
    }
    return tileir_expr_pointer_type(mod, pointee);
  }

  if (scalar_name_to_tag(type_str) < 0)
  {
    invalidate_module(mod);
    return nullptr;
  }

  TileIRExpr e     = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind          = ExprKind::type;
  e->type.type_str = arena_strdup(&mod->arena, type_str);
  return e;
}

TileIRExpr tileir_expr_pointer_type(TileIRModule mod, TileIRExpr pointee)
{
  if (!mod || !pointee || pointee->kind != ExprKind::type || !is_supported_pointer_pointee_name(pointee->type.type_str))
  {
    invalidate_module(mod);
    return nullptr;
  }
  TileIRExpr e            = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind                 = ExprKind::pointer_type;
  e->pointer_type.pointee = pointee;
  return e;
}

TileIRExpr tileir_expr_builtin(TileIRModule mod, const char* name, const char* type_str)
{
  TileIRExpr e        = arena_array<TileIRExpr_s>(&mod->arena);
  e->kind             = ExprKind::builtin;
  e->builtin.name     = arena_strdup(&mod->arena, name);
  e->builtin.type_str = arena_strdup(&mod->arena, type_str);
  return e;
}

TileIRExpr tileir_expr_context_num_threads(TileIRModule mod)
{
  return tileir_expr_builtin(mod, "context.num_threads", "index");
}

TileIRExpr tileir_expr_context_warp_size(TileIRModule mod)
{
  return tileir_expr_builtin(mod, "context.warp_size", "index");
}

TileIRType tileir_type_tile(TileIRModule mod, TileIRExpr shape, TileIRExpr dtype)
{
  if (!mod || !shape || shape->kind != ExprKind::tuple || !dtype)
  {
    invalidate_module(mod);
    return nullptr;
  }
  TileIRType t  = arena_array<TileIRType_s>(&mod->arena);
  t->kind       = TypeKind::tile;
  t->tile.shape = shape;
  t->tile.dtype = dtype;
  return t;
}

TileIRType tileir_type_fragment(
  TileIRModule mod,
  TileIRExpr shape,
  TileIRExpr dtype,
  TileIRMemorySpace memory_space,
  TileIRLayout mem_layout,
  TileIRLayout fragmap)
{
  return tileir_type_fragment_with_alignment(
    mod, shape, dtype, memory_space, mem_layout, fragmap, tileir_expr_int(mod, 1));
}

TileIRType tileir_type_fragment_with_alignment(
  TileIRModule mod,
  TileIRExpr shape,
  TileIRExpr dtype,
  TileIRMemorySpace memory_space,
  TileIRLayout mem_layout,
  TileIRLayout fragmap,
  TileIRExpr alignment)
{
  if (!mod || !shape || shape->kind != ExprKind::tuple || !dtype || !mem_layout || !fragmap || !alignment)
  {
    invalidate_module(mod);
    return nullptr;
  }
  TileIRType t             = arena_array<TileIRType_s>(&mod->arena);
  t->kind                  = TypeKind::fragment;
  t->fragment.shape        = shape;
  t->fragment.dtype        = dtype;
  t->fragment.alignment    = alignment;
  t->fragment.memory_space = memory_space;
  t->fragment.mem_layout   = mem_layout;
  t->fragment.fragmap      = fragmap;
  return t;
}

TileIRType tileir_type_ptr(TileIRModule mod, TileIRType pointee)
{
  if (!mod || !pointee || pointee->kind != TypeKind::scalar
      || !is_supported_pointer_pointee_name(pointee->scalar.type_str))
  {
    invalidate_module(mod);
    return nullptr;
  }
  TileIRType t       = arena_array<TileIRType_s>(&mod->arena);
  t->kind            = TypeKind::ptr;
  t->pointer.pointee = pointee;
  return t;
}

TileIRType tileir_type_scalar(TileIRModule mod, const char* type_str)
{
  if (!mod || !type_str || scalar_name_to_tag(type_str) < 0)
  {
    invalidate_module(mod);
    return nullptr;
  }
  TileIRType t       = arena_array<TileIRType_s>(&mod->arena);
  t->kind            = TypeKind::scalar;
  t->scalar.type_str = arena_strdup(&mod->arena, type_str);
  return t;
}

TileIRLayout tileir_layout(TileIRModule mod, TileIRExpr shapes, TileIRExpr strides)
{
  TileIRLayout l = arena_array<TileIRLayout_s>(&mod->arena);
  l->shapes      = shapes;
  l->strides     = strides;
  return l;
}

TileIRModule tileir_module_create()
{
  TileIRModule mod = new TileIRModule_s{};
  return mod;
}

void tileir_module_destroy(TileIRModule mod)
{
  delete mod;
}

TileIRExternFuncBuilder tileir_module_add_extern_func(TileIRModule mod, const char* sym_name)
{
  if (mod->num_extern_funcs == mod->extern_funcs_capacity)
  {
    mod->extern_funcs =
      arena_grow_array(&mod->arena, mod->extern_funcs, mod->num_extern_funcs, &mod->extern_funcs_capacity);
  }
  TileIRExternFuncBuilder d                  = arena_array<TileIRExternFuncBuilder_s>(&mod->arena);
  d->arena                                   = &mod->arena;
  d->sym_name                                = arena_strdup(&mod->arena, sym_name);
  mod->extern_funcs[mod->num_extern_funcs++] = d;
  return d;
}

void tileir_extern_func_add_const_param(TileIRExternFuncBuilder d, const char* name, TileIRConstParamKind kind)
{
  if (d->num_const_params == d->const_params_capacity)
  {
    d->const_params = arena_grow_array(d->arena, d->const_params, d->num_const_params, &d->const_params_capacity);
  }
  d->const_params[d->num_const_params].name = arena_strdup(d->arena, name);
  d->const_params[d->num_const_params].kind = kind;
  d->num_const_params++;
}

void tileir_extern_func_add_arg(TileIRExternFuncBuilder d, const char* name, TileIRType type)
{
  tileir_extern_func_add_arg_with_access(d, name, type, TILEIR_ACCESS_IN);
}

void tileir_extern_func_add_arg_with_access(
  TileIRExternFuncBuilder d, const char* name, TileIRType type, TileIRAccess access)
{
  if (d->num_args == d->args_capacity)
  {
    d->args = arena_grow_array(d->arena, d->args, d->num_args, &d->args_capacity);
  }
  d->args[d->num_args].name   = arena_strdup(d->arena, name);
  d->args[d->num_args].type   = type;
  d->args[d->num_args].access = access;
  d->num_args++;
}

void tileir_extern_func_add_result(TileIRExternFuncBuilder d, TileIRType type)
{
  if (d->num_results == d->results_capacity)
  {
    d->results = arena_grow_array(d->arena, d->results, d->num_results, &d->results_capacity);
  }
  d->results[d->num_results++] = type;
}

void tileir_extern_func_set_resources(TileIRExternFuncBuilder d, TileIRExpr thread_count, TileIRExpr shared_memory)
{
  d->thread_count  = thread_count;
  d->shared_memory = shared_memory;
}

TileIRImplBuilder tileir_module_add_impl(TileIRModule mod, const char* sym_name, const char* extern_func_sym_name)
{
  if (mod->num_impls == mod->impls_capacity)
  {
    mod->impls = arena_grow_array(&mod->arena, mod->impls, mod->num_impls, &mod->impls_capacity);
  }
  TileIRImplBuilder b          = arena_array<TileIRImplBuilder_s>(&mod->arena);
  b->arena                     = &mod->arena;
  b->sym_name                  = arena_strdup(&mod->arena, sym_name);
  b->extern_func_sym_name      = arena_strdup(&mod->arena, extern_func_sym_name);
  b->num_warps_per_cta         = -1;
  b->num_ctas_per_cga          = -1;
  mod->impls[mod->num_impls++] = b;
  return b;
}

void tileir_impl_add_const_param(TileIRImplBuilder b, const char* name, TileIRConstParamKind kind)
{
  if (b->num_const_params == b->const_params_capacity)
  {
    b->const_params = arena_grow_array(b->arena, b->const_params, b->num_const_params, &b->const_params_capacity);
  }
  b->const_params[b->num_const_params].name = arena_strdup(b->arena, name);
  b->const_params[b->num_const_params].kind = kind;
  b->num_const_params++;
}

void tileir_impl_add_const_arg(TileIRImplBuilder b, TileIRExpr value)
{
  if (b->num_const_args == b->const_args_capacity)
  {
    b->const_args = arena_grow_array(b->arena, b->const_args, b->num_const_args, &b->const_args_capacity);
  }
  b->const_args[b->num_const_args++] = value;
}

void tileir_impl_add_arg(TileIRImplBuilder b, const char* name, TileIRType type)
{
  tileir_impl_add_arg_with_access(b, name, type, TILEIR_ACCESS_INOUT);
}

void tileir_impl_add_arg_with_access(TileIRImplBuilder b, const char* name, TileIRType type, TileIRAccess access)
{
  if (b->num_args == b->args_capacity)
  {
    b->args = arena_grow_array(b->arena, b->args, b->num_args, &b->args_capacity);
  }
  b->args[b->num_args].name   = arena_strdup(b->arena, name);
  b->args[b->num_args].type   = type;
  b->args[b->num_args].access = access;
  b->num_args++;
}

void tileir_impl_add_result(TileIRImplBuilder b, TileIRType type)
{
  if (b->num_results == b->results_capacity)
  {
    b->results = arena_grow_array(b->arena, b->results, b->num_results, &b->results_capacity);
  }
  b->results[b->num_results++] = type;
}

void tileir_impl_set_exec_context(
  TileIRImplBuilder b, TileIRExecutionScope scope, int64_t num_warps_per_cta, int64_t num_ctas_per_cga)
{
  b->exec_scope        = scope;
  b->num_warps_per_cta = num_warps_per_cta;
  b->num_ctas_per_cga  = num_ctas_per_cga;
}

void tileir_impl_add_operand_constraint(
  TileIRImplBuilder b, TileIRMemorySpace mem_space, TileIRLayout mem_layout, TileIRLayout tv_layout)
{
  if (b->num_operand_constraints == b->operand_constraints_capacity)
  {
    b->operand_constraints =
      arena_grow_array(b->arena, b->operand_constraints, b->num_operand_constraints, &b->operand_constraints_capacity);
  }
  Constraint* c = &b->operand_constraints[b->num_operand_constraints++];
  c->mem_space  = mem_space;
  c->mem_layout = mem_layout;
  c->tv_layout  = tv_layout;
}

void tileir_impl_add_result_constraint(
  TileIRImplBuilder b, TileIRMemorySpace mem_space, TileIRLayout mem_layout, TileIRLayout tv_layout)
{
  if (b->num_result_constraints == b->result_constraints_capacity)
  {
    b->result_constraints =
      arena_grow_array(b->arena, b->result_constraints, b->num_result_constraints, &b->result_constraints_capacity);
  }
  Constraint* c = &b->result_constraints[b->num_result_constraints++];
  c->mem_space  = mem_space;
  c->mem_layout = mem_layout;
  c->tv_layout  = tv_layout;
}

void tileir_impl_add_frontend_abi(TileIRImplBuilder b, const char* tile_type, const char* frontend_type)
{
  if (b->num_frontend_abi == b->frontend_abi_capacity)
  {
    b->frontend_abi = arena_grow_array(b->arena, b->frontend_abi, b->num_frontend_abi, &b->frontend_abi_capacity);
  }
  FrontendABIEntry* entry = &b->frontend_abi[b->num_frontend_abi++];
  entry->tile_type        = arena_strdup(b->arena, tile_type);
  entry->frontend_type    = arena_strdup(b->arena, frontend_type);
}

void tileir_impl_set_synchronization(TileIRImplBuilder b, TileIRImplSynchronization synchronization)
{
  assert(synchronization >= TILEIR_IMPL_SYNC_NONE && synchronization <= TILEIR_IMPL_SYNC_CTA);
  b->has_synchronization = 1;
  b->synchronization     = synchronization;
}

void tileir_impl_set_scratch_smem(TileIRImplBuilder b, TileIRExpr size, TileIRExpr alignment)
{
  assert(size && "scratch size is required");
  assert(alignment && "scratch alignment is required");
  b->scratch_smem_size      = size;
  b->scratch_smem_alignment = alignment;
}

void tileir_impl_set_provider_score(TileIRImplBuilder b, int64_t score)
{
  b->has_provider_score = 1;
  b->provider_score     = score;
}

void tileir_impl_add_arch(TileIRImplBuilder b, const char* arch)
{
  if (b->num_archs == b->archs_capacity)
  {
    b->archs = arena_grow_array(b->arena, b->archs, b->num_archs, &b->archs_capacity);
  }
  b->archs[b->num_archs++] = arena_strdup(b->arena, arch);
}

static TypeTableEntry* typetab_append(TypeTable* tt, TypeTableEntryKind kind)
{
  if (tt->count == tt->capacity)
  {
    tt->entries = arena_grow_array(&tt->arena, tt->entries, tt->count, &tt->capacity);
  }
  auto& entry = tt->entries[tt->count++];
  entry.kind  = kind;
  return &entry;
}

static uint32_t typetab_add_scalar(TypeTable* tt, const char* name)
{
  for (size_t i = 0; i < tt->count; i++)
  {
    if (tt->entries[i].kind == TypeTableEntryKind::scalar && strcmp(tt->entries[i].scalar.name, name) == 0)
    {
      return (uint32_t) i;
    }
  }
  const uint32_t id     = (uint32_t) tt->count;
  TypeTableEntry* entry = typetab_append(tt, TypeTableEntryKind::scalar);
  entry->scalar.name    = name;
  return id;
}

static uint32_t typetab_add_tile(TypeTable* tt, TileIRExpr shape, TileIRExpr dtype)
{
  for (size_t i = 0; i < tt->count; i++)
  {
    if (tt->entries[i].kind == TypeTableEntryKind::tile && tt->entries[i].tile.shape == shape
        && tt->entries[i].tile.dtype == dtype)
    {
      return (uint32_t) i;
    }
  }
  const uint32_t id     = (uint32_t) tt->count;
  TypeTableEntry* entry = typetab_append(tt, TypeTableEntryKind::tile);
  entry->tile.shape     = shape;
  entry->tile.dtype     = dtype;
  return id;
}

static uint32_t typetab_add_fragment(
  TypeTable* tt,
  TileIRExpr shape,
  TileIRExpr dtype,
  TileIRMemorySpace memory_space,
  TileIRLayout mem_layout,
  TileIRLayout fragmap,
  TileIRExpr alignment)
{
  for (size_t i = 0; i < tt->count; i++)
  {
    const TypeTableEntry* entry = &tt->entries[i];
    if (entry->kind == TypeTableEntryKind::fragment && entry->fragment.shape == shape && entry->fragment.dtype == dtype
        && entry->fragment.alignment == alignment && entry->fragment.memory_space == memory_space
        && entry->fragment.mem_layout == mem_layout && entry->fragment.fragmap == fragmap)
    {
      return (uint32_t) i;
    }
  }
  const uint32_t id            = (uint32_t) tt->count;
  TypeTableEntry* entry        = typetab_append(tt, TypeTableEntryKind::fragment);
  entry->fragment.shape        = shape;
  entry->fragment.dtype        = dtype;
  entry->fragment.alignment    = alignment;
  entry->fragment.memory_space = memory_space;
  entry->fragment.mem_layout   = mem_layout;
  entry->fragment.fragmap      = fragmap;
  return id;
}

static uint32_t typetab_add_symbolic_type(TypeTable* tt, TileIRExpr expr)
{
  for (size_t i = 0; i < tt->count; i++)
  {
    if (tt->entries[i].kind == TypeTableEntryKind::symbolic_type && tt->entries[i].symbolic_type.expr == expr)
    {
      return (uint32_t) i;
    }
  }
  const uint32_t id         = (uint32_t) tt->count;
  TypeTableEntry* entry     = typetab_append(tt, TypeTableEntryKind::symbolic_type);
  entry->symbolic_type.expr = expr;
  return id;
}

static uint32_t typetab_add_ptr(TypeTable* tt, uint32_t pointee_type_id)
{
  for (size_t i = 0; i < tt->count; i++)
  {
    if (tt->entries[i].kind == TypeTableEntryKind::ptr && tt->entries[i].pointer.pointee_type_id == pointee_type_id)
    {
      return (uint32_t) i;
    }
  }
  const uint32_t id              = (uint32_t) tt->count;
  TypeTableEntry* entry          = typetab_append(tt, TypeTableEntryKind::ptr);
  entry->pointer.pointee_type_id = pointee_type_id;
  return id;
}

static uint32_t typetab_add_dtype_param(TypeTable* tt)
{
  for (size_t i = 0; i < tt->count; i++)
  {
    if (tt->entries[i].kind == TypeTableEntryKind::dtype_param)
    {
      return (uint32_t) i;
    }
  }
  const uint32_t id = (uint32_t) tt->count;
  typetab_append(tt, TypeTableEntryKind::dtype_param);
  return id;
}

static uint32_t typetab_add_shape_param(TypeTable* tt)
{
  for (size_t i = 0; i < tt->count; i++)
  {
    if (tt->entries[i].kind == TypeTableEntryKind::shape_param)
    {
      return (uint32_t) i;
    }
  }
  const uint32_t id = (uint32_t) tt->count;
  typetab_append(tt, TypeTableEntryKind::shape_param);
  return id;
}

static uint32_t typetab_add_string_param(TypeTable* tt)
{
  for (size_t i = 0; i < tt->count; i++)
  {
    if (tt->entries[i].kind == TypeTableEntryKind::string_param)
    {
      return (uint32_t) i;
    }
  }
  const uint32_t id = (uint32_t) tt->count;
  typetab_append(tt, TypeTableEntryKind::string_param);
  return id;
}

static uint32_t
typetab_add_func(TypeTable* tt, const uint32_t* inputs, size_t num_inputs, const uint32_t* results, size_t num_results)
{
  for (size_t i = 0; i < tt->count; i++)
  {
    if (tt->entries[i].kind != TypeTableEntryKind::function)
    {
      continue;
    }
    if (tt->entries[i].func.num_inputs != num_inputs)
    {
      continue;
    }
    if (tt->entries[i].func.num_results != num_results)
    {
      continue;
    }
    int match = 1;
    for (size_t j = 0; j < num_inputs && match; j++)
    {
      if (tt->entries[i].func.input_type_ids[j] != inputs[j])
      {
        match = 0;
      }
    }
    for (size_t j = 0; j < num_results && match; j++)
    {
      if (tt->entries[i].func.result_type_ids[j] != results[j])
      {
        match = 0;
      }
    }
    if (match)
    {
      return (uint32_t) i;
    }
  }
  const uint32_t id          = (uint32_t) tt->count;
  TypeTableEntry* entry      = typetab_append(tt, TypeTableEntryKind::function);
  entry->func.input_type_ids = nullptr;
  if (num_inputs > 0)
  {
    entry->func.input_type_ids = arena_array<uint32_t>(&tt->arena, num_inputs);
    memcpy(entry->func.input_type_ids, inputs, num_inputs * sizeof(uint32_t));
  }
  entry->func.num_inputs      = num_inputs;
  entry->func.result_type_ids = nullptr;
  if (num_results > 0)
  {
    entry->func.result_type_ids = arena_array<uint32_t>(&tt->arena, num_results);
    memcpy(entry->func.result_type_ids, results, num_results * sizeof(uint32_t));
  }
  entry->func.num_results = num_results;
  return id;
}

static uint32_t type_to_id(TypeTable* tt, TileIRType t)
{
  assert(t && "validated builder types must be non-null");
  switch (t->kind)
  {
    case TypeKind::tile:
      dtype_to_id(tt, t->tile.dtype);
      return typetab_add_tile(tt, t->tile.shape, t->tile.dtype);
    case TypeKind::fragment:
      dtype_to_id(tt, t->fragment.dtype);
      return typetab_add_fragment(
        tt,
        t->fragment.shape,
        t->fragment.dtype,
        t->fragment.memory_space,
        t->fragment.mem_layout,
        t->fragment.fragmap,
        t->fragment.alignment);
    case TypeKind::ptr:
      return typetab_add_ptr(tt, type_to_id(tt, t->pointer.pointee));
    case TypeKind::scalar:
      return typetab_add_scalar(tt, t->scalar.type_str);
  }
  assert(0 && "unreachable");
  return 0;
}

static uint32_t dtype_to_id(TypeTable* tt, TileIRExpr dtype)
{
  assert(dtype && "validated dtype expressions must be non-null");
  switch (dtype->kind)
  {
    case ExprKind::type:
      return typetab_add_scalar(tt, dtype->type.type_str);
    case ExprKind::pointer_type:
      return typetab_add_ptr(tt, dtype_to_id(tt, dtype->pointer_type.pointee));
    default:
      return typetab_add_symbolic_type(tt, dtype);
  }
}

static const uint8_t MAGIC[8] = {0x7F, 'T', 'i', 'l', 'e', 'I', 'R', 0x00};

constexpr uint8_t SECTION_END    = 0x00;
constexpr uint8_t SECTION_STRING = 0x01;
constexpr uint8_t SECTION_FUNC   = 0x02;
constexpr uint8_t SECTION_TYPE   = 0x05;

static const uint8_t ALIGNMENT_BYTE = 0xCB;

constexpr uint8_t ATTR_TAG_ARRAY      = 0x06;
constexpr uint8_t ATTR_TAG_STRING     = 0x05;
constexpr uint8_t ATTR_TAG_DICTIONARY = 0x0a;

static const uint8_t ATTR_TAG_CONST_PARAM[]    = {0xe2, 0x01};
static const uint8_t ATTR_TAG_EXPR_INT[]       = {0xd1, 0x01};
static const uint8_t ATTR_TAG_EXPR_VAR[]       = {0xd2, 0x01};
static const uint8_t ATTR_TAG_EXPR_MUL[]       = {0xd3, 0x01};
static const uint8_t ATTR_TAG_EXPR_ADD[]       = {0xd5, 0x01};
static const uint8_t ATTR_TAG_EXPR_FLOORDIV[]  = {0xd7, 0x01};
static const uint8_t ATTR_TAG_SYMBOLIC_TUPLE[] = {0xd8, 0x01};
static const uint8_t ATTR_TAG_LAYOUT[]         = {0xd9, 0x01};
static const uint8_t ATTR_TAG_EXPR_CEILDIV[]   = {0xda, 0x01};
static const uint8_t ATTR_TAG_CONCRETE_TYPE[]  = {0xdb, 0x01};
static const uint8_t ATTR_TAG_EXPR_NEG[]       = {0xdc, 0x01};
static const uint8_t ATTR_TAG_ACCESS[]         = {0xdf, 0x01};
static const uint8_t ATTR_TAG_EXPR_BUILTIN[]   = {0xe3, 0x01};
static const uint8_t ATTR_TAG_EXPR_CONST_STR[] = {0xe4, 0x01};

static void write_attr_tag_const_param(DynBuf* b)
{
  dynbuf_write_bytes(b, ATTR_TAG_CONST_PARAM, 2);
}

static uint32_t const_param_type_id(TypeTable* tt, TileIRConstParamKind kind)
{
  switch (kind)
  {
    case TILEIR_PARAM_INT:
      return typetab_add_scalar(tt, "index");
    case TILEIR_PARAM_DTYPE:
      return typetab_add_dtype_param(tt);
    case TILEIR_PARAM_SHAPE:
      return typetab_add_shape_param(tt);
    case TILEIR_PARAM_STRING:
      return typetab_add_string_param(tt);
  }
  return typetab_add_scalar(tt, "index");
}

static void encode_self_contained_symbolic_attr(DynBuf* b, StringTable* st, TypeTable* tt, TileIRExpr expr);

static void encode_symbolic_tuple_data(DynBuf* b, StringTable* st, TypeTable* tt, TileIRExpr expr)
{
  if (expr && expr->kind == ExprKind::tuple)
  {
    dynbuf_write_varint(b, expr->tuple.count);
    for (size_t i = 0; i < expr->tuple.count; ++i)
    {
      encode_self_contained_symbolic_attr(b, st, tt, expr->tuple.elements[i]);
    }
    return;
  }

  if (expr)
  {
    dynbuf_write_varint(b, 1);
    encode_self_contained_symbolic_attr(b, st, tt, expr);
    return;
  }

  dynbuf_write_varint(b, 0);
}

static void encode_self_contained_symbolic_tuple(DynBuf* b, StringTable* st, TypeTable* tt, TileIRExpr expr)
{
  dynbuf_write_bytes(b, ATTR_TAG_SYMBOLIC_TUPLE, 2);
  encode_symbolic_tuple_data(b, st, tt, expr);
}

static void encode_self_contained_symbolic_attr(DynBuf* b, StringTable* st, TypeTable* tt, TileIRExpr expr)
{
  if (!expr)
  {
    dynbuf_write_bytes(b, ATTR_TAG_EXPR_INT, 2);
    dynbuf_write_signed_varint(b, 0);
    return;
  }

  switch (expr->kind)
  {
    case ExprKind::integer:
      dynbuf_write_bytes(b, ATTR_TAG_EXPR_INT, 2);
      dynbuf_write_signed_varint(b, expr->int_val);
      return;
    case ExprKind::string:
      dynbuf_write_bytes(b, ATTR_TAG_EXPR_CONST_STR, 2);
      dynbuf_write_varint(b, strtab_intern(st, expr->string_val));
      return;
    case ExprKind::var:
      dynbuf_write_bytes(b, ATTR_TAG_EXPR_VAR, 2);
      dynbuf_write_varint(b, strtab_intern(st, expr->var.name));
      return;
    case ExprKind::mul:
      dynbuf_write_bytes(b, ATTR_TAG_EXPR_MUL, 2);
      encode_self_contained_symbolic_attr(b, st, tt, expr->binary.lhs);
      encode_self_contained_symbolic_attr(b, st, tt, expr->binary.rhs);
      return;
    case ExprKind::add:
      dynbuf_write_bytes(b, ATTR_TAG_EXPR_ADD, 2);
      encode_self_contained_symbolic_attr(b, st, tt, expr->binary.lhs);
      encode_self_contained_symbolic_attr(b, st, tt, expr->binary.rhs);
      return;
    case ExprKind::neg:
      dynbuf_write_bytes(b, ATTR_TAG_EXPR_NEG, 2);
      encode_self_contained_symbolic_attr(b, st, tt, expr->unary.operand);
      return;
    case ExprKind::floordiv:
      dynbuf_write_bytes(b, ATTR_TAG_EXPR_FLOORDIV, 2);
      encode_self_contained_symbolic_attr(b, st, tt, expr->binary.lhs);
      encode_self_contained_symbolic_attr(b, st, tt, expr->binary.rhs);
      return;
    case ExprKind::ceildiv:
      dynbuf_write_bytes(b, ATTR_TAG_EXPR_CEILDIV, 2);
      encode_self_contained_symbolic_attr(b, st, tt, expr->binary.lhs);
      encode_self_contained_symbolic_attr(b, st, tt, expr->binary.rhs);
      return;
    case ExprKind::tuple:
      encode_self_contained_symbolic_tuple(b, st, tt, expr);
      return;
    case ExprKind::type:
    case ExprKind::pointer_type:
      dynbuf_write_bytes(b, ATTR_TAG_CONCRETE_TYPE, 2);
      dynbuf_write_varint(b, dtype_to_id(tt, expr));
      return;
    case ExprKind::builtin:
      dynbuf_write_bytes(b, ATTR_TAG_EXPR_BUILTIN, 2);
      dynbuf_write_varint(b, strtab_intern(st, expr->builtin.name));
      dynbuf_write_varint(b, typetab_add_scalar(tt, expr->builtin.type_str));
      return;
  }
  assert(0 && "unknown expression kind");
}

static void encode_layout_data(DynBuf* b, StringTable* st, TypeTable* tt, TileIRLayout layout)
{
  if (!layout)
  {
    encode_symbolic_tuple_data(b, st, tt, nullptr);
    encode_symbolic_tuple_data(b, st, tt, nullptr);
    return;
  }
  encode_symbolic_tuple_data(b, st, tt, layout->shapes);
  encode_symbolic_tuple_data(b, st, tt, layout->strides);
}

static void encode_const_params_array(DynBuf* b, StringTable* st, TypeTable* tt, const ConstParam* params, size_t count)
{
  dynbuf_write_varint(b, count);
  for (size_t i = 0; i < count; i++)
  {
    write_attr_tag_const_param(b);
    dynbuf_write_varint(b, strtab_intern(st, params[i].name));
    const uint32_t tid = const_param_type_id(tt, params[i].kind);
    dynbuf_write_varint(b, tid);
  }
}

static void encode_self_contained_const_params_array(
  DynBuf* b, StringTable* st, TypeTable* tt, const ConstParam* params, size_t count)
{
  dynbuf_write_byte(b, ATTR_TAG_ARRAY);
  encode_const_params_array(b, st, tt, params, count);
}

static void encode_const_args_array(DynBuf* b, StringTable* st, TypeTable* tt, const TileIRExpr* args, size_t count)
{
  dynbuf_write_varint(b, count);
  for (size_t i = 0; i < count; i++)
  {
    encode_self_contained_symbolic_attr(b, st, tt, args[i]);
  }
}

static void encode_string_array(DynBuf* b, StringTable* st, const char* const* strings, size_t count)
{
  dynbuf_write_varint(b, count);
  for (size_t i = 0; i < count; i++)
  {
    dynbuf_write_byte(b, ATTR_TAG_STRING);
    dynbuf_write_varint(b, strtab_intern(st, strings[i]));
  }
}

static void encode_empty_region(DynBuf* b)
{
  dynbuf_write_varint(b, 0);
}

static void encode_self_contained_access_dict_array(DynBuf* b, StringTable* st, TileIRExternFuncBuilder d)
{
  dynbuf_write_byte(b, ATTR_TAG_ARRAY);
  dynbuf_write_varint(b, d->num_args);
  for (size_t i = 0; i < d->num_args; ++i)
  {
    dynbuf_write_byte(b, ATTR_TAG_DICTIONARY);
    dynbuf_write_varint(b, 1);
    dynbuf_write_varint(b, strtab_intern(st, "cuda_tile.preview$access"));
    dynbuf_write_bytes(b, ATTR_TAG_ACCESS, 2);
    dynbuf_write_varint(b, static_cast<uint64_t>(d->args[i].access));
  }
}

static int impl_arg_uses_fragment_abi(TileIRImplBuilder impl, size_t index)
{
  return impl->args[index].type->kind == TypeKind::fragment;
}

static int has_impl_arg_attrs(TileIRImplBuilder impl)
{
  for (size_t i = 0; i < impl->num_args; ++i)
  {
    if (impl_arg_uses_fragment_abi(impl, i))
    {
      return 1;
    }
  }
  return 0;
}

static int has_impl_result_attrs(TileIRImplBuilder impl)
{
  (void) impl;
  return 0;
}

static void encode_impl_arg_attrs(DynBuf* b, StringTable* st, TileIRImplBuilder impl)
{
  dynbuf_write_varint(b, impl->num_args);
  for (size_t i = 0; i < impl->num_args; ++i)
  {
    const int hasAccess = impl_arg_uses_fragment_abi(impl, i);
    dynbuf_write_byte(b, ATTR_TAG_DICTIONARY);
    dynbuf_write_varint(b, hasAccess);
    if (hasAccess)
    {
      dynbuf_write_varint(b, strtab_intern(st, "cuda_tile.preview$access"));
      dynbuf_write_bytes(b, ATTR_TAG_ACCESS, 2);
      dynbuf_write_varint(b, static_cast<uint64_t>(impl->args[i].access));
    }
  }
}

static void encode_impl_result_attrs(DynBuf* b, StringTable* st, TypeTable* tt, TileIRImplBuilder impl)
{
  (void) b;
  (void) st;
  (void) tt;
  (void) impl;
}

static uint32_t build_func_type(
  TypeTable* tt, const TileIRArgument* args, size_t numArgs, const TileIRType* resultTypes, size_t numResults)
{
  std::vector<uint32_t> inputIds(numArgs);
  std::vector<uint32_t> resultIds(numResults);
  for (size_t i = 0; i < numArgs; i++)
  {
    inputIds[i] = type_to_id(tt, args[i].type);
  }
  for (size_t i = 0; i < numResults; i++)
  {
    resultIds[i] = type_to_id(tt, resultTypes[i]);
  }
  return typetab_add_func(tt, inputIds.data(), numArgs, resultIds.data(), numResults);
}

static void encode_impl(DynBuf* b, StringTable* st, TypeTable* tt, TileIRImplBuilder impl)
{
  const uint32_t funcTypeId = build_func_type(tt, impl->args, impl->num_args, impl->results, impl->num_results);

  uint32_t flags = 0;
  if (impl->num_const_params > 0)
  {
    flags |= (1 << 0);
  }
  if (impl->num_const_args > 0)
  {
    flags |= (1 << 1);
  }
  if (has_impl_arg_attrs(impl))
  {
    flags |= (1 << 2);
  }
  if (has_impl_result_attrs(impl))
  {
    flags |= (1 << 3);
  }
  for (size_t i = 0; i < impl->num_args; ++i)
  {
    if (impl_arg_uses_fragment_abi(impl, i))
    {
      assert(impl->has_synchronization && "fragment-map implementations require synchronization");
    }
  }
  if (impl->scratch_smem_size)
  {
    assert(impl->scratch_smem_alignment && "scratch alignment must accompany scratch size");
    flags |= (1 << 4);
  }
  if (impl->num_archs > 0)
  {
    flags |= (1 << 6);
  }
  if (impl->num_frontend_abi > 0)
  {
    flags |= (1 << 7);
  }
  if (impl->has_synchronization)
  {
    flags |= (1 << 8);
  }
  if (impl->has_provider_score)
  {
    flags |= (1 << 9);
  }
  dynbuf_write_varint(b, flags);
  dynbuf_write_varint(b, strtab_intern(st, impl->sym_name));
  dynbuf_write_varint(b, strtab_intern(st, impl->extern_func_sym_name));

  if (flags & (1 << 0))
  {
    encode_const_params_array(b, st, tt, impl->const_params, impl->num_const_params);
  }
  if (flags & (1 << 1))
  {
    encode_const_args_array(b, st, tt, impl->const_args, impl->num_const_args);
  }

  dynbuf_write_varint(b, funcTypeId);

  if (flags & (1 << 2))
  {
    encode_impl_arg_attrs(b, st, impl);
  }
  if (flags & (1 << 3))
  {
    encode_impl_result_attrs(b, st, tt, impl);
  }
  if (flags & (1 << 4))
  {
    encode_self_contained_symbolic_attr(b, st, tt, impl->scratch_smem_size);
    encode_self_contained_symbolic_attr(b, st, tt, impl->scratch_smem_alignment);
  }
  if (flags & (1 << 6))
  {
    encode_string_array(b, st, impl->archs, impl->num_archs);
  }
  if (flags & (1 << 7))
  {
    dynbuf_write_varint(b, impl->num_frontend_abi);
    for (size_t i = 0; i < impl->num_frontend_abi; ++i)
    {
      dynbuf_write_varint(b, strtab_intern(st, impl->frontend_abi[i].tile_type));
      dynbuf_write_byte(b, ATTR_TAG_STRING);
      dynbuf_write_varint(b, strtab_intern(st, impl->frontend_abi[i].frontend_type));
    }
  }
  if (flags & (1 << 8))
  {
    dynbuf_write_varint(b, static_cast<uint64_t>(impl->synchronization));
  }
  if (flags & (1 << 9))
  {
    dynbuf_write_varint(b, (uint64_t) impl->provider_score);
  }
  dynbuf_write_varint(b, 1);
  encode_empty_region(b);
}

static void
write_section_header(DynBuf* out, uint8_t sectionID, const uint8_t* payload, size_t payloadLen, uint64_t alignment)
{
  uint8_t idByte = sectionID & 0x7F;
  if (alignment > 1)
  {
    idByte |= 0x80;
  }
  dynbuf_write_byte(out, idByte);
  dynbuf_write_varint(out, payloadLen);
  if (alignment > 1)
  {
    dynbuf_write_varint(out, alignment);
    const size_t pos = out->size();
    const size_t pad = (alignment - (pos % alignment)) % alignment;
    for (size_t i = 0; i < pad; i++)
    {
      dynbuf_write_byte(out, ALIGNMENT_BYTE);
    }
  }
  dynbuf_write_bytes(out, payload, payloadLen);
}

static void write_string_section(DynBuf* out, const StringTable* st)
{
  DynBuf payload;
  payload.reserve(1024);

  dynbuf_write_varint(&payload, st->strings.size());

  while (payload.size() % 4 != 0)
  {
    dynbuf_write_byte(&payload, ALIGNMENT_BYTE);
  }

  const size_t offsets_pos = payload.size();
  for (size_t i = 0; i < st->strings.size(); i++)
  {
    dynbuf_write_u32_le(&payload, 0);
  }

  uint32_t running = 0;
  for (size_t i = 0; i < st->strings.size(); i++)
  {
    uint32_t offset_le = running;
    memcpy(payload.data() + offsets_pos + (i * 4), &offset_le, 4);
    const size_t len = strlen(st->strings[i]);
    dynbuf_write_bytes(&payload, st->strings[i], len);
    running += (uint32_t) len;
  }

  write_section_header(out, SECTION_STRING, payload.data(), payload.size(), 4);
}

constexpr uint8_t TYPETAG_I1            = 0;
constexpr uint8_t TYPETAG_I8            = 1;
constexpr uint8_t TYPETAG_I16           = 2;
constexpr uint8_t TYPETAG_I32           = 3;
constexpr uint8_t TYPETAG_I64           = 4;
constexpr uint8_t TYPETAG_F16           = 5;
constexpr uint8_t TYPETAG_BF16          = 6;
constexpr uint8_t TYPETAG_F32           = 7;
constexpr uint8_t TYPETAG_TF32          = 8;
constexpr uint8_t TYPETAG_F64           = 9;
constexpr uint8_t TYPETAG_F8E4M3FN      = 10;
constexpr uint8_t TYPETAG_F8E5M2        = 11;
constexpr uint8_t TYPETAG_POINTER       = 12;
constexpr uint8_t TYPETAG_TILE          = 13;
constexpr uint8_t TYPETAG_FUNCTION      = 16;
constexpr uint8_t TYPETAG_F8E8M0FNU     = 18;
constexpr uint8_t TYPETAG_F4E2M1FN      = 19;
constexpr uint8_t TYPETAG_I4            = 22;
constexpr uint8_t TYPETAG_SYMBOLIC_TYPE = 0xD1;
constexpr uint8_t TYPETAG_FRAGMENT      = 0xD2;
constexpr uint8_t TYPETAG_DTYPE_PARAM   = 0xD3;
constexpr uint8_t TYPETAG_SHAPE_PARAM   = 0xD4;
constexpr uint8_t TYPETAG_STRING_PARAM  = 0xD5;
constexpr uint8_t TYPETAG_INDEX         = 0xD6;

static int scalar_name_to_tag(const char* name)
{
  if (!name)
  {
    return -1;
  }
  if (strcmp(name, "i1") == 0)
  {
    return TYPETAG_I1;
  }
  if (strcmp(name, "i4") == 0)
  {
    return TYPETAG_I4;
  }
  if (strcmp(name, "i8") == 0)
  {
    return TYPETAG_I8;
  }
  if (strcmp(name, "i16") == 0)
  {
    return TYPETAG_I16;
  }
  if (strcmp(name, "i32") == 0)
  {
    return TYPETAG_I32;
  }
  if (strcmp(name, "i64") == 0)
  {
    return TYPETAG_I64;
  }
  if (strcmp(name, "index") == 0)
  {
    return TYPETAG_INDEX;
  }
  if (strcmp(name, "f16") == 0)
  {
    return TYPETAG_F16;
  }
  if (strcmp(name, "bf16") == 0)
  {
    return TYPETAG_BF16;
  }
  if (strcmp(name, "f32") == 0)
  {
    return TYPETAG_F32;
  }
  if (strcmp(name, "tf32") == 0)
  {
    return TYPETAG_TF32;
  }
  if (strcmp(name, "f64") == 0)
  {
    return TYPETAG_F64;
  }
  if (strcmp(name, "f8e4m3fn") == 0 || strcmp(name, "f8E4M3FN") == 0)
  {
    return TYPETAG_F8E4M3FN;
  }
  if (strcmp(name, "f8e5m2") == 0 || strcmp(name, "f8E5M2") == 0)
  {
    return TYPETAG_F8E5M2;
  }
  if (strcmp(name, "f8e8m0fnu") == 0 || strcmp(name, "f8E8M0FNU") == 0)
  {
    return TYPETAG_F8E8M0FNU;
  }
  if (strcmp(name, "f4e2m1fn") == 0 || strcmp(name, "f4E2M1FN") == 0)
  {
    return TYPETAG_F4E2M1FN;
  }
  return -1;
}

static bool is_supported_pointer_pointee_name(const char* name)
{
  return scalar_name_to_tag(name) >= 0 && strcmp(name, "i4") != 0;
}

static void write_single_type_data(DynBuf* b, StringTable* st, const TypeTableEntry* e, TypeTable* tt)
{
  assert((e->kind != TypeTableEntryKind::symbolic_type || TILEIR_BYTECODE_MINOR_VERSION >= 5)
         && "symbolic element types require bytecode 13.5+");
  switch (e->kind)
  {
    case TypeTableEntryKind::scalar: {
      const int tag = scalar_name_to_tag(e->scalar.name);
      assert(tag >= 0 && "validated scalar type must have a bytecode tag");
      dynbuf_write_varint(b, (uint64_t) tag);
      break;
    }
    case TypeTableEntryKind::function:
      dynbuf_write_varint(b, TYPETAG_FUNCTION);
      dynbuf_write_varint(b, e->func.num_inputs);
      for (size_t j = 0; j < e->func.num_inputs; j++)
      {
        dynbuf_write_varint(b, e->func.input_type_ids[j]);
      }
      dynbuf_write_varint(b, e->func.num_results);
      for (size_t j = 0; j < e->func.num_results; j++)
      {
        dynbuf_write_varint(b, e->func.result_type_ids[j]);
      }
      break;
    case TypeTableEntryKind::tile: {
      TileIRExpr dtype = e->tile.dtype;
      dynbuf_write_varint(b, TYPETAG_TILE);
      dynbuf_write_varint(b, dtype_to_id(tt, dtype));

      TileIRExpr shape = e->tile.shape;
      assert(shape && shape->kind == ExprKind::tuple);
      dynbuf_write_varint(b, shape->tuple.count);
      for (size_t i = 0; i < shape->tuple.count; ++i)
      {
        TileIRExpr dim = shape->tuple.elements[i];
        dynbuf_write_i64_le(b, dim->kind == ExprKind::integer ? dim->int_val : INT64_MIN);
      }
#if TILEIR_BYTECODE_MINOR_VERSION >= 5
      if (shape_has_symbolic_dimensions(shape))
      {
        encode_self_contained_symbolic_tuple(b, st, tt, shape);
      }
#else
      for (size_t i = 0; i < shape->tuple.count; ++i)
      {
        assert(shape->tuple.elements[i]->kind == ExprKind::integer && "symbolic tile shapes require bytecode 13.5+");
      }
#endif
      break;
    }
    case TypeTableEntryKind::fragment: {
      TileIRExpr shape = e->fragment.shape;
      assert(shape && shape->kind == ExprKind::tuple);
      assert(e->fragment.dtype);
      dynbuf_write_varint(b, TYPETAG_FRAGMENT);
      encode_self_contained_symbolic_tuple(b, st, tt, shape);
      dynbuf_write_varint(b, shape->tuple.count);
      for (size_t i = 0; i < shape->tuple.count; ++i)
      {
        TileIRExpr dim = shape->tuple.elements[i];
        assert(dim && dim->kind == ExprKind::integer);
        dynbuf_write_i64_le(b, dim->int_val);
      }
      dynbuf_write_varint(b, dtype_to_id(tt, e->fragment.dtype));
      dynbuf_write_varint(b, (static_cast<uint32_t>(e->fragment.memory_space) - 1));
      dynbuf_write_bytes(b, ATTR_TAG_LAYOUT, 2);
      encode_layout_data(b, st, tt, e->fragment.mem_layout);
      dynbuf_write_bytes(b, ATTR_TAG_LAYOUT, 2);
      encode_layout_data(b, st, tt, e->fragment.fragmap);
      encode_self_contained_symbolic_attr(b, st, tt, e->fragment.alignment);
      break;
    }
    case TypeTableEntryKind::symbolic_type:
      dynbuf_write_varint(b, TYPETAG_SYMBOLIC_TYPE);
      encode_self_contained_symbolic_attr(b, st, tt, e->symbolic_type.expr);
      break;
    case TypeTableEntryKind::ptr:
      dynbuf_write_varint(b, TYPETAG_POINTER);
      dynbuf_write_varint(b, 0);
      dynbuf_write_varint(b, e->pointer.pointee_type_id);
      break;
    case TypeTableEntryKind::dtype_param:
      dynbuf_write_varint(b, TYPETAG_DTYPE_PARAM);
      break;
    case TypeTableEntryKind::shape_param:
      dynbuf_write_varint(b, TYPETAG_SHAPE_PARAM);
      break;
    case TypeTableEntryKind::string_param:
      dynbuf_write_varint(b, TYPETAG_STRING_PARAM);
      break;
  }
}

static void write_type_section(DynBuf* out, StringTable* st, TypeTable* tt)
{
  DynBuf payload;
  payload.reserve(1024);

  dynbuf_write_varint(&payload, tt->count);

  while (payload.size() % 4 != 0)
  {
    dynbuf_write_byte(&payload, ALIGNMENT_BYTE);
  }

  const size_t offsets_pos = payload.size();
  for (size_t i = 0; i < tt->count; i++)
  {
    dynbuf_write_u32_le(&payload, 0);
  }

  const size_t data_start = payload.size();
  for (size_t i = 0; i < tt->count; i++)
  {
    uint32_t offset = (uint32_t) (payload.size() - data_start);
    memcpy(payload.data() + offsets_pos + (i * 4), &offset, 4);
    write_single_type_data(&payload, st, &tt->entries[i], tt);
  }

  write_section_header(out, SECTION_TYPE, payload.data(), payload.size(), 4);
}

static uint32_t build_extern_func_type(TypeTable* tt, TileIRExternFuncBuilder d)
{
  return build_func_type(tt, d->args, d->num_args, d->results, d->num_results);
}

static uint32_t build_impl_func_type(TypeTable* tt, TileIRImplBuilder impl)
{
  return build_func_type(tt, impl->args, impl->num_args, impl->results, impl->num_results);
}

static void write_function_section(DynBuf* out, StringTable* st, TypeTable* tt, TileIRModule mod)
{
  DynBuf payload;
  payload.reserve(1024);

  dynbuf_write_varint(&payload, mod->num_extern_funcs + mod->num_impls);

  for (size_t i = 0; i < mod->num_extern_funcs; i++)
  {
    TileIRExternFuncBuilder d = mod->extern_funcs[i];
    dynbuf_write_varint(&payload, strtab_intern(st, d->sym_name));
    dynbuf_write_varint(&payload, build_extern_func_type(tt, d));
    dynbuf_write_byte(&payload, 0x01);
    dynbuf_write_varint(&payload, 0);
    encode_self_contained_access_dict_array(&payload, st, d);
    dynbuf_write_varint(&payload, 0);
    encode_self_contained_const_params_array(&payload, st, tt, d->const_params, d->num_const_params);
  }

  for (size_t i = 0; i < mod->num_impls; i++)
  {
    TileIRImplBuilder impl = mod->impls[i];
    dynbuf_write_varint(&payload, strtab_intern(st, impl->sym_name));
    dynbuf_write_varint(&payload, build_impl_func_type(tt, impl));
    dynbuf_write_byte(&payload, 0x05);
    dynbuf_write_varint(&payload, 0);
    encode_impl(&payload, st, tt, impl);
    dynbuf_write_varint(&payload, 0);
  }

  while (payload.size() % 8 != 0)
  {
    dynbuf_write_byte(&payload, ALIGNMENT_BYTE);
  }
  write_section_header(out, SECTION_FUNC, payload.data(), payload.size(), 8);
}

static void collect_expr_strings(StringTable* st, TileIRExpr e)
{
  if (!e)
  {
    return;
  }
  switch (e->kind)
  {
    case ExprKind::integer:
      break;
    case ExprKind::string:
      strtab_intern(st, e->string_val);
      break;
    case ExprKind::var:
      strtab_intern(st, e->var.name);
      break;
    case ExprKind::add:
    case ExprKind::mul:
    case ExprKind::floordiv:
    case ExprKind::ceildiv:
      collect_expr_strings(st, e->binary.lhs);
      collect_expr_strings(st, e->binary.rhs);
      break;
    case ExprKind::neg:
      collect_expr_strings(st, e->unary.operand);
      break;
    case ExprKind::tuple:
      for (size_t i = 0; i < e->tuple.count; i++)
      {
        collect_expr_strings(st, e->tuple.elements[i]);
      }
      break;
    case ExprKind::type:
      strtab_intern(st, e->type.type_str);
      break;
    case ExprKind::pointer_type:
      collect_expr_strings(st, e->pointer_type.pointee);
      break;
    case ExprKind::builtin:
      strtab_intern(st, e->builtin.name);
      strtab_intern(st, e->builtin.type_str);
      break;
  }
}

static void collect_expr_types(TypeTable* tt, TileIRExpr e)
{
  if (!e)
  {
    return;
  }
  switch (e->kind)
  {
    case ExprKind::integer:
    case ExprKind::string:
    case ExprKind::var:
      break;
    case ExprKind::add:
    case ExprKind::mul:
    case ExprKind::floordiv:
    case ExprKind::ceildiv:
      collect_expr_types(tt, e->binary.lhs);
      collect_expr_types(tt, e->binary.rhs);
      break;
    case ExprKind::neg:
      collect_expr_types(tt, e->unary.operand);
      break;
    case ExprKind::tuple:
      for (size_t i = 0; i < e->tuple.count; i++)
      {
        collect_expr_types(tt, e->tuple.elements[i]);
      }
      break;
    case ExprKind::type:
      typetab_add_scalar(tt, e->type.type_str);
      break;
    case ExprKind::pointer_type:
      dtype_to_id(tt, e);
      break;
    case ExprKind::builtin:
      typetab_add_scalar(tt, e->builtin.type_str);
      break;
  }
}

static void collect_layout_strings(StringTable* st, TileIRLayout l);
static void collect_layout_types(TypeTable* tt, TileIRLayout l);

static void collect_type_strings(StringTable* st, TileIRType t)
{
  if (!t)
  {
    return;
  }
  switch (t->kind)
  {
    case TypeKind::tile:
      collect_expr_strings(st, t->tile.shape);
      collect_expr_strings(st, t->tile.dtype);
      break;
    case TypeKind::fragment:
      collect_expr_strings(st, t->fragment.shape);
      collect_expr_strings(st, t->fragment.dtype);
      collect_expr_strings(st, t->fragment.alignment);
      collect_layout_strings(st, t->fragment.mem_layout);
      collect_layout_strings(st, t->fragment.fragmap);
      break;
    case TypeKind::ptr:
      collect_type_strings(st, t->pointer.pointee);
      break;
    case TypeKind::scalar:
      strtab_intern(st, t->scalar.type_str);
      break;
  }
}

static void collect_type_types(TypeTable* tt, TileIRType t)
{
  if (!t)
  {
    return;
  }
  switch (t->kind)
  {
    case TypeKind::tile:
      collect_expr_types(tt, t->tile.shape);
      collect_expr_types(tt, t->tile.dtype);
      break;
    case TypeKind::fragment:
      collect_expr_types(tt, t->fragment.shape);
      collect_expr_types(tt, t->fragment.dtype);
      collect_expr_types(tt, t->fragment.alignment);
      collect_layout_types(tt, t->fragment.mem_layout);
      collect_layout_types(tt, t->fragment.fragmap);
      break;
    case TypeKind::ptr:
      collect_type_types(tt, t->pointer.pointee);
      type_to_id(tt, t->pointer.pointee);
      break;
    case TypeKind::scalar:
      typetab_add_scalar(tt, t->scalar.type_str);
      break;
  }
}

static void collect_layout_strings(StringTable* st, TileIRLayout l)
{
  if (!l)
  {
    return;
  }
  collect_expr_strings(st, l->shapes);
  collect_expr_strings(st, l->strides);
}

static void collect_layout_types(TypeTable* tt, TileIRLayout l)
{
  if (!l)
  {
    return;
  }
  collect_expr_types(tt, l->shapes);
  collect_expr_types(tt, l->strides);
}

static bool collect_strings_and_types(TileIRModule mod, StringTable* st, TypeTable* tt)
{
  bool containsPreviewAttributes = mod->num_extern_funcs != 0 || mod->num_impls != 0;

  for (size_t i = 0; i < mod->num_extern_funcs; i++)
  {
    TileIRExternFuncBuilder d = mod->extern_funcs[i];
    strtab_intern(st, d->sym_name);
    if (d->num_args > 0)
    {
      strtab_intern(st, "cuda_tile.preview$access");
    }
    for (size_t j = 0; j < d->num_const_params; j++)
    {
      strtab_intern(st, d->const_params[j].name);
      const_param_type_id(tt, d->const_params[j].kind);
    }
    for (size_t j = 0; j < d->num_args; j++)
    {
      if (d->args[j].name)
      {
        strtab_intern(st, d->args[j].name);
      }
      collect_type_strings(st, d->args[j].type);
      collect_type_types(tt, d->args[j].type);
      type_to_id(tt, d->args[j].type);
    }
    for (size_t j = 0; j < d->num_results; j++)
    {
      collect_type_strings(st, d->results[j]);
      collect_type_types(tt, d->results[j]);
      type_to_id(tt, d->results[j]);
    }
  }

  for (size_t i = 0; i < mod->num_impls; i++)
  {
    TileIRImplBuilder impl = mod->impls[i];
    strtab_intern(st, impl->sym_name);
    strtab_intern(st, impl->extern_func_sym_name);
    if (impl->num_args > 0)
    {
      strtab_intern(st, "cuda_tile.preview$access");
    }
    if (impl->num_operand_constraints > 0 || impl->num_result_constraints > 0)
    {
      strtab_intern(st, "cuda_tile.constraints");
    }
    for (size_t j = 0; j < impl->num_const_params; j++)
    {
      strtab_intern(st, impl->const_params[j].name);
      const_param_type_id(tt, impl->const_params[j].kind);
    }
    for (size_t j = 0; j < impl->num_const_args; j++)
    {
      containsPreviewAttributes = true;
      collect_expr_strings(st, impl->const_args[j]);
      collect_expr_types(tt, impl->const_args[j]);
    }
    for (size_t j = 0; j < impl->num_args; j++)
    {
      if (impl->args[j].name)
      {
        strtab_intern(st, impl->args[j].name);
      }
      collect_type_strings(st, impl->args[j].type);
      collect_type_types(tt, impl->args[j].type);
      type_to_id(tt, impl->args[j].type);
    }
    for (size_t j = 0; j < impl->num_results; ++j)
    {
      collect_type_strings(st, impl->results[j]);
      collect_type_types(tt, impl->results[j]);
      type_to_id(tt, impl->results[j]);
    }
    for (size_t j = 0; j < impl->num_archs; j++)
    {
      strtab_intern(st, impl->archs[j]);
    }
    for (size_t j = 0; j < impl->num_operand_constraints; j++)
    {
      containsPreviewAttributes = true;
      collect_layout_strings(st, impl->operand_constraints[j].mem_layout);
      collect_layout_strings(st, impl->operand_constraints[j].tv_layout);
      collect_layout_types(tt, impl->operand_constraints[j].mem_layout);
      collect_layout_types(tt, impl->operand_constraints[j].tv_layout);
    }
    for (size_t j = 0; j < impl->num_result_constraints; j++)
    {
      containsPreviewAttributes = true;
      collect_layout_strings(st, impl->result_constraints[j].mem_layout);
      collect_layout_strings(st, impl->result_constraints[j].tv_layout);
      collect_layout_types(tt, impl->result_constraints[j].mem_layout);
      collect_layout_types(tt, impl->result_constraints[j].tv_layout);
    }
    collect_expr_strings(st, impl->scratch_smem_size);
    collect_expr_strings(st, impl->scratch_smem_alignment);
    collect_expr_types(tt, impl->scratch_smem_size);
    collect_expr_types(tt, impl->scratch_smem_alignment);
    for (size_t j = 0; j < impl->num_frontend_abi; ++j)
    {
      strtab_intern(st, impl->frontend_abi[j].tile_type);
      strtab_intern(st, impl->frontend_abi[j].frontend_type);
    }
  }
  return containsPreviewAttributes;
}

static bool typetab_contains_preview_content(const TypeTable* tt)
{
  for (size_t i = 0; i < tt->count; ++i)
  {
    const TypeTableEntry* entry = &tt->entries[i];
    if (entry->kind == TypeTableEntryKind::symbolic_type || entry->kind == TypeTableEntryKind::fragment)
    {
      return true;
    }
    if (entry->kind != TypeTableEntryKind::tile)
    {
      continue;
    }
    if (entry->tile.dtype && entry->tile.dtype->kind != ExprKind::type
        && entry->tile.dtype->kind != ExprKind::pointer_type)
    {
      return true;
    }
    if (shape_has_symbolic_dimensions(entry->tile.shape))
    {
      return true;
    }
  }
  return false;
}

TileIRLPResult tileir_module_serialize(TileIRModule mod, const void** out_data, size_t* out_size)
{
  if (!out_data || !out_size)
  {
    return TILEIR_LP_ERROR_INVALID_ARGUMENT;
  }
  *out_data = nullptr;
  *out_size = 0;
  if (!mod || mod->invalid_builder_state)
  {
    return TILEIR_LP_ERROR_INVALID_ARGUMENT;
  }

  StringTable st{};
  TypeTable tt{};

  const bool containsPreviewAttributes = collect_strings_and_types(mod, &st, &tt);

  for (size_t i = 0; i < mod->num_extern_funcs; i++)
  {
    TileIRExternFuncBuilder d = mod->extern_funcs[i];
    build_func_type(&tt, d->args, d->num_args, d->results, d->num_results);
  }
  for (size_t i = 0; i < mod->num_impls; i++)
  {
    TileIRImplBuilder impl = mod->impls[i];
    build_func_type(&tt, impl->args, impl->num_args, impl->results, impl->num_results);
  }

  for (size_t i = 0; i < tt.count; i++)
  {
    if (tt.entries[i].kind == TypeTableEntryKind::scalar)
    {
      strtab_intern(&st, tt.entries[i].scalar.name);
    }
  }
  strtab_intern(&st, "i64");

  DynBuf buf;
  buf.reserve(1024);

  dynbuf_write_bytes(&buf, MAGIC, 8);

  dynbuf_write_byte(&buf, 13);
  dynbuf_write_byte(&buf, TILEIR_BYTECODE_MINOR_VERSION);
  dynbuf_write_byte(
    &buf,
    (typetab_contains_preview_content(&tt) || containsPreviewAttributes) ? TILEIR_VERSION_TAG_CONTAINS_PREVIEW : 0);
  dynbuf_write_byte(&buf, 0);

  write_string_section(&buf, &st);

  write_type_section(&buf, &st, &tt);

  write_function_section(&buf, &st, &tt, mod);

  dynbuf_write_byte(&buf, SECTION_END);

  mod->serialized_data = std::move(buf);
  *out_data            = mod->serialized_data.data();
  *out_size            = mod->serialized_data.size();

  return TILEIR_LP_SUCCESS;
}
