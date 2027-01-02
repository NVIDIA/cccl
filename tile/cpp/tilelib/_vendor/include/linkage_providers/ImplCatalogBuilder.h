// SPDX-License-Identifier: Apache-2.0

#ifndef SIMT_INTEROP_IMPL_CATALOG_BUILDER_H
#define SIMT_INTEROP_IMPL_CATALOG_BUILDER_H

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "linkage_providers/TileLinkageProvider.h"
#include "tile_ir/linkage_provider/TileIRBytecodeBuilder.h"

namespace cutile::linkage_provider
{
class ImplCatalogBuilder
{
public:
  enum class MemorySpace
  {
    Local  = TILEIR_MEMORY_SPACE_RMEM,
    Shared = TILEIR_MEMORY_SPACE_SMEM,
    Tensor = TILEIR_MEMORY_SPACE_TMEM,
  };

  enum class Synchronization
  {
    None      = TILEIR_IMPL_SYNC_NONE,
    Warp      = TILEIR_IMPL_SYNC_WARP,
    Warpgroup = TILEIR_IMPL_SYNC_WARPGROUP,
    CTA       = TILEIR_IMPL_SYNC_CTA,
  };

  enum class Access
  {
    In    = TILEIR_ACCESS_IN,
    Out   = TILEIR_ACCESS_OUT,
    InOut = TILEIR_ACCESS_INOUT,
  };

  enum class ConstantParameterKind
  {
    Integer  = TILEIR_PARAM_INT,
    DataType = TILEIR_PARAM_DTYPE,
    Shape    = TILEIR_PARAM_SHAPE,
    String   = TILEIR_PARAM_STRING,
  };

  class Expression
  {
  public:
    friend class ExpressionArg;

    friend Expression operator+(Expression lhs, Expression rhs)
    {
      lhs.requireSameModule(rhs.module_);
      return {lhs.module_, tileir_expr_add(lhs.module_, lhs.value_, rhs.value_)};
    }

    friend Expression operator+(Expression lhs, std::int64_t rhs)
    {
      return lhs + Expression(lhs.module_, tileir_expr_int(lhs.module_, rhs));
    }

    friend Expression operator+(std::int64_t lhs, Expression rhs)
    {
      return Expression(rhs.module_, tileir_expr_int(rhs.module_, lhs)) + rhs;
    }

    friend Expression operator-(Expression value)
    {
      return {value.module_, tileir_expr_neg(value.module_, value.value_)};
    }

    friend Expression operator-(Expression lhs, Expression rhs)
    {
      return lhs + (-rhs);
    }

    friend Expression operator-(Expression lhs, std::int64_t rhs)
    {
      return lhs - Expression(lhs.module_, tileir_expr_int(lhs.module_, rhs));
    }

    friend Expression operator-(std::int64_t lhs, Expression rhs)
    {
      return Expression(rhs.module_, tileir_expr_int(rhs.module_, lhs)) - rhs;
    }

    friend Expression operator*(Expression lhs, Expression rhs)
    {
      lhs.requireSameModule(rhs.module_);
      return {lhs.module_, tileir_expr_mul(lhs.module_, lhs.value_, rhs.value_)};
    }

    friend Expression operator*(Expression lhs, std::int64_t rhs)
    {
      return lhs * Expression(lhs.module_, tileir_expr_int(lhs.module_, rhs));
    }

    friend Expression operator*(std::int64_t lhs, Expression rhs)
    {
      return Expression(rhs.module_, tileir_expr_int(rhs.module_, lhs)) * rhs;
    }

  private:
    TileIRModule module_;
    TileIRExpr value_;

    Expression(TileIRModule module, TileIRExpr value)
        : module_(module)
        , value_(value)
    {}

    void requireSameModule(TileIRModule module) const
    {
      if (module_ != module)
      {
        throw std::invalid_argument("catalog values must come from the same builder");
      }
    }

    friend class ImplCatalogBuilder;
  };

  class ExpressionArg
  {
  public:
    ExpressionArg(Expression value)
        : module_(value.module_)
        , value_(value.value_)
        , isInteger_(false)
    {}

    ExpressionArg(std::int64_t value)
        : module_(nullptr)
        , integerValue_(value)
        , isInteger_(true)
    {}

  private:
    TileIRModule module_;
    TileIRExpr value_{};
    std::int64_t integerValue_ = 0;
    bool isInteger_;

    friend class ImplCatalogBuilder;
  };

  class Layout
  {
    TileIRModule module_;
    TileIRLayout value_;

    Layout(TileIRModule module, TileIRLayout value)
        : module_(module)
        , value_(value)
    {}

    friend class ImplCatalogBuilder;
  };

  class Type
  {
    TileIRModule module_;
    TileIRType value_;

    Type(TileIRModule module, TileIRType value)
        : module_(module)
        , value_(value)
    {}

    friend class ImplCatalogBuilder;
  };

  class Tile
  {
    TileIRModule module_;
    TileIRExpr shape_;
    TileIRExpr dtype_;

    Tile(TileIRModule module, TileIRExpr shape, TileIRExpr dtype)
        : module_(module)
        , shape_(shape)
        , dtype_(dtype)
    {}

    friend class ImplCatalogBuilder;
  };

  class Implementation
  {
  public:
    Implementation& constantParameter(const std::string& name, ConstantParameterKind kind)
    {
      tileir_impl_add_const_param(value_, name.c_str(), static_cast<TileIRConstParamKind>(kind));
      return *this;
    }

    Implementation& constantArgument(Expression value)
    {
      requireSameModule(value.module_);
      tileir_impl_add_const_arg(value_, value.value_);
      return *this;
    }

    Implementation& constantArgument(std::int64_t value)
    {
      return constantArgument({module_, tileir_expr_int(module_, value)});
    }

    Implementation& constantArgument(const std::string& value)
    {
      return constantArgument({module_, tileir_expr_string(module_, value.c_str())});
    }

    Implementation& argument(const std::string& name, Type type)
    {
      return argument(name, type, Access::InOut);
    }

    Implementation& argument(const std::string& name, Type type, Access access)
    {
      requireSameModule(type.module_);
      tileir_impl_add_arg_with_access(value_, name.c_str(), type.value_, static_cast<TileIRAccess>(access));
      return *this;
    }

    Implementation& scratch(Expression size, Expression alignment)
    {
      requireSameModule(size.module_);
      requireSameModule(alignment.module_);
      tileir_impl_set_scratch_smem(value_, size.value_, alignment.value_);
      return *this;
    }

    Implementation& scratch(std::int64_t size, std::int64_t alignment)
    {
      return scratch({module_, tileir_expr_int(module_, size)}, {module_, tileir_expr_int(module_, alignment)});
    }

    Implementation& scratch(Expression size, std::int64_t alignment)
    {
      return scratch(size, {module_, tileir_expr_int(module_, alignment)});
    }

    Implementation& scratch(std::int64_t size, Expression alignment)
    {
      return scratch({module_, tileir_expr_int(module_, size)}, alignment);
    }

    Implementation& providerScore(std::int64_t score)
    {
      tileir_impl_set_provider_score(value_, score);
      return *this;
    }

    Implementation& architecture(const std::string& target)
    {
      tileir_impl_add_arch(value_, target.c_str());
      return *this;
    }

    Implementation& frontendABI(const std::string& tileType, const std::string& frontendType)
    {
      tileir_impl_add_frontend_abi(value_, tileType.c_str(), frontendType.c_str());
      return *this;
    }

  private:
    TileIRModule module_;
    TileIRImplBuilder value_;

    Implementation(TileIRModule module, TileIRImplBuilder value)
        : module_(module)
        , value_(value)
    {}

    void requireSameModule(TileIRModule module) const
    {
      if (module_ != module)
      {
        throw std::invalid_argument("catalog values must come from the same builder");
      }
    }

    friend class ImplCatalogBuilder;
  };

  ImplCatalogBuilder()
      : module_(tileir_module_create())
  {
    if (!module_)
    {
      throw std::bad_alloc();
    }
  }

  ImplCatalogBuilder(const ImplCatalogBuilder&)            = delete;
  ImplCatalogBuilder& operator=(const ImplCatalogBuilder&) = delete;
  ImplCatalogBuilder(ImplCatalogBuilder&&)                 = delete;
  ImplCatalogBuilder& operator=(ImplCatalogBuilder&&)      = delete;

  ~ImplCatalogBuilder()
  {
    tileir_module_destroy(module_);
  }

  Expression integer(std::int64_t value) const
  {
    return expression(tileir_expr_int(module_, value));
  }

  Expression string(const std::string& value) const
  {
    return expression(tileir_expr_string(module_, value.c_str()));
  }

  Expression variable(const std::string& name, std::uint32_t index) const
  {
    return expression(tileir_expr_var(module_, name.c_str(), index));
  }

  Expression type(const std::string& name) const
  {
    return expression(tileir_expr_type(module_, name.c_str()));
  }

  Expression pointerType(Expression pointee) const
  {
    requireSameModule(pointee.module_);
    return expression(tileir_expr_pointer_type(module_, pointee.value_));
  }

  Expression integerType(unsigned bits) const
  {
    if (bits != 1 && bits != 8 && bits != 16 && bits != 32 && bits != 64)
    {
      throw std::invalid_argument("unsupported integer type width");
    }
    return type("i" + std::to_string(bits));
  }

  Expression floatType(unsigned bits) const
  {
    if (bits != 16 && bits != 32 && bits != 64)
    {
      throw std::invalid_argument("unsupported floating-point type width");
    }
    return type("f" + std::to_string(bits));
  }

  Expression builtin(const std::string& name, const std::string& typeName) const
  {
    return expression(tileir_expr_builtin(module_, name.c_str(), typeName.c_str()));
  }

  Expression contextNumThreads() const
  {
    return expression(tileir_expr_context_num_threads(module_));
  }

  Expression contextWarpSize() const
  {
    return expression(tileir_expr_context_warp_size(module_));
  }

  Expression tuple(std::initializer_list<ExpressionArg> elements) const
  {
    std::vector<TileIRExpr> raw;
    raw.reserve(elements.size());
    for (const ExpressionArg& element : elements)
    {
      if (element.isInteger_)
      {
        raw.push_back(tileir_expr_int(module_, element.integerValue_));
      }
      else
      {
        requireSameModule(element.module_);
        raw.push_back(element.value_);
      }
    }
    return expression(tileir_expr_tuple(module_, raw.data(), raw.size()));
  }

  Expression tuple(std::initializer_list<std::int64_t> elements) const
  {
    std::vector<TileIRExpr> raw;
    raw.reserve(elements.size());
    for (std::int64_t element : elements)
    {
      raw.push_back(tileir_expr_int(module_, element));
    }
    return expression(tileir_expr_tuple(module_, raw.data(), raw.size()));
  }

  Expression floorDiv(Expression lhs, Expression rhs) const
  {
    requireSameModule(lhs.module_);
    requireSameModule(rhs.module_);
    return expression(tileir_expr_floordiv(module_, lhs.value_, rhs.value_));
  }

  Expression ceilDiv(Expression lhs, Expression rhs) const
  {
    requireSameModule(lhs.module_);
    requireSameModule(rhs.module_);
    return expression(tileir_expr_ceildiv(module_, lhs.value_, rhs.value_));
  }

  Layout layout(Expression shape, Expression stride) const
  {
    requireSameModule(shape.module_);
    requireSameModule(stride.module_);
    return {module_, tileir_layout(module_, shape.value_, stride.value_)};
  }

  Layout layout(std::initializer_list<std::int64_t> shape, std::initializer_list<std::int64_t> stride) const
  {
    return layout(tuple(shape), tuple(stride));
  }

  Layout layout(std::initializer_list<ExpressionArg> shape, std::initializer_list<ExpressionArg> stride) const
  {
    return layout(tuple(shape), tuple(stride));
  }

  Tile tile(Expression shape, Expression dtype) const
  {
    requireSameModule(shape.module_);
    requireSameModule(dtype.module_);
    return {module_, shape.value_, dtype.value_};
  }

  Tile tile(std::initializer_list<std::int64_t> shape, Expression dtype) const
  {
    return tile(tuple(shape), dtype);
  }

  Tile tile(std::initializer_list<ExpressionArg> shape, Expression dtype) const
  {
    return tile(tuple(shape), dtype);
  }

  Type fragment(Tile tile, MemorySpace memorySpace, Layout memoryLayout, Layout fragmentMap) const
  {
    return fragment(tile, memorySpace, memoryLayout, fragmentMap, 1);
  }

  Type
  fragment(Tile tile, MemorySpace memorySpace, Layout memoryLayout, Layout fragmentMap, ExpressionArg alignment) const
  {
    requireSameModule(tile.module_);
    requireSameModule(memoryLayout.module_);
    requireSameModule(fragmentMap.module_);
    const Expression alignmentExpr = expression(alignment);
    return {module_,
            tileir_type_fragment_with_alignment(
              module_,
              tile.shape_,
              tile.dtype_,
              static_cast<TileIRMemorySpace>(memorySpace),
              memoryLayout.value_,
              fragmentMap.value_,
              alignmentExpr.value_)};
  }

  Type
  fragment(Expression shape, Expression dtype, MemorySpace memorySpace, Layout memoryLayout, Layout fragmentMap) const
  {
    return fragment(tile(shape, dtype), memorySpace, memoryLayout, fragmentMap);
  }

  Type fragment(Expression shape,
                Expression dtype,
                MemorySpace memorySpace,
                Layout memoryLayout,
                Layout fragmentMap,
                ExpressionArg alignment) const
  {
    return fragment(tile(shape, dtype), memorySpace, memoryLayout, fragmentMap, alignment);
  }

  Type fragment(std::initializer_list<std::int64_t> shape,
                Expression dtype,
                MemorySpace memorySpace,
                Layout memoryLayout,
                Layout fragmentMap) const
  {
    return fragment(tuple(shape), dtype, memorySpace, memoryLayout, fragmentMap);
  }

  Type fragment(std::initializer_list<std::int64_t> shape,
                Expression dtype,
                MemorySpace memorySpace,
                Layout memoryLayout,
                Layout fragmentMap,
                ExpressionArg alignment) const
  {
    return fragment(tuple(shape), dtype, memorySpace, memoryLayout, fragmentMap, alignment);
  }

  Implementation
  implementation(const std::string& symbol, const std::string& declaration, Synchronization synchronization)
  {
    TileIRImplBuilder implementation = tileir_module_add_impl(module_, symbol.c_str(), declaration.c_str());
    tileir_impl_set_synchronization(implementation, static_cast<TileIRImplSynchronization>(synchronization));
    return Implementation{module_, implementation}.frontendABI("!llvm.ptr<3>", "!llvm.ptr");
  }

  Result<ImplCatalog> build() const
  {
    const void* data            = nullptr;
    std::size_t size            = 0;
    const TileIRLPResult result = tileir_module_serialize(module_, &data, &size);
    if (result == TILEIR_LP_ERROR_OUT_OF_MEMORY)
    {
      return OutOfMemoryError("could not serialize implementation catalog");
    }
    if (result != TILEIR_LP_SUCCESS)
    {
      return ProviderError("could not serialize implementation catalog");
    }
    return ImplCatalog::copy(data, size);
  }

private:
  TileIRModule module_;

  Expression expression(TileIRExpr value) const
  {
    return {module_, value};
  }

  Expression expression(ExpressionArg value) const
  {
    if (value.isInteger_)
    {
      return integer(value.integerValue_);
    }
    requireSameModule(value.module_);
    return expression(value.value_);
  }

  void requireSameModule(TileIRModule module) const
  {
    if (module_ != module)
    {
      throw std::invalid_argument("catalog values must come from the same builder");
    }
  }
};
} // namespace cutile::linkage_provider

#endif // SIMT_INTEROP_IMPL_CATALOG_BUILDER_H
