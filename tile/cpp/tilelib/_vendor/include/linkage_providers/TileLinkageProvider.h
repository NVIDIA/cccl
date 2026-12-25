// SPDX-License-Identifier: Apache-2.0

#ifndef SIMT_INTEROP_TILE_LINKAGE_PROVIDER_H
#define SIMT_INTEROP_TILE_LINKAGE_PROVIDER_H

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "tile_ir/linkage_provider/LinkageProviderAPI.h"

namespace cutile::linkage_provider
{
inline bool versionsEqual(TileIRLinkageProviderAPIVersion lhs, TileIRLinkageProviderAPIVersion rhs)
{
  return lhs.major == rhs.major && lhs.minor == rhs.minor && lhs.patch == rhs.patch;
}

inline TileIRStringView stringView(const std::string& value) noexcept
{
  if (value.empty())
  {
    return {nullptr, 0};
  }
  return {value.data(), value.size()};
}

class LPError
{
public:
  struct UnresolvedCall
  {
    std::size_t callIndex;
    std::string reason;
  };

  explicit LPError(TileIRLPResult code) noexcept
      : code_(normalize(code))
  {}

  static LPError provider(std::string message, std::string details = {})
  {
    return generic(TILEIR_LP_ERROR, std::move(message), std::move(details));
  }

  static LPError invalidArgument(std::string message, std::string details = {})
  {
    return generic(TILEIR_LP_ERROR_INVALID_ARGUMENT, std::move(message), std::move(details));
  }

  static LPError outOfMemory(std::string message = "out of memory")
  {
    return generic(TILEIR_LP_ERROR_OUT_OF_MEMORY, std::move(message));
  }

  static LPError notImplemented(std::string message, std::string details = {})
  {
    return generic(TILEIR_LP_ERROR_NOT_IMPLEMENTED, std::move(message), std::move(details));
  }

  static LPError generic(TileIRLPResult code, std::string message, std::string details = {})
  {
    LPError error(code);
    error.storage_                 = std::make_unique<ErrorStorage>();
    error.storage_->code           = error.code_;
    error.storage_->kind           = TILEIR_LP_ERROR_KIND_GENERIC;
    error.storage_->messageStorage = std::move(message);
    error.storage_->detailsStorage = std::move(details);
    error.storage_->message        = stringView(error.storage_->messageStorage);
    error.storage_->details        = stringView(error.storage_->detailsStorage);
    return error;
  }

  static LPError unresolved(std::string message, std::vector<UnresolvedCall> calls, std::string details = {})
  {
    if (calls.empty())
    {
      return generic(TILEIR_LP_ERROR, std::move(message), std::move(details));
    }

    LPError error(TILEIR_LP_ERROR_UNRESOLVED_CALLS);
    error.storage_         = std::make_unique<ErrorStorage>();
    ErrorStorage& storage  = *error.storage_;
    storage.code           = error.code_;
    storage.kind           = TILEIR_LP_ERROR_KIND_UNRESOLVED_CALLS;
    storage.messageStorage = std::move(message);
    storage.detailsStorage = std::move(details);
    storage.reasons.reserve(calls.size());
    storage.unresolved.resize(calls.size());
    for (UnresolvedCall& call : calls)
    {
      storage.reasons.push_back(std::move(call.reason));
    }
    for (std::size_t i = 0; i < calls.size(); ++i)
    {
      storage.unresolved[i].call_index = calls[i].callIndex;
      storage.unresolved[i].reason     = stringView(storage.reasons[i]);
    }
    storage.message                    = stringView(storage.messageStorage);
    storage.details                    = stringView(storage.detailsStorage);
    storage.unresolved_calls.calls     = storage.unresolved.data();
    storage.unresolved_calls.num_calls = storage.unresolved.size();
    return error;
  }

  LPError(const LPError&)                = delete;
  LPError& operator=(const LPError&)     = delete;
  LPError(LPError&&) noexcept            = default;
  LPError& operator=(LPError&&) noexcept = default;

  TileIRLPResult code() const noexcept
  {
    return code_;
  }

private:
  struct ErrorStorage final : TileIRLPError
  {
    ErrorStorage()
        : TileIRLPError{}
    {}

    std::string messageStorage;
    std::string detailsStorage;
    std::vector<std::string> reasons;
    std::vector<TileIRLPUnresolvedCall> unresolved;
  };

  TileIRLPResult code_;
  std::unique_ptr<ErrorStorage> storage_;

  static TileIRLPResult normalize(TileIRLPResult code) noexcept
  {
    return code == TILEIR_LP_SUCCESS ? TILEIR_LP_ERROR : code;
  }

  TileIRLPError* release() noexcept
  {
    return storage_.release();
  }

  static void freeReleased(TileIRLPError* error) noexcept
  {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast)
    delete static_cast<ErrorStorage*>(error);
  }

  template <typename Derived>
  friend class TileLinkageProvider;
};

class ProviderError final : public LPError
{
public:
  explicit ProviderError(std::string message, std::string details = {})
      : LPError(LPError::provider(std::move(message), std::move(details)))
  {}
};

class InvalidArgumentError final : public LPError
{
public:
  explicit InvalidArgumentError(std::string message, std::string details = {})
      : LPError(LPError::invalidArgument(std::move(message), std::move(details)))
  {}
};

class OutOfMemoryError final : public LPError
{
public:
  explicit OutOfMemoryError(std::string message = "out of memory")
      : LPError(LPError::outOfMemory(std::move(message)))
  {}
};

class NotImplementedError final : public LPError
{
public:
  explicit NotImplementedError(std::string message, std::string details = {})
      : LPError(LPError::notImplemented(std::move(message), std::move(details)))
  {}
};

class UnresolvedCallsError final : public LPError
{
public:
  explicit UnresolvedCallsError(std::string message, std::vector<UnresolvedCall> calls, std::string details = {})
      : LPError(LPError::unresolved(std::move(message), std::move(calls), std::move(details)))
  {}

  explicit UnresolvedCallsError(
    std::string message, std::initializer_list<UnresolvedCall> calls, std::string details = {})
      : UnresolvedCallsError(std::move(message), std::vector<UnresolvedCall>(calls), std::move(details))
  {}

  explicit UnresolvedCallsError(
    std::string message, std::vector<std::pair<std::size_t, std::string>> calls, std::string details = {})
      : UnresolvedCallsError(std::move(message), convert(std::move(calls)), std::move(details))
  {}

private:
  static std::vector<UnresolvedCall> convert(std::vector<std::pair<std::size_t, std::string>> calls)
  {
    std::vector<UnresolvedCall> result;
    result.reserve(calls.size());
    for (auto& call : calls)
    {
      result.push_back({call.first, std::move(call.second)});
    }
    return result;
  }
};

template <typename T>
class Result
{
public:
  Result(T value)
      : value_(std::in_place_index<0>, std::move(value))
  {}
  Result(LPError error)
      : value_(std::in_place_index<1>, std::move(error))
  {}

  Result(const Result&)                = delete;
  Result& operator=(const Result&)     = delete;
  Result(Result&&) noexcept            = default;
  Result& operator=(Result&&) noexcept = default;

  bool hasValue() const noexcept
  {
    return value_.index() == 0;
  }
  explicit operator bool() const noexcept
  {
    return hasValue();
  }

  T takeValue()
  {
    return std::move(std::get<0>(value_));
  }
  LPError takeError()
  {
    return std::move(std::get<1>(value_));
  }

private:
  std::variant<T, LPError> value_;
};

template <>
class Result<void> : public Result<std::monostate>
{
public:
  using Result<std::monostate>::Result;

  Result()
      : Result<std::monostate>(std::monostate{})
  {}
};

class ImplCatalog
{
public:
  struct Released
  {
    const void* data;
    std::size_t size;
  };

  static ImplCatalog copy(const void* data, std::size_t size)
  {
    if (size == 0)
    {
      return {};
    }
    if (!data)
    {
      throw std::invalid_argument("non-empty catalog has null data");
    }
    ImplCatalog catalog;
    catalog.data_ = std::make_unique<char[]>(size);
    std::memcpy(catalog.data_.get(), data, size);
    catalog.size_ = size;
    return catalog;
  }

private:
  std::unique_ptr<char[]> data_;
  std::size_t size_ = 0;

  Released release() noexcept
  {
    return {data_.release(), std::exchange(size_, 0)};
  }

  static void freeReleased(const void* data) noexcept
  {
    delete[] static_cast<const char*>(data);
  }

  template <typename Derived>
  friend class TileLinkageProvider;
};

class ForeignModule
{
public:
  template <typename Module>
  static ForeignModule owning(std::unique_ptr<Module> module)
  {
    static_assert(std::is_base_of_v<TileIRForeignModule, Module> && std::is_nothrow_destructible_v<Module>);
    if (!module)
    {
      throw std::invalid_argument("a foreign module needs storage and a deleter");
    }
    ForeignModule result;
    result.header_ = std::make_unique<ObjectHeader>(*module, module.get(), [](void* owned) noexcept {
      delete static_cast<Module*>(owned);
    });
    module.release();
    return result;
  }

private:
  struct ObjectHeader
  {
    using Deleter = void (*)(void*) noexcept;

    ObjectHeader(TileIRForeignModule module, void* owned, Deleter deleter) noexcept
        : module(module)
        , owned(owned)
        , deleter(deleter)
    {}

    ~ObjectHeader()
    {
      deleter(owned);
    }

    TileIRForeignModule module;
    void* owned;
    Deleter deleter;
  };

  std::unique_ptr<ObjectHeader> header_;

  TileIRForeignModule* release() noexcept
  {
    return header_ ? &header_.release()->module : nullptr;
  }

  static void freeReleased(TileIRForeignModule* module) noexcept
  {
    static_assert(std::is_standard_layout_v<ObjectHeader> && offsetof(ObjectHeader, module) == 0);
    delete reinterpret_cast<ObjectHeader*>(module);
  }

  template <typename Derived>
  friend class TileLinkageProvider;
};

class ForeignModuleBuilder
{
public:
  explicit ForeignModuleBuilder(std::size_t expectedCalls)
      : calls_(expectedCalls)
  {}

  ForeignModuleBuilder(const ForeignModuleBuilder&)                = delete;
  ForeignModuleBuilder& operator=(const ForeignModuleBuilder&)     = delete;
  ForeignModuleBuilder(ForeignModuleBuilder&&) noexcept            = default;
  ForeignModuleBuilder& operator=(ForeignModuleBuilder&&) noexcept = default;

  void addCodeBuffer(
    std::string name, TileIROutputType outputType, std::vector<char> payload, std::vector<std::string> exportedSymbols)
  {
    validateCodeBuffer(name, payload.data(), payload.size(), exportedSymbols);
    buffers_.emplace_back(std::move(name), outputType, std::move(payload), std::move(exportedSymbols));
  }

  void addBorrowedCodeBuffer(
    std::string name,
    TileIROutputType outputType,
    const void* payload,
    std::size_t payloadSize,
    std::vector<std::string> exportedSymbols)
  {
    validateCodeBuffer(name, payload, payloadSize, exportedSymbols);
    buffers_.emplace_back(std::move(name), outputType, payload, payloadSize, std::move(exportedSymbols));
  }

  void mapCall(std::size_t callIndex, std::string symbol)
  {
    if (callIndex >= calls_.size())
    {
      throw std::out_of_range("resolved call index is out of range");
    }
    if (symbol.empty())
    {
      throw std::invalid_argument("resolved call symbol must not be empty");
    }
    if (calls_[callIndex].mapped)
    {
      throw std::invalid_argument("resolved call is already mapped");
    }
    calls_[callIndex] = CallSpec{std::move(symbol), true};
  }

  ForeignModule build()
  {
    std::unordered_set<std::string> exported;
    for (const BufferSpec& buffer : buffers_)
    {
      for (const std::string& symbol : buffer.exportedSymbols)
      {
        if (!exported.insert(symbol).second)
        {
          throw std::invalid_argument("a code-buffer symbol may only be exported once");
        }
      }
    }
    for (const CallSpec& call : calls_)
    {
      if (!call.mapped)
      {
        throw std::invalid_argument("every resolved call must be mapped");
      }
      if (exported.count(call.symbol) == 0)
      {
        throw std::invalid_argument("a resolved call must map to an exported symbol");
      }
    }

    auto module     = std::make_unique<ModuleStorage>();
    module->buffers = std::move(buffers_);
    module->calls   = std::move(calls_);
    module->codeBuffers.resize(module->buffers.size());
    module->callSymbols.resize(module->calls.size());

    for (std::size_t i = 0; i < module->buffers.size(); ++i)
    {
      BufferSpec& source = module->buffers[i];
      source.symbolViews.reserve(source.exportedSymbols.size());
      for (const std::string& symbol : source.exportedSymbols)
      {
        source.symbolViews.push_back(stringView(symbol));
      }

      TileIRCodeBuffer& target = module->codeBuffers[i];
      target.data              = source.payloadData();
      target.size              = source.payloadSize();
      target.output_type       = source.outputType;
      target.symbols           = source.symbolViews.data();
      target.num_symbols       = source.symbolViews.size();
      target.name              = stringView(source.name);
    }
    for (std::size_t i = 0; i < module->calls.size(); ++i)
    {
      module->callSymbols[i].call_index = i;
      module->callSymbols[i].symbol     = stringView(module->calls[i].symbol);
    }

    module->code_buffers     = module->codeBuffers.data();
    module->num_code_buffers = module->codeBuffers.size();
    module->call_symbols     = module->callSymbols.data();
    module->num_call_symbols = module->callSymbols.size();
    return ForeignModule::owning(std::move(module));
  }

private:
  struct BufferSpec
  {
    BufferSpec(std::string name,
               TileIROutputType outputType,
               std::vector<char> payload,
               std::vector<std::string> exportedSymbols)
        : name(std::move(name))
        , outputType(outputType)
        , ownedPayload(std::move(payload))
        , borrowedPayload(nullptr)
        , exportedSymbols(std::move(exportedSymbols))
    {}

    BufferSpec(std::string name,
               TileIROutputType outputType,
               const void* payload,
               std::size_t payloadSize,
               std::vector<std::string> exportedSymbols)
        : name(std::move(name))
        , outputType(outputType)
        , borrowedPayload(payload)
        , exportedSymbols(std::move(exportedSymbols))
        , borrowedSize(payloadSize)
    {}

    std::string name;
    TileIROutputType outputType;
    std::vector<char> ownedPayload;
    const void* borrowedPayload;
    std::vector<std::string> exportedSymbols;
    std::vector<TileIRStringView> symbolViews;
    std::size_t borrowedSize = 0;

    const void* payloadData() const noexcept
    {
      return borrowedPayload ? borrowedPayload : ownedPayload.data();
    }

    std::size_t payloadSize() const noexcept
    {
      return borrowedPayload ? borrowedSize : ownedPayload.size();
    }
  };

  struct CallSpec
  {
    std::string symbol;
    bool mapped = false;
  };

  struct ModuleStorage final : TileIRForeignModule
  {
    ModuleStorage()
        : TileIRForeignModule{}
    {}

    std::vector<BufferSpec> buffers;
    std::vector<CallSpec> calls;
    std::vector<TileIRCodeBuffer> codeBuffers;
    std::vector<TileIRResolvedCallSymbol> callSymbols;
  };

  std::vector<BufferSpec> buffers_;
  std::vector<CallSpec> calls_;

  static void validateCodeBuffer(
    const std::string& name,
    const void* payload,
    std::size_t payloadSize,
    const std::vector<std::string>& exportedSymbols)
  {
    if (name.empty())
    {
      throw std::invalid_argument("code-buffer name must not be empty");
    }
    if (!payload && payloadSize != 0)
    {
      throw std::invalid_argument("code-buffer payload is null");
    }
    if (!exportedSymbols.empty() && payloadSize == 0)
    {
      throw std::invalid_argument("a code buffer that exports symbols needs a payload");
    }
    for (const std::string& symbol : exportedSymbols)
    {
      if (symbol.empty())
      {
        throw std::invalid_argument("exported symbol must not be empty");
      }
    }
  }
};

template <typename T>
struct ArrayView
{
  T* data          = nullptr;
  std::size_t size = 0;

  T* begin() const noexcept
  {
    return data;
  }
  T* end() const noexcept
  {
    return size == 0 ? data : data + size;
  }
  T& operator[](std::size_t index) const
  {
    return data[index];
  }
};

struct ProvideImplsRequest
{
  ArrayView<const TileIRLPCallsite> callsites;
  TileIRLPCompilationContext compilationContext{};
  ArrayView<const TileIRLPHint> hints;
};

struct FilterAndRankBatch
{
  TileIRLPCompilationContext compilationContext{};
  ArrayView<const TileIRLPFilterCandidate> candidates;
  ArrayView<TileIRLPRankResult> results;
};

struct ResolvedCallBatch
{
  const TileIRResolvedCall* calls;
  std::size_t size;

  const TileIRResolvedCall& operator[](std::size_t index) const
  {
    return calls[index];
  }
};

template <typename Derived>
class TileLinkageProvider
{
public:
  TileLinkageProvider(const TileLinkageProvider&)            = delete;
  TileLinkageProvider& operator=(const TileLinkageProvider&) = delete;
  TileLinkageProvider(TileLinkageProvider&&)                 = delete;
  TileLinkageProvider& operator=(TileLinkageProvider&&)      = delete;

  template <std::size_t NameSize, typename... Args>
  static TileIRLPResult
  create(TileIRLinkageProviderAPIVersion compilerVersion,
         TileIRLinkageProviderInstance* outInstance,
         const char (&providerName)[NameSize],
         Args&&... args)
  {
    static_assert(NameSize > 1, "a linkage provider name must not be empty");
    return createImpl(
      compilerVersion,
      outInstance,
      TileIRStringView{providerName, NameSize - 1},
      [] {
        return Result<void>();
      },
      std::forward<Args>(args)...);
  }

  template <std::size_t NameSize, typename DependencyCheck, typename... Args>
  static TileIRLPResult createWithDependencyCheck(
    TileIRLinkageProviderAPIVersion compilerVersion,
    TileIRLinkageProviderInstance* outInstance,
    const char (&providerName)[NameSize],
    DependencyCheck&& dependencyCheck,
    Args&&... args)
  {
    static_assert(NameSize > 1, "a linkage provider name must not be empty");
    return createImpl(
      compilerVersion,
      outInstance,
      TileIRStringView{providerName, NameSize - 1},
      std::forward<DependencyCheck>(dependencyCheck),
      std::forward<Args>(args)...);
  }

protected:
  TileLinkageProvider() noexcept
      : objectHeader_{this}
  {}
  ~TileLinkageProvider() = default;

  Result<void> filterAndRank(FilterAndRankBatch& batch)
  {
    for (std::size_t i = 0; i < batch.candidates.size; ++i)
    {
      batch.results[i].disposition = TILEIR_LP_RANK_SCORED;
      batch.results[i].score       = batch.candidates[i].baseline_score;
    }
    return {};
  }

private:
  struct ObjectHeader
  {
    TileLinkageProvider<Derived>* owner;
  };

  ObjectHeader objectHeader_;

  template <typename DependencyCheck, typename... Args>
  static TileIRLPResult createImpl(
    TileIRLinkageProviderAPIVersion compilerVersion,
    TileIRLinkageProviderInstance* outInstance,
    TileIRStringView providerName,
    DependencyCheck&& dependencyCheck,
    Args&&... args)
  {
    static_assert(std::is_base_of_v<TileLinkageProvider<Derived>, Derived>,
                  "Derived must inherit TileLinkageProvider<Derived>");
    using ProviderBase = TileLinkageProvider<Derived>;
    static_assert(std::is_standard_layout_v<ProviderBase>,
                  "the linkage-provider adapter base must remain standard-layout");
    static_assert(offsetof(ProviderBase, objectHeader_) == 0, "the C ABI object header must remain the first member");

    if (!outInstance)
    {
      return TILEIR_LP_ERROR_INVALID_ARGUMENT;
    }
    *outInstance = {};

    const TileIRLinkageProviderAPIVersion supported = TILEIR_LINKAGE_PROVIDER_API_VERSION;
    if (!versionsEqual(compilerVersion, supported))
    {
      return TILEIR_LP_ERROR_UNSUPPORTED_VERSION;
    }
    if (!providerName.data || providerName.len == 0)
    {
      return TILEIR_LP_ERROR_INVALID_ARGUMENT;
    }

    try
    {
      Result<void> dependencyResult = std::forward<DependencyCheck>(dependencyCheck)();
      if (!dependencyResult)
      {
        return dependencyResult.takeError().code();
      }
    }
    catch (const std::bad_alloc&)
    {
      return TILEIR_LP_ERROR_OUT_OF_MEMORY;
    }
    catch (...)
    {
      return TILEIR_LP_ERROR;
    }

    Derived* provider = nullptr;
    try
    {
      provider = new Derived(std::forward<Args>(args)...);
    }
    catch (const std::bad_alloc&)
    {
      return TILEIR_LP_ERROR_OUT_OF_MEMORY;
    }
    catch (...)
    {
      return TILEIR_LP_ERROR;
    }

    auto* base          = static_cast<TileLinkageProvider<Derived>*>(provider);
    outInstance->handle = reinterpret_cast<TileIRLinkageProviderHandle>(&base->objectHeader_);
    outInstance->vtable = vtable();
    outInstance->name   = providerName;
    return TILEIR_LP_SUCCESS;
  }

  static Derived* fromHandle(TileIRLinkageProviderHandle handle) noexcept
  {
    if (!handle)
    {
      return nullptr;
    }
    auto* header = reinterpret_cast<ObjectHeader*>(handle);
    return static_cast<Derived*>(header->owner);
  }

  static bool validView(TileIRStringView view) noexcept
  {
    return view.len == 0 || view.data != nullptr;
  }

  static TileIRLPResult
  exportError(Result<ImplCatalog> result, TileIRLPError** outError, const void** outData, std::size_t* outSize)
  {
    if (result)
    {
      ImplCatalog catalog                  = result.takeValue();
      const ImplCatalog::Released released = catalog.release();
      *outData                             = released.data;
      *outSize                             = released.size;
      return TILEIR_LP_SUCCESS;
    }
    LPError error             = result.takeError();
    const TileIRLPResult code = error.code();
    if (outError)
    {
      *outError = error.release();
    }
    return code;
  }

  static TileIRLPResult
  exportError(Result<ForeignModule> result, TileIRLPError** outError, TileIRForeignModule** outModule)
  {
    if (result)
    {
      ForeignModule module = result.takeValue();
      *outModule           = module.release();
      return TILEIR_LP_SUCCESS;
    }
    LPError error             = result.takeError();
    const TileIRLPResult code = error.code();
    if (outError)
    {
      *outError = error.release();
    }
    return code;
  }

  static TileIRLPResult exportError(Result<void> result, TileIRLPError** outError)
  {
    if (result)
    {
      return TILEIR_LP_SUCCESS;
    }
    LPError error             = result.takeError();
    const TileIRLPResult code = error.code();
    if (outError)
    {
      *outError = error.release();
    }
    return code;
  }

  static bool validCallsite(const TileIRLPCallsite& callsite) noexcept
  {
    if (!callsite.decl || !validView(callsite.decl->symbol) || (!callsite.arguments && callsite.num_arguments != 0)
        || (!callsite.results && callsite.num_results != 0)
        || (!callsite.const_arguments && callsite.num_const_arguments != 0)
        || (!callsite.decl->const_params && callsite.decl->num_const_params != 0)
        || (!callsite.decl->params && callsite.decl->num_params != 0)
        || (!callsite.decl->results && callsite.decl->num_results != 0)
        || (!callsite.decl->param_access && callsite.decl->num_param_access != 0))
    {
      return false;
    }
    return callsite.decl->num_params == callsite.num_arguments && callsite.decl->num_results == callsite.num_results
        && callsite.decl->num_param_access == callsite.num_arguments;
  }

  static bool validCompilationContext(const TileIRLPCompilationContext& context) noexcept
  {
    if (!validView(context.target_architecture) || (!context.context_values && context.num_context_values != 0))
    {
      return false;
    }
    for (std::size_t i = 0; i < context.num_context_values; ++i)
    {
      const TileIRLPContextValue& value = context.context_values[i];
      if (!validView(value.name)
          || (value.kind != TILEIR_LP_CONTEXT_VALUE_SYMBOLIC && value.kind != TILEIR_LP_CONTEXT_VALUE_I64))
      {
        return false;
      }
    }
    return true;
  }

  static TileIRLPResult
  providerException(TileIRLPError** outError, const char* message, const char* details = "") noexcept
  {
    if (outError)
    {
      try
      {
        *outError = LPError::provider(message, details).release();
      }
      catch (const std::bad_alloc&)
      {
        return TILEIR_LP_ERROR_OUT_OF_MEMORY;
      }
      catch (...)
      {
        return TILEIR_LP_ERROR;
      }
    }
    return TILEIR_LP_ERROR;
  }

  static TileIRLPResult provideImplsThunk(
    TileIRLinkageProviderHandle handle,
    const TileIRLPProvideImplsRequest* request,
    const void** outData,
    std::size_t* outSize,
    TileIRLPError** outError) noexcept
  {
    if (outData)
    {
      *outData = nullptr;
    }
    if (outSize)
    {
      *outSize = 0;
    }
    if (outError)
    {
      *outError = nullptr;
    }
    Derived* provider = fromHandle(handle);
    if (!provider || !request || !outData || !outSize || request->format_version != TILEIR_LP_REQUEST_FORMAT_VERSION
        || request->num_callsites == 0 || !request->callsites || (!request->hints && request->num_hints != 0)
        || !validCompilationContext(request->compilation_context))
    {
      return TILEIR_LP_ERROR_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0; i < request->num_callsites; ++i)
    {
      if (!validCallsite(request->callsites[i]))
      {
        return TILEIR_LP_ERROR_INVALID_ARGUMENT;
      }
    }
    for (std::size_t i = 0; i < request->num_hints; ++i)
    {
      if (!validView(request->hints[i].key) || !validView(request->hints[i].value))
      {
        return TILEIR_LP_ERROR_INVALID_ARGUMENT;
      }
    }
    try
    {
      return exportError(
        provider->provideImpls(ProvideImplsRequest{
          {request->callsites, request->num_callsites},
          request->compilation_context,
          {request->hints, request->num_hints}}),
        outError,
        outData,
        outSize);
    }
    catch (const std::bad_alloc&)
    {
      return TILEIR_LP_ERROR_OUT_OF_MEMORY;
    }
    catch (const std::exception& error)
    {
      return providerException(outError, "provider threw while producing implementations", error.what());
    }
    catch (...)
    {
      return providerException(outError, "provider threw while producing implementations");
    }
  }

  static TileIRLPResult filterAndRankThunk(
    TileIRLinkageProviderHandle handle,
    const TileIRLPFilterAndRankRequest* request,
    TileIRLPRankResult* outResults,
    std::size_t numResults,
    TileIRLPError** outError) noexcept
  {
    if (outError)
    {
      *outError = nullptr;
    }
    Derived* provider = fromHandle(handle);
    if (!provider || !request || request->format_version != TILEIR_LP_REQUEST_FORMAT_VERSION
        || !validCompilationContext(request->compilation_context) || numResults != request->num_candidates
        || (!request->candidates && request->num_candidates != 0) || (!outResults && numResults != 0))
    {
      return TILEIR_LP_ERROR_INVALID_ARGUMENT;
    }
    try
    {
      FilterAndRankBatch batch = {
        request->compilation_context,
        {request->candidates, request->num_candidates},
        {outResults, numResults},
      };
      return exportError(provider->filterAndRank(batch), outError);
    }
    catch (const std::bad_alloc&)
    {
      return TILEIR_LP_ERROR_OUT_OF_MEMORY;
    }
    catch (const std::exception& error)
    {
      return providerException(outError, "provider threw while filtering and ranking", error.what());
    }
    catch (...)
    {
      return providerException(outError, "provider threw while filtering and ranking");
    }
  }

  static TileIRLPResult instantiateThunk(
    TileIRLinkageProviderHandle handle,
    const TileIRResolvedCall* calls,
    std::size_t numCalls,
    TileIRForeignModule** outModule,
    TileIRLPError** outError) noexcept
  {
    if (outModule)
    {
      *outModule = nullptr;
    }
    if (outError)
    {
      *outError = nullptr;
    }
    Derived* provider = fromHandle(handle);
    if (!provider || !outModule || (!calls && numCalls != 0))
    {
      return TILEIR_LP_ERROR_INVALID_ARGUMENT;
    }
    try
    {
      return exportError(provider->instantiate(ResolvedCallBatch{calls, numCalls}), outError, outModule);
    }
    catch (const std::bad_alloc&)
    {
      return TILEIR_LP_ERROR_OUT_OF_MEMORY;
    }
    catch (const std::exception& error)
    {
      return providerException(outError, "provider threw while instantiating calls", error.what());
    }
    catch (...)
    {
      return providerException(outError, "provider threw while instantiating calls");
    }
  }

  static void freeImplsThunk(const void* data) noexcept
  {
    ImplCatalog::freeReleased(data);
  }

  static void freeModuleThunk(TileIRForeignModule* module) noexcept
  {
    ForeignModule::freeReleased(module);
  }

  static void freeErrorThunk(TileIRLPError* error) noexcept
  {
    LPError::freeReleased(error);
  }

  static void destroyThunk(TileIRLinkageProviderHandle handle) noexcept
  {
    static_assert(std::is_nothrow_destructible_v<Derived>);
    delete fromHandle(handle);
  }

  static TileIRLinkageProviderVTable vtable() noexcept
  {
    TileIRLinkageProviderVTable result{};
    result.api_version     = TILEIR_LINKAGE_PROVIDER_API_VERSION;
    result.provide_impls   = provideImplsThunk;
    result.filter_and_rank = filterAndRankThunk;
    result.instantiate     = instantiateThunk;
    result.free_impls      = freeImplsThunk;
    result.free_module     = freeModuleThunk;
    result.free_error      = freeErrorThunk;
    result.destroy         = destroyThunk;
    return result;
  }
};
} // namespace cutile::linkage_provider

#endif // SIMT_INTEROP_TILE_LINKAGE_PROVIDER_H
