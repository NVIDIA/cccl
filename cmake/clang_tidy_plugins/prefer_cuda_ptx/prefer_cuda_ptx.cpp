// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <optional>

#include "ptx_asm.h"
#include "ptx_catalog.h"
#include <clang-tidy/ClangTidyCheck.h>
#include <clang-tidy/ClangTidyModule.h>
#include <clang/ASTMatchers/ASTMatchers.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/ADT/StringRef.h>

namespace clang::tidy::cccl
{
namespace
{
using namespace ast_matchers; // NOLINT(google-build-using-namespace)

class PreferCudaPtxCheck final : public ClangTidyCheck
{
  static constexpr StringRef ASM_BIND{""};

public:
  using ClangTidyCheck::ClangTidyCheck;

  [[nodiscard]] std::optional<TraversalKind> getCheckTraversalKind() const override
  {
    return TK_IgnoreUnlessSpelledInSource;
  }

  void registerMatchers(MatchFinder* finder) override
  {
    const auto in_namespace_cuda_ptx = hasAncestor(namespaceDecl(hasName("::cuda::ptx")));

    finder->addMatcher(asmStmt(unless(in_namespace_cuda_ptx)).bind(ASM_BIND), this);
  }

  void check(const MatchFinder::MatchResult& result) override
  {
    const auto* const asm_stmt    = result.Nodes.getNodeAs<GCCAsmStmt>(ASM_BIND);
    const auto* const string_expr = asm_stmt->getAsmStringExpr();
    const auto& catalog           = PTX_TO_FUNC();

    for_each_ptx_instruction(*asm_stmt, [&](StringRef instruction) {
      if (const auto found = catalog.find(instruction); found != catalog.end())
      {
        diag(string_expr->getBeginLoc(), "Prefer cuda::ptx wrappers for '%0'. Note candidate(s): cuda::ptx::%1()")
          << instruction << llvm::join(found->second, "(), cuda::ptx::") << string_expr->getSourceRange();
      }
    });
  }
};

class PreferCudaPtxCheckModule final : public ClangTidyModule
{
public:
  static constexpr StringRef CHECK_NAME{"cccl-prefer-cuda-ptx"};

  void addCheckFactories(ClangTidyCheckFactories& check_factories) override
  {
    check_factories.registerCheck<PreferCudaPtxCheck>(CHECK_NAME);
  }
};

// NOLINTNEXTLINE(cert-err58-cpp, bugprone-throwing-static-initialization)
ClangTidyModuleRegistry::Add<PreferCudaPtxCheckModule> _{
  PreferCudaPtxCheckModule::CHECK_NAME,
  "Find all instances of bare ASM statements that can be replaced with cuda::ptx calls"};
} // namespace
} // namespace clang::tidy::cccl
