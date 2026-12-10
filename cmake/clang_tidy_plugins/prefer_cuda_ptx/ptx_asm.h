// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <clang/AST/Expr.h>
#include <clang/AST/Stmt.h>
#include <llvm/ADT/STLFunctionalExtras.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/ADT/Twine.h>

namespace clang::tidy::cccl
{
[[nodiscard]] inline StringRef next_ptx_token(StringRef& text)
{
  while (!(text = text.ltrim()).empty())
  {
    if (text.consume_front("//"))
    {
      text = text.split('\n').second;
      continue;
    }
    if (text.consume_front("/*"))
    {
      text = text.split("*/").second;
      continue;
    }

    auto size = text.find_first_of(" \t\r\n\f\v;{}/\"");

    if (text.front() == '"')
    {
      // A semicolon or comment marker inside a pragma string is part of its name.
      size = 1;
      while (size < text.size())
      {
        const auto ch = text[size++];

        if (ch == '"')
        {
          break;
        }

        if (ch == '\\' && size < text.size())
        {
          ++size;
        }
      }
    }

    const auto token = text.take_front(size == 0 ? 1 : size);

    text = text.drop_front(token.size());
    return token;
  }
  return {};
}

inline void for_each_ptx_instruction(const GCCAsmStmt& stmt, llvm::function_ref<void(StringRef)> visit)
{
  const auto* const literal = dyn_cast<StringLiteral>(stmt.getAsmStringExpr());

  if (!literal)
  {
    return;
  }

  auto text     = literal->getString();
  bool at_start = true;

  for (auto token = next_ptx_token(text); !token.empty(); token = next_ptx_token(text))
  {
    if (token == ";")
    {
      at_start = true;
      continue;
    }

    if (!at_start || token == "{" || token == "}" || token.ends_with(':') || token.starts_with('@'))
    {
      continue;
    }

    at_start = false;
    if (token == ".pragma")
    {
      if (const auto name = next_ptx_token(text); name.starts_with('"') && name.ends_with('"'))
      {
        visit((".pragma " + name).str());
      }
    }
    else if (!token.starts_with('.'))
    {
      visit(token);
    }
  }
}
} // namespace clang::tidy::cccl
