// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ptx_catalog.h"
#include <clang/AST/ASTContext.h>
#include <clang/AST/Decl.h>
#include <clang/AST/DeclTemplate.h>
#include <clang/AST/Expr.h>
#include <clang/AST/Stmt.h>
#include <clang/ASTMatchers/ASTMatchers.h>
#include <clang/ASTMatchers/ASTMatchFinder.h>
#include <clang/Tooling/CommonOptionsParser.h>
#include <clang/Tooling/Tooling.h>
#include <common/type_traits.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Support/raw_ostream.h>

namespace clang::ptx_catalog
{
namespace
{
using namespace ast_matchers;

enum class OutputMode : std::uint8_t
{
  CHECK,
  OUTPUT,
};

class ParsedArgs
{
public:
  struct Options
  {
    llvm::cl::OptionCategory category{"CCCL ptx catalog generation options"};

    llvm::cl::opt<OutputMode> mode{
      "mode",
      llvm::cl::desc{"Set tool mode"},
      llvm::cl::values(
        clEnumValN(
          OutputMode::CHECK, "check", "Check the output against existing catalog and return nonzero if different"),
        clEnumValN(OutputMode::OUTPUT, "output", "Output the updated PTX catalog")),
      llvm::cl::cat{category}};
    llvm::cl::opt<std::string> output{
      "output",
      llvm::cl::ValueOptional,
      llvm::cl::init("-"),
      llvm::cl::desc{"File to emit catalog to if --mode=output (defaults to stdout). Passing this flag implies "
                     "--mode=output"},
      llvm::cl::cat{category},
      llvm::cl::callback([&](const std::string& value) {
        mode = OutputMode::OUTPUT;
        if (value.empty())
        {
          // Note, don't use = for assignment, as it calls this callback again
          output.setValue("-"); // NOLINT(bugprone-argument-comment)
        }
      })};
  };

  Options options;
  tooling::CommonOptionsParser parser;

  [[nodiscard]] static std::unique_ptr<ParsedArgs> create(int argc, const char* argv[])
  {
    // Can't use make_unique since the ctor is private
    return std::unique_ptr<ParsedArgs>{new ParsedArgs{argc, argv}};
  }

private:
  explicit ParsedArgs(int argc, const char* argv[])
      : parser{llvm::ExitOnError{}(tooling::CommonOptionsParser::create(argc, argv, options.category))}
  {}
};

class PtxCatalogCollector final : public MatchFinder::MatchCallback
{
  static constexpr StringRef ASM_BIND{""};
  static constexpr StringRef FUNCTION_BIND{"f"};

public:
  llvm::StringMap<llvm::StringSet<>> instruction_to_functions;

  [[nodiscard]] llvm::Error collect(tooling::CommonOptionsParser& parser)
  {
    // Unfortunately we need these heinous hacks to make clang-cuda work for the ptx parsing
    class CatalogSource final : public tooling::SourceFileCallbacks
    {
      class CatalogIncludes final : public PPCallbacks
      {
      public:
        bool FileNotFound(StringRef name) override
        {
          // clang-cuda force-includes this header in __clang_cuda_runtime_wrapper.h to get
          // dim3 definitions. Ignore the error if we can't find the file.
          return name == "curand_mtgp32_kernel.h";
        }
      };

    public:
      bool handleBeginSource(CompilerInstance& compiler) override
      {
        compiler.getPreprocessor().addPPCallbacks(std::make_unique<CatalogIncludes>());
        return true;
      }
    };

    auto tool = tooling::ClangTool{parser.getCompilations(), parser.getSourcePathList()};

    // Unfortunately we need to do some argument wrangling as libcu++ might be using nvcc as
    // the device compiler and so the command-line arguments are specific to it.
    tool.appendArgumentsAdjuster([](tooling::CommandLineArguments args, StringRef file) {
      args.erase(std::remove(args.begin(), args.end(), "-G"), args.end());

      const tooling::CommandLineArguments extra_args{
        // Need to parse -resource-dir from the compile_commands output for the file, otherwise clang
        // tooling cannot find builtin headers like stdarg.h
        "-resource-dir=" + GetResourcesPath(args.front()),
        "--cuda-device-only",
        "-nocudalib",
        "-nocudainc",
        "-include",
        "__clang_cuda_runtime_wrapper.h",
        "-Wno-unused-command-line-argument",
      };

      auto adj = tooling::getInsertArgumentAdjuster(extra_args, tooling::ArgumentInsertPosition::BEGIN);

      return adj(args, file);
    });

    auto finder = MatchFinder{};

    // Each asm statement needs its own match because a wrapper can select different opcodes with if constexpr.
    finder.addMatcher(
      namespaceDecl(
        hasName("::cuda::ptx"),
        forEachDescendant(
          functionDecl(isDefinition(), hasBody(stmt(forEachDescendant(asmStmt().bind(ASM_BIND))))).bind(FUNCTION_BIND))),
      this);

    auto source = CatalogSource{};

    auto fact = tooling::newFrontendActionFactory(&finder, &source);

    if (const auto status = tool.run(fact.get()); status != 0)
    {
      return llvm::createStringError(/*Fmt=*/"ClangTool failed with exit status %d", status);
    }

    return llvm::Error::success();
  }

  void run(const MatchFinder::MatchResult& result) override
  {
    const auto name  = result.Nodes.getNodeAs<FunctionDecl>(FUNCTION_BIND)->getName();
    const auto* stmt = result.Nodes.getNodeAs<GCCAsmStmt>(ASM_BIND);

    // For get_sreg_* wrappers, the register operand determines the wrapper name.
    if (name.starts_with("get_sreg_"))
    {
      return;
    }

    const auto assembly = llvm::cast<StringLiteral>(stmt->getAsmStringExpr())->getString();

    auto key = special_catalog_key_(assembly);

    if (!key)
    {
      key = find_wrapper_opcode_(assembly, name).str();
    }

    instruction_to_functions[*key].insert(name);
  }

private:
  // Use this for both wrapper collection and bare-asm lookup.
  [[nodiscard]] static std::optional<std::string> special_catalog_key_(StringRef assembly)
  {
    auto text = assembly.trim();

    text.consume_back(";");
    text = text.trim();

    if (text.consume_front(".pragma"))
    {
      text = text.trim();
      if (text.consume_front("\"") && text.consume_back("\"") && !text.contains('"'))
      {
        // Keep the pragma name so different pragmas have different keys.
        return (".pragma \"" + text + "\"").str();
      }
    }

    return std::nullopt;
  }

  // elect_sync gives us the family "elect". Its asm contains ".reg", "elect.sync", and "selp.b32".
  // Only "elect.sync" matches the family. Keep the full opcode as the catalog key.
  [[nodiscard]] static StringRef find_wrapper_opcode_(StringRef text, StringRef name)
  {
    const auto family = name.split('_').first;
    StringRef match;

    while (!(text = text.ltrim(" \t\r\n{}")).empty())
    {
      if (text.starts_with("//"))
      {
        text = text.split('\n').second;
        continue;
      }

      const auto [instruction, rest] = text.split(';');

      text = rest;

      if (const auto opcode = instruction.take_front(instruction.find_first_of(" \t\r\n"));
          opcode.split('.').first == family)
      {
        if (!match.empty() && match != opcode)
        {
          llvm::reportFatalUsageError(
            "cuda::ptx::" + name + ": ambiguous PTX opcodes '" + match + "' and '" + opcode + "'");
        }
        match = opcode;
      }
    }

    if (match.empty())
    {
      llvm::reportFatalUsageError("cuda::ptx::" + name + ": no PTX opcode matches family '" + family + "'");
    }

    return match;
  }
};

[[nodiscard]] llvm::Expected<llvm::StringMap<llvm::SmallVector<llvm::StringRef>>>
update_catalog(const std::unique_ptr<ParsedArgs>& args, const PtxCatalogCollector& discovered)
{
  llvm::StringMap<llvm::SmallVector<StringRef>> catalog;
  for (const auto& [instruction, functions] : discovered.instruction_to_functions)
  {
    auto names = llvm::to_vector(functions.keys());

    llvm::sort(names);
    catalog.try_emplace(instruction, std::move(names));
  }
  if (args->options.mode != OutputMode::CHECK)
  {
    return catalog;
  }

  bool changed              = false;
  const auto report_missing = [&](const auto& from, const auto& other, char sign) {
    for (const auto& [instruction, names] : from)
    {
      const auto known = other.lookup(instruction);
      for (const auto name : names)
      {
        if (!llvm::is_contained(known, name))
        {
          llvm::outs() << sign << ' ' << instruction << " -> cuda::ptx::" << name << '\n';
          changed = true;
        }
      }
    }
  };

  const auto& previous = tidy::cccl::PTX_TO_FUNC();

  report_missing(catalog, previous, '+');
  report_missing(previous, catalog, '-');

  if (changed)
  {
    return llvm::createStringError("PTX catalog needs regeneration");
  }
  return catalog;
}

[[nodiscard]] llvm::Error write_output(StringRef output, const llvm::StringMap<llvm::SmallVector<StringRef>>& catalog)
{
  return llvm::writeToOutput(output, [&](llvm::raw_ostream& stream) {
    stream << R"cpp(// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Generated by generate_ptx_catalog.cpp, do not edit.

#pragma once

#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringRef.h>

namespace clang::tidy::cccl
{
[[nodiscard]] inline const llvm::StringMap<llvm::SmallVector<llvm::StringRef>>& PTX_TO_FUNC()
{
  // clang-format off
  static const auto map = llvm::StringMap<llvm::SmallVector<llvm::StringRef>>{
)cpp";

    auto instructions = llvm::to_vector(catalog.keys());

    llvm::sort(instructions);
    for (const auto instruction : instructions)
    {
      stream << "    {\"";
      stream.write_escaped(instruction) << "\", {";
      llvm::interleaveComma(catalog.at(instruction), stream, [&](StringRef name) {
        stream << '"' << name << '"';
      });
      stream << "}},\n";
    }

    stream << R"cpp(  };
  // clang-format on
  return map;
}
} // namespace clang::tidy::cccl
)cpp";

    return llvm::Error::success();
  });
}
} // namespace
} // namespace clang::ptx_catalog

int main(int argc, const char* argv[])
{
  auto check      = llvm::ExitOnError{};
  const auto args = clang::ptx_catalog::ParsedArgs::create(argc, argv);
  auto discovered = clang::ptx_catalog::PtxCatalogCollector{};

  check(discovered.collect(args->parser));

  const auto catalog = check(update_catalog(args, discovered));

  if (args->options.mode == clang::ptx_catalog::OutputMode::OUTPUT)
  {
    check(clang::ptx_catalog::write_output(args->options.output, catalog));
  }
  return EXIT_SUCCESS;
}
