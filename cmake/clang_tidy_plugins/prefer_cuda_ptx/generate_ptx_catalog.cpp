// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <clang/AST/ASTContext.h>
#include <clang/AST/Decl.h>
#include <clang/AST/Stmt.h>
#include <clang/ASTMatchers/ASTMatchers.h>
#include <clang/ASTMatchers/ASTMatchFinder.h>
#include <clang/Tooling/CommonOptionsParser.h>
#include <clang/Tooling/Tooling.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Support/raw_ostream.h>
//
#include "ptx_asm.h"
#include "ptx_catalog.h"

namespace clang::tidy::cccl::ptx_catalog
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
  llvm::StringMap<llvm::StringSet<>> instruction_to_functions{PTX_TO_FUNC().size()};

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
      llvm::erase(args, /*V=*/"-G");

      const auto extra_args = tooling::CommandLineArguments{
        // Need to parse -resource-dir from the compile_commands output for the file, otherwise clang
        // tooling cannot find builtin headers like stdarg.h
        "-resource-dir=" + GetResourcesPath(args.front()),
        "--cuda-device-only",
        "-nocudalib",
        // We need to force clang to include its CTK wrapper header, because it doesn't do it
        // by default if it finds a CUDA install that is too new or too old.
        "-include",
        "__clang_cuda_runtime_wrapper.h",
        "-Wno-unused-command-line-argument",
        "-Wno-unknown-cuda-version",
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
    auto fact   = tooling::newFrontendActionFactory(&finder, &source);

    if (const auto status = tool.run(fact.get()); status != 0)
    {
      return llvm::createStringError(/*Fmt=*/"ClangTool failed with exit status %d", status);
    }

    return llvm::Error::success();
  }

  void run(const MatchFinder::MatchResult& result) override
  {
    const auto name        = result.Nodes.getNodeAs<FunctionDecl>(FUNCTION_BIND)->getName();
    const auto* const stmt = result.Nodes.getNodeAs<GCCAsmStmt>(ASM_BIND);

    // For get_sreg_* wrappers, the register operand determines the wrapper name.
    if (name.starts_with("get_sreg_"))
    {
      return;
    }

    // For elect_sync, keep elect.sync and skip the helper instruction selp.b32.
    const auto family = name.split('_').first;
    auto match        = std::string{};

    for_each_ptx_instruction(*stmt, [&](StringRef opcode) {
      if (!opcode.starts_with(".pragma ") && opcode.split('.').first != family)
      {
        return;
      }

      if (!match.empty() && match != opcode)
      {
        llvm::reportFatalUsageError(
          "cuda::ptx::" + name + ": ambiguous PTX opcodes '" + match + "' and '" + opcode + "'");
      }

      match = opcode.str();
    });

    if (match.empty())
    {
      llvm::reportFatalUsageError("cuda::ptx::" + name + ": no PTX opcode matches family '" + family + "'");
    }

    instruction_to_functions[match].insert(name);
  }
};

[[nodiscard]] bool report_missing(
  const llvm::StringMap<SmallVector<StringRef>>& from, const llvm::StringMap<SmallVector<StringRef>>& other, char sign)
{
  static const auto NOT_FOUND = SmallVector<StringRef>{};
  const auto lookup_inst      = [&](const auto& inst) -> const SmallVector<StringRef>& {
    if (const auto it = other.find(inst); it != other.end())
    {
      return it->second;
    }
    return NOT_FOUND;
  };
  bool changed = false;

  for (const auto& [instruction, names] : from)
  {
    auto&& known = lookup_inst(instruction);

    for (const auto name : names)
    {
      if (!llvm::is_contained(known, name))
      {
        llvm::outs() << sign << ' ' << instruction << " -> cuda::ptx::" << name << '\n';
        changed = true;
      }
    }
  }
  return changed;
}

[[nodiscard]] Expected<llvm::StringMap<SmallVector<StringRef>>>
update_catalog(const std::unique_ptr<ParsedArgs>& args, const llvm::StringMap<llvm::StringSet<>>& discovered)
{
  llvm::StringMap<SmallVector<StringRef>> catalog{discovered.size()};

  for (const auto& [instruction, functions] : discovered)
  {
    auto names = llvm::to_vector(functions.keys());

    llvm::sort(names);
    catalog.try_emplace(instruction, std::move(names));
  }

  if (args->options.mode == OutputMode::CHECK)
  {
    const auto& previous = PTX_TO_FUNC();
    const auto added     = report_missing(catalog, previous, /*sign=*/'+');
    const auto removed   = report_missing(previous, catalog, /*sign=*/'-');

    if (added || removed)
    {
      return llvm::createStringError("PTX catalog needs regeneration");
    }
  }
  return catalog;
}

[[nodiscard]] llvm::Error write_output(StringRef output, const llvm::StringMap<SmallVector<StringRef>>& catalog)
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
} // namespace clang::tidy::cccl::ptx_catalog

int main(int argc, const char* argv[])
{
  using namespace clang::tidy::cccl::ptx_catalog;

  auto check      = llvm::ExitOnError{};
  const auto args = ParsedArgs::create(argc, argv);
  auto discovered = PtxCatalogCollector{};

  check(discovered.collect(args->parser));

  const auto catalog = check(update_catalog(args, discovered.instruction_to_functions));

  if (args->options.mode == OutputMode::OUTPUT)
  {
    check(write_output(args->options.output, catalog));
  }
  return EXIT_SUCCESS;
}
