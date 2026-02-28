"""Zyra CLI — the command-line interface for the Zyra programming language.

Subcommands:
    zyra run <file>       Run a Zyra program
    zyra check <file>     Type-check without running
    zyra tokens <file>    Show the token stream
    zyra ast <file>       Dump the AST as JSON
    zyra repl             Interactive read-eval-print loop
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Optional

from zyra.src.ast_nodes import Module, UseImport
from zyra.src.ast_serializer import to_json
from zyra.src.error_handler import (
    ZyraError,
    format_error,
    format_error_list,
)
from zyra.src.interpreter import Interpreter, PanicError, _display
from zyra.src.lexer import Lexer
from zyra.src.module_loader import ModuleLoader
from zyra.src.parser import Parser
from zyra.src.semantic_analyzer import SemanticAnalyzer
from zyra.src.type_checker import TypeChecker

_VERSION = "0.1.0"


# ── Pipeline helpers ─────────────────────────────────────────────


def _lex(source: str, filename: str) -> list["Token"]:  # type: ignore[name-defined]
    """Tokenize source, propagating lex errors."""
    from zyra.src.token_types import Token  # noqa: F811

    tokens: list[Token] = Lexer(source, filename).tokenize()
    return tokens


def _parse(source: str, filename: str) -> Module:
    """Lex + parse source into a Module AST."""
    tokens = _lex(source, filename)
    return Parser(tokens, filename).parse()


def _load_deps(
    module: Module, base_dir: Path
) -> tuple[dict[str, Module], list[ZyraError]]:
    """Load all imported modules (non-std)."""
    loader = ModuleLoader(base_dir)
    modules = loader.load_all(module)
    return modules, loader.errors


def _check_pipeline(
    source: str, filename: str, base_dir: Path
) -> tuple[Module, dict[str, Module], list[ZyraError]]:
    """Run lex → parse → load deps → semantic → type-check.

    Returns the module, loaded deps, and all errors.
    """
    module = _parse(source, filename)
    modules, load_errors = _load_deps(module, base_dir)

    if load_errors:
        return module, modules, load_errors

    # Build available modules dict (exclude entry module).
    available: dict[str, Module] = {
        k: v for k, v in modules.items() if k != module.name
    }

    sem = SemanticAnalyzer()
    sem_errors = sem.analyze_with_modules(module, available)
    if sem_errors:
        return module, modules, sem_errors

    tc = TypeChecker()
    tc_errors = tc.check(module)
    return module, modules, tc_errors


# ── Subcommands ──────────────────────────────────────────────────


def cmd_run(args: argparse.Namespace) -> int:
    """Run a .zy file."""
    filepath = Path(args.file)
    if not filepath.exists():
        print(f"error: file not found: {filepath}", file=sys.stderr)
        return 1

    source = filepath.read_text(encoding="utf-8")
    base_dir = filepath.parent

    try:
        module, modules, errors = _check_pipeline(
            source, str(filepath), base_dir
        )
    except Exception as exc:
        if args.debug:
            traceback.print_exc()
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    if errors:
        print(format_error_list(errors), file=sys.stderr)
        return 1

    # Execute.
    interp = Interpreter()

    # Load non-std imported modules into the interpreter.
    for stmt in module.statements:
        if isinstance(stmt, UseImport):
            dep_name = ".".join(stmt.module_path)
            if not dep_name.startswith("std.") and dep_name in modules:
                dep_mod = modules[dep_name]
                if stmt.names:
                    pairs = [
                        (n.name, n.alias if n.alias else n.name)
                        for n in stmt.names
                    ]
                    interp.import_names(dep_name, pairs, dep_mod)
                else:
                    interp.load_module(dep_name, dep_mod)

    runtime_errors = interp.run(module)
    if runtime_errors:
        print(format_error_list(runtime_errors), file=sys.stderr)
        return 1

    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Type-check a .zy file without running it."""
    filepath = Path(args.file)
    if not filepath.exists():
        print(f"error: file not found: {filepath}", file=sys.stderr)
        return 1

    source = filepath.read_text(encoding="utf-8")
    base_dir = filepath.parent

    try:
        _module, _modules, errors = _check_pipeline(
            source, str(filepath), base_dir
        )
    except Exception as exc:
        if args.debug:
            traceback.print_exc()
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    if errors:
        print(format_error_list(errors), file=sys.stderr)
        return 1

    print("No errors found.")
    return 0


def cmd_tokens(args: argparse.Namespace) -> int:
    """Show the token stream for a .zy file."""
    filepath = Path(args.file)
    if not filepath.exists():
        print(f"error: file not found: {filepath}", file=sys.stderr)
        return 1

    source = filepath.read_text(encoding="utf-8")

    try:
        tokens = _lex(source, str(filepath))
    except Exception as exc:
        if args.debug:
            traceback.print_exc()
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    for tok in tokens:
        print(
            f"{tok.line:4d}:{tok.column:<4d}  {tok.type.name:<24s}  "
            f"{tok.value!r}"
        )
    return 0


def cmd_ast(args: argparse.Namespace) -> int:
    """Dump the AST as JSON for a .zy file."""
    filepath = Path(args.file)
    if not filepath.exists():
        print(f"error: file not found: {filepath}", file=sys.stderr)
        return 1

    source = filepath.read_text(encoding="utf-8")

    try:
        module = _parse(source, str(filepath))
    except Exception as exc:
        if args.debug:
            traceback.print_exc()
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    print(to_json(module))
    return 0


def cmd_repl(args: argparse.Namespace) -> int:
    """Start the interactive REPL."""
    print(f"Zyra {_VERSION} — interactive REPL")
    print('Type an expression or statement. Use Ctrl+D to exit.')
    print()

    interp = Interpreter()
    # Track persistent global state across REPL inputs.

    while True:
        try:
            line = input("zyra> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0

        line = line.strip()
        if not line:
            continue

        # Support multi-line input: if line ends with { or is incomplete.
        source = line
        if line.endswith("{"):
            while True:
                try:
                    cont = input("...   ")
                except (EOFError, KeyboardInterrupt):
                    print("\nBye!")
                    return 0
                source += "\n" + cont
                if cont.strip() == "}":
                    break

        # Try as expression first (wrap in println for display).
        result = _repl_eval(interp, source, args.debug)
        if result is not None:
            print(result)

    return 0  # pragma: no cover


def _repl_eval(
    interp: Interpreter, source: str, debug: bool
) -> Optional[str]:
    """Evaluate a REPL input and return the display string, or None."""
    # Try as a top-level statement first.
    try:
        tokens = Lexer(source, "<repl>").tokenize()
        module = Parser(tokens, "<repl>").parse()
    except Exception as exc:
        if debug:
            traceback.print_exc()
        else:
            print(f"error: {exc}", file=sys.stderr)
        return None

    # Run through interpreter.
    interp_copy = Interpreter(capture_output=True)
    # Copy global bindings from persistent interpreter.
    interp_copy._global = interp._global
    interp_copy._env = interp._global
    interp_copy._methods = interp._methods
    interp_copy._struct_defs = interp._struct_defs
    interp_copy._enum_defs = interp._enum_defs
    interp_copy._loaded_modules = interp._loaded_modules

    try:
        errors = interp_copy.run(module)
    except Exception as exc:
        if debug:
            traceback.print_exc()
        else:
            print(f"error: {exc}", file=sys.stderr)
        return None

    if errors:
        for e in errors:
            print(format_error(e), file=sys.stderr)
        return None

    # If there's captured output, show it.
    if interp_copy.output:
        for line in interp_copy.output:
            print(line)
        return None

    # For bare expressions, try to show the result.
    # If the module has a single ExpressionStmt, evaluate and display it.
    from zyra.src.ast_nodes import ExpressionStmt

    if (
        len(module.statements) == 1
        and isinstance(module.statements[0], ExpressionStmt)
    ):
        try:
            val = interp._eval(module.statements[0].expr)
            type_name = _runtime_type_name(val)
            return f"{_display(val)} : {type_name}"
        except Exception:
            pass

    return None


def _runtime_type_name(val: object) -> str:
    """Infer a display type name for a runtime value."""
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if val is None:
        return "unit"
    if isinstance(val, list):
        return "list"
    if isinstance(val, dict):
        return "map"
    if isinstance(val, tuple):
        return "tuple"
    if isinstance(val, set):
        return "set"
    return type(val).__name__


# ── Argument parsing ─────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="zyra",
        description="Zyra programming language — Say what you mean. Mean what you say.",
    )
    parser.add_argument(
        "--version", action="version", version=f"zyra {_VERSION}"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="show Python-level stack traces on error",
    )

    subs = parser.add_subparsers(dest="command")

    # zyra run <file>
    run_p = subs.add_parser("run", help="run a Zyra program")
    run_p.add_argument("file", help="path to a .zy file")

    # zyra check <file>
    check_p = subs.add_parser("check", help="type-check without running")
    check_p.add_argument("file", help="path to a .zy file")

    # zyra tokens <file>
    tok_p = subs.add_parser("tokens", help="show the token stream")
    tok_p.add_argument("file", help="path to a .zy file")

    # zyra ast <file>
    ast_p = subs.add_parser("ast", help="dump the AST as JSON")
    ast_p.add_argument("file", help="path to a .zy file")

    # zyra repl
    subs.add_parser("repl", help="start the interactive REPL")

    return parser


# ── Entry point ──────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    dispatch = {
        "run": cmd_run,
        "check": cmd_check,
        "tokens": cmd_tokens,
        "ast": cmd_ast,
        "repl": cmd_repl,
    }

    handler = dispatch.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    sys.exit(handler(args))


if __name__ == "__main__":
    main()
