"""Tests for the Zyra CLI (Phase 7).

Covers: all 5 subcommands (run, check, tokens, ast, repl),
--debug flag, error display format, end-to-end on all example programs.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ZYRA_CMD = [sys.executable, "-m", "zyra.main"]
EXAMPLES_DIR = Path(__file__).resolve().parent.parent.parent / "examples"


# ── Helpers ───────────────────────────────────────────────────────


def zyra(*args: str, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run the zyra CLI with given arguments."""
    return subprocess.run(
        [*ZYRA_CMD, *args],
        capture_output=True,
        text=True,
        input=input_text,
        timeout=30,
    )


# ── zyra run ─────────────────────────────────────────────────────


class TestCmdRun:
    """Tests for the 'zyra run' subcommand."""

    def test_run_hello_world(self) -> None:
        result = zyra("run", str(EXAMPLES_DIR / "01_hello_world.zy"))
        assert result.returncode == 0
        assert "Hello, Zyra!" in result.stdout
        assert "10 + 3 = 13" in result.stdout

    def test_run_fibonacci(self) -> None:
        result = zyra("run", str(EXAMPLES_DIR / "02_fibonacci.zy"))
        assert result.returncode == 0
        assert "fib(10) = 55" in result.stdout
        assert "All results match!" in result.stdout

    def test_run_generics_stack(self) -> None:
        result = zyra("run", str(EXAMPLES_DIR / "03_generics_stack.zy"))
        assert result.returncode == 0
        assert "size: 3" in result.stdout
        assert "peek: 30" in result.stdout

    def test_run_error_handling(self) -> None:
        result = zyra("run", str(EXAMPLES_DIR / "04_error_handling.zy"))
        assert result.returncode == 0
        assert "Created: Alice" in result.stdout
        assert "Error in name: name cannot be empty" in result.stdout

    def test_run_modules(self) -> None:
        result = zyra("run", str(EXAMPLES_DIR / "05_modules" / "main.zy"))
        assert result.returncode == 0
        assert "abs(-7) = 7" in result.stdout
        assert "gcd(12, 8) = 4" in result.stdout

    def test_run_file_not_found(self) -> None:
        result = zyra("run", "/nonexistent/file.zy")
        assert result.returncode == 1
        assert "not found" in result.stderr

    def test_run_with_runtime_error(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".zy", delete=False
        ) as f:
            f.write('fn main() { panic("oops") }')
            tmp = f.name

        result = zyra("run", tmp)
        assert result.returncode == 1
        Path(tmp).unlink()

    def test_run_exit_code_zero_on_success(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".zy", delete=False
        ) as f:
            f.write('fn main() { println("ok") }')
            tmp = f.name

        result = zyra("run", tmp)
        assert result.returncode == 0
        assert result.stdout.strip() == "ok"
        Path(tmp).unlink()


# ── zyra check ───────────────────────────────────────────────────


class TestCmdCheck:
    """Tests for the 'zyra check' subcommand."""

    def test_check_valid_file(self) -> None:
        result = zyra("check", str(EXAMPLES_DIR / "01_hello_world.zy"))
        assert result.returncode == 0
        assert "No errors found" in result.stdout

    def test_check_all_examples(self) -> None:
        for example in [
            "01_hello_world.zy",
            "02_fibonacci.zy",
            "03_generics_stack.zy",
            "04_error_handling.zy",
        ]:
            result = zyra("check", str(EXAMPLES_DIR / example))
            assert result.returncode == 0, f"Failed on {example}: {result.stderr}"

    def test_check_file_not_found(self) -> None:
        result = zyra("check", "/nonexistent/file.zy")
        assert result.returncode == 1

    def test_check_type_error(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".zy", delete=False
        ) as f:
            f.write('fn main() { let x: int = "hello" }')
            tmp = f.name

        result = zyra("check", tmp)
        assert result.returncode == 1
        assert "TypeError" in result.stderr or "E300" in result.stderr
        Path(tmp).unlink()


# ── zyra tokens ──────────────────────────────────────────────────


class TestCmdTokens:
    """Tests for the 'zyra tokens' subcommand."""

    def test_tokens_output(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".zy", delete=False
        ) as f:
            f.write("let x = 42\n")
            tmp = f.name

        result = zyra("tokens", tmp)
        assert result.returncode == 0
        assert "LET" in result.stdout
        assert "IDENTIFIER" in result.stdout
        assert "INT_LIT" in result.stdout
        assert "'42'" in result.stdout
        Path(tmp).unlink()

    def test_tokens_shows_all_tokens(self) -> None:
        result = zyra("tokens", str(EXAMPLES_DIR / "01_hello_world.zy"))
        assert result.returncode == 0
        assert "FN" in result.stdout
        assert "STRING_LIT" in result.stdout

    def test_tokens_file_not_found(self) -> None:
        result = zyra("tokens", "/nonexistent/file.zy")
        assert result.returncode == 1


# ── zyra ast ─────────────────────────────────────────────────────


class TestCmdAst:
    """Tests for the 'zyra ast' subcommand."""

    def test_ast_is_valid_json(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".zy", delete=False
        ) as f:
            f.write("let x = 42\n")
            tmp = f.name

        result = zyra("ast", tmp)
        assert result.returncode == 0
        data = json.loads(result.stdout)
        assert data["_type"] == "Module"
        Path(tmp).unlink()

    def test_ast_contains_nodes(self) -> None:
        result = zyra("ast", str(EXAMPLES_DIR / "01_hello_world.zy"))
        assert result.returncode == 0
        data = json.loads(result.stdout)
        assert "statements" in data
        assert len(data["statements"]) > 0

    def test_ast_file_not_found(self) -> None:
        result = zyra("ast", "/nonexistent/file.zy")
        assert result.returncode == 1


# ── zyra repl ────────────────────────────────────────────────────


class TestCmdRepl:
    """Tests for the 'zyra repl' subcommand."""

    def test_repl_simple_expression(self) -> None:
        result = zyra("repl", input_text="1 + 2\n")
        assert result.returncode == 0
        assert "3 : int" in result.stdout

    def test_repl_string_expression(self) -> None:
        result = zyra("repl", input_text='"hello"\n')
        assert result.returncode == 0
        assert "hello : str" in result.stdout

    def test_repl_bool_expression(self) -> None:
        result = zyra("repl", input_text="true and false\n")
        assert result.returncode == 0
        assert "false : bool" in result.stdout

    def test_repl_println(self) -> None:
        result = zyra("repl", input_text='println("hi")\n')
        assert result.returncode == 0
        assert "hi" in result.stdout

    def test_repl_exit_eof(self) -> None:
        result = zyra("repl", input_text="")
        assert result.returncode == 0
        assert "Bye!" in result.stdout


# ── Error display format ─────────────────────────────────────────


class TestErrorDisplay:
    """Tests for error display formatting."""

    def test_error_has_code(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".zy", delete=False
        ) as f:
            f.write('fn main() { let x: int = "hello" }')
            tmp = f.name

        result = zyra("check", tmp)
        assert result.returncode == 1
        # Error format: [CODE] Category — file:line:column
        assert "[E" in result.stderr
        assert "hint:" in result.stderr
        Path(tmp).unlink()

    def test_error_shows_summary(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".zy", delete=False
        ) as f:
            f.write('fn main() { let x: int = "hello" }')
            tmp = f.name

        result = zyra("check", tmp)
        assert "Found" in result.stderr
        assert "error" in result.stderr
        Path(tmp).unlink()


# ── Debug flag ───────────────────────────────────────────────────


class TestDebugFlag:
    """Tests for the --debug flag."""

    def test_debug_flag_accepted(self) -> None:
        result = zyra("--debug", "run", str(EXAMPLES_DIR / "01_hello_world.zy"))
        assert result.returncode == 0

    def test_version_flag(self) -> None:
        result = zyra("--version")
        assert result.returncode == 0
        assert "0.1.0" in result.stdout

    def test_no_command_shows_help(self) -> None:
        result = zyra()
        assert result.returncode == 0
        assert "usage" in result.stdout.lower() or "zyra" in result.stdout.lower()


# ── End-to-end with stdlib ───────────────────────────────────────


class TestEndToEnd:
    """End-to-end tests combining CLI with stdlib."""

    def test_run_with_stdlib_import(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".zy", delete=False
        ) as f:
            f.write(
                'use std.math\n'
                'fn main() {\n'
                '  println(math.abs(-42))\n'
                '  println(math.sqrt(16.0))\n'
                '}\n'
            )
            tmp = f.name

        result = zyra("run", tmp)
        assert result.returncode == 0
        assert "42" in result.stdout
        assert "4.0" in result.stdout
        Path(tmp).unlink()

    def test_run_with_named_imports(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".zy", delete=False
        ) as f:
            f.write(
                'use std.string.{to_upper, trim}\n'
                'fn main() {\n'
                '  println(to_upper(trim("  hello  ")))\n'
                '}\n'
            )
            tmp = f.name

        result = zyra("run", tmp)
        assert result.returncode == 0
        assert "HELLO" in result.stdout
        Path(tmp).unlink()

    def test_run_with_list_operations(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".zy", delete=False
        ) as f:
            f.write(
                'use std.list\n'
                'fn main() {\n'
                '  let nums = [3, 1, 4, 1, 5]\n'
                '  println(list.sort(nums))\n'
                '}\n'
            )
            tmp = f.name

        result = zyra("run", tmp)
        assert result.returncode == 0
        assert "[1, 1, 3, 4, 5]" in result.stdout
        Path(tmp).unlink()
