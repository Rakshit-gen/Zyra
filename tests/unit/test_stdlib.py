"""Tests for the Zyra standard library (Phase 6).

Covers: all five stdlib modules (math, string, io, list, map),
intrinsic function bindings, qualified access (``std.X.fn``),
named imports (``use std.X.{fn}``), and edge cases.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from zyra.src.ast_nodes import Module
from zyra.src.error_handler import ZyraError
from zyra.src.interpreter import Interpreter
from zyra.src.lexer import Lexer
from zyra.src.parser import Parser


# ── Helpers ───────────────────────────────────────────────────────


def parse(source: str, filename: str = "<test>") -> Module:
    """Lex and parse a source string."""
    tokens = Lexer(source, filename).tokenize()
    return Parser(tokens, filename).parse()


def run(source: str) -> list[str]:
    """Parse, run, and return captured output lines."""
    module = parse(source)
    interp = Interpreter(capture_output=True)
    errors = interp.run(module)
    assert errors == [], f"Runtime errors: {[e.message for e in errors]}"
    return interp.output


def run_errors(source: str) -> list[ZyraError]:
    """Parse, run, and return runtime errors."""
    module = parse(source)
    interp = Interpreter(capture_output=True)
    return interp.run(module)


# ── std.math ──────────────────────────────────────────────────────


class TestStdMath:
    """Tests for the std.math module."""

    def test_sqrt(self) -> None:
        out = run('use std.math\nfn main() { println(math.sqrt(25.0)) }')
        assert out == ["5.0"]

    def test_sqrt_non_perfect(self) -> None:
        out = run('use std.math\nfn main() { println(math.sqrt(2.0)) }')
        assert out[0].startswith("1.414")

    def test_floor(self) -> None:
        out = run('use std.math\nfn main() { println(math.floor(3.7)) }')
        assert out == ["3"]

    def test_floor_negative(self) -> None:
        out = run('use std.math\nfn main() { println(math.floor(-1.2)) }')
        assert out == ["-2"]

    def test_ceil(self) -> None:
        out = run('use std.math\nfn main() { println(math.ceil(3.2)) }')
        assert out == ["4"]

    def test_ceil_negative(self) -> None:
        out = run('use std.math\nfn main() { println(math.ceil(-1.8)) }')
        assert out == ["-1"]

    def test_pow(self) -> None:
        out = run('use std.math\nfn main() { println(math.pow(2.0, 10.0)) }')
        assert out == ["1024.0"]

    def test_abs(self) -> None:
        out = run('use std.math\nfn main() { println(math.abs(-42)) }')
        assert out == ["42"]

    def test_abs_positive(self) -> None:
        out = run('use std.math\nfn main() { println(math.abs(7)) }')
        assert out == ["7"]

    def test_min(self) -> None:
        out = run('use std.math\nfn main() { println(math.min(3, 8)) }')
        assert out == ["3"]

    def test_max(self) -> None:
        out = run('use std.math\nfn main() { println(math.max(3, 8)) }')
        assert out == ["8"]

    def test_named_import(self) -> None:
        out = run(
            'use std.math.{sqrt, abs}\n'
            'fn main() {\n'
            '  println(sqrt(9.0))\n'
            '  println(abs(-5))\n'
            '}'
        )
        assert out == ["3.0", "5"]

    def test_multiple_functions(self) -> None:
        out = run(
            'use std.math\n'
            'fn main() {\n'
            '  println(math.min(math.abs(-10), math.max(3, 5)))\n'
            '}'
        )
        assert out == ["5"]


# ── std.string ────────────────────────────────────────────────────


class TestStdString:
    """Tests for the std.string module."""

    def test_to_upper(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() { println(string.to_upper("hello")) }'
        )
        assert out == ["HELLO"]

    def test_to_lower(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() { println(string.to_lower("WORLD")) }'
        )
        assert out == ["world"]

    def test_replace(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() { println(string.replace("hello world", "world", "zyra")) }'
        )
        assert out == ["hello zyra"]

    def test_split(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() { println(string.split("a,b,c", ",")) }'
        )
        assert out == ["[a, b, c]"]

    def test_join(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() { println(string.join(["a", "b", "c"], "-")) }'
        )
        assert out == ["a-b-c"]

    def test_trim(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() { println(string.trim("  hello  ")) }'
        )
        assert out == ["hello"]

    def test_starts_with(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() {\n'
            '  println(string.starts_with("hello world", "hello"))\n'
            '  println(string.starts_with("hello world", "world"))\n'
            '}'
        )
        assert out == ["true", "false"]

    def test_ends_with(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() {\n'
            '  println(string.ends_with("hello world", "world"))\n'
            '  println(string.ends_with("hello world", "hello"))\n'
            '}'
        )
        assert out == ["true", "false"]

    def test_char_at(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() { println(string.char_at("hello", 1)) }'
        )
        assert out == ["e"]

    def test_char_at_out_of_bounds(self) -> None:
        errs = run_errors(
            'use std.string\n'
            'fn main() { string.char_at("hi", 10) }'
        )
        assert len(errs) == 1
        assert "out of bounds" in errs[0].message

    def test_named_import(self) -> None:
        out = run(
            'use std.string.{to_upper, trim}\n'
            'fn main() { println(to_upper(trim("  yo  "))) }'
        )
        assert out == ["YO"]

    def test_replace_multiple(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() { println(string.replace("aaa", "a", "bb")) }'
        )
        assert out == ["bbbbbb"]


# ── std.io ────────────────────────────────────────────────────────


class TestStdIO:
    """Tests for the std.io module."""

    def test_read_file_success(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                         delete=False) as f:
            f.write("file content here")
            tmp_path = f.name

        out = run(
            'use std.io\n'
            'fn main() {\n'
            f'  let result = io.read_file("{tmp_path}")\n'
            '  match result {\n'
            '    Ok(content) => println(content)\n'
            '    Err(e) => println(e)\n'
            '  }\n'
            '}'
        )
        assert out == ["file content here"]
        Path(tmp_path).unlink()

    def test_read_file_not_found(self) -> None:
        out = run(
            'use std.io\n'
            'fn main() {\n'
            '  let result = io.read_file("/nonexistent/path/file.txt")\n'
            '  match result {\n'
            '    Ok(content) => println("unexpected")\n'
            '    Err(e) => println("error")\n'
            '  }\n'
            '}'
        )
        assert out == ["error"]

    def test_write_file_success(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                         delete=False) as f:
            tmp_path = f.name

        out = run(
            'use std.io\n'
            'fn main() {\n'
            f'  let result = io.write_file("{tmp_path}", "written by zyra")\n'
            '  match result {\n'
            '    Ok(_) => println("ok")\n'
            '    Err(e) => println(e)\n'
            '  }\n'
            '}'
        )
        assert out == ["ok"]
        assert Path(tmp_path).read_text() == "written by zyra"
        Path(tmp_path).unlink()

    def test_write_then_read(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                         delete=False) as f:
            tmp_path = f.name

        out = run(
            'use std.io\n'
            'fn main() {\n'
            f'  io.write_file("{tmp_path}", "hello zyra")\n'
            f'  let result = io.read_file("{tmp_path}")\n'
            '  match result {\n'
            '    Ok(content) => println(content)\n'
            '    Err(e) => println(e)\n'
            '  }\n'
            '}'
        )
        assert out == ["hello zyra"]
        Path(tmp_path).unlink()

    def test_named_import(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                         delete=False) as f:
            f.write("named import test")
            tmp_path = f.name

        out = run(
            'use std.io.{read_file}\n'
            'fn main() {\n'
            f'  let result = read_file("{tmp_path}")\n'
            '  match result {\n'
            '    Ok(content) => println(content)\n'
            '    Err(e) => println(e)\n'
            '  }\n'
            '}'
        )
        assert out == ["named import test"]
        Path(tmp_path).unlink()


# ── std.list ──────────────────────────────────────────────────────


class TestStdList:
    """Tests for the std.list module."""

    def test_sort(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.sort([3, 1, 4, 1, 5])) }'
        )
        assert out == ["[1, 1, 3, 4, 5]"]

    def test_sort_already_sorted(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.sort([1, 2, 3])) }'
        )
        assert out == ["[1, 2, 3]"]

    def test_reverse(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.reverse([1, 2, 3])) }'
        )
        assert out == ["[3, 2, 1]"]

    def test_flatten(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.flatten([[1, 2], [3, 4], [5]])) }'
        )
        assert out == ["[1, 2, 3, 4, 5]"]

    def test_map(self) -> None:
        out = run(
            'use std.list\n'
            'fn double(x: int) -> int { x * 2 }\n'
            'fn main() { println(list.map([1, 2, 3], double)) }'
        )
        assert out == ["[2, 4, 6]"]

    def test_map_with_lambda(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.map([1, 2, 3], |x| x + 10)) }'
        )
        assert out == ["[11, 12, 13]"]

    def test_filter(self) -> None:
        out = run(
            'use std.list\n'
            'fn is_even(x: int) -> bool { x % 2 == 0 }\n'
            'fn main() { println(list.filter([1, 2, 3, 4, 5], is_even)) }'
        )
        assert out == ["[2, 4]"]

    def test_filter_with_lambda(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.filter([1, 2, 3, 4, 5], |x| x > 3)) }'
        )
        assert out == ["[4, 5]"]

    def test_reduce(self) -> None:
        out = run(
            'use std.list\n'
            'fn add(a: int, b: int) -> int { a + b }\n'
            'fn main() { println(list.reduce([1, 2, 3, 4, 5], add, 0)) }'
        )
        assert out == ["15"]

    def test_reduce_product(self) -> None:
        out = run(
            'use std.list\n'
            'fn mul(a: int, b: int) -> int { a * b }\n'
            'fn main() { println(list.reduce([1, 2, 3, 4], mul, 1)) }'
        )
        assert out == ["24"]

    def test_zip(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.zip([1, 2, 3], [10, 20, 30])) }'
        )
        assert out == ["[(1, 10), (2, 20), (3, 30)]"]

    def test_enumerate(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.enumerate(["a", "b", "c"])) }'
        )
        assert out == ["[(0, a), (1, b), (2, c)]"]

    def test_contains_true(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.contains([1, 2, 3], 2)) }'
        )
        assert out == ["true"]

    def test_contains_false(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.contains([1, 2, 3], 7)) }'
        )
        assert out == ["false"]

    def test_sort_empty(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() { println(list.sort([])) }'
        )
        assert out == ["[]"]

    def test_named_import(self) -> None:
        out = run(
            'use std.list.{sort, reverse}\n'
            'fn main() {\n'
            '  println(sort([3, 1, 2]))\n'
            '  println(reverse([1, 2, 3]))\n'
            '}'
        )
        assert out == ["[1, 2, 3]", "[3, 2, 1]"]


# ── std.map ───────────────────────────────────────────────────────


class TestStdMap:
    """Tests for the std.map module."""

    def test_entries(self) -> None:
        out = run(
            'use std.map\n'
            'fn main() {\n'
            '  let m = {"x": 1}\n'
            '  println(map.entries(m))\n'
            '}'
        )
        assert out == ["[(x, 1)]"]

    def test_merge(self) -> None:
        out = run(
            'use std.map\n'
            'fn main() {\n'
            '  let a = {"x": 1, "y": 2}\n'
            '  let b = {"y": 99, "z": 3}\n'
            '  let merged = map.merge(a, b)\n'
            '  println(merged["x"])\n'
            '  println(merged["y"])\n'
            '  println(merged["z"])\n'
            '}'
        )
        assert out == ["1", "99", "3"]

    def test_merge_empty(self) -> None:
        out = run(
            'use std.map\n'
            'fn main() {\n'
            '  let a = {"x": 1}\n'
            '  let b = {}\n'
            '  let merged = map.merge(a, b)\n'
            '  println(merged["x"])\n'
            '}'
        )
        assert out == ["1"]

    def test_named_import(self) -> None:
        out = run(
            'use std.map.{entries, merge}\n'
            'fn main() {\n'
            '  let m = {"a": 10}\n'
            '  println(entries(m))\n'
            '}'
        )
        assert out == ["[(a, 10)]"]


# ── Import mechanics ──────────────────────────────────────────────


class TestImportMechanics:
    """Tests for stdlib import mechanics."""

    def test_multiple_stdlib_imports(self) -> None:
        out = run(
            'use std.math\n'
            'use std.string\n'
            'fn main() {\n'
            '  println(math.abs(-5))\n'
            '  println(string.to_upper("hi"))\n'
            '}'
        )
        assert out == ["5", "HI"]

    def test_mixed_named_and_qualified(self) -> None:
        out = run(
            'use std.math\n'
            'use std.string.{to_upper}\n'
            'fn main() {\n'
            '  println(math.sqrt(4.0))\n'
            '  println(to_upper("zyra"))\n'
            '}'
        )
        assert out == ["2.0", "ZYRA"]

    def test_double_import_no_error(self) -> None:
        """Importing the same module twice should not cause errors."""
        out = run(
            'use std.math\n'
            'use std.math\n'
            'fn main() { println(math.abs(-1)) }'
        )
        assert out == ["1"]

    def test_nonexistent_module(self) -> None:
        errs = run_errors(
            'use std.nonexistent\n'
            'fn main() { println("hi") }'
        )
        assert len(errs) == 1
        assert "not found" in errs[0].message

    def test_stdlib_in_function(self) -> None:
        """Stdlib functions can be passed as values."""
        out = run(
            'use std.math.{abs}\n'
            'use std.list\n'
            'fn main() {\n'
            '  println(list.map([-3, -1, 2], abs))\n'
            '}'
        )
        assert out == ["[3, 1, 2]"]

    def test_chained_stdlib_calls(self) -> None:
        out = run(
            'use std.math\n'
            'use std.string\n'
            'fn main() {\n'
            '  let n = math.abs(-42)\n'
            '  println(string.to_upper("value is: {n}"))\n'
            '}'
        )
        assert out == ["VALUE IS: 42"]


# ── Integration tests ────────────────────────────────────────────


class TestStdlibIntegration:
    """Integration tests combining multiple stdlib modules."""

    def test_sort_and_reverse(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() {\n'
            '  let nums = [5, 3, 1, 4, 2]\n'
            '  let sorted = list.sort(nums)\n'
            '  let desc = list.reverse(sorted)\n'
            '  println(desc)\n'
            '}'
        )
        assert out == ["[5, 4, 3, 2, 1]"]

    def test_map_filter_reduce(self) -> None:
        out = run(
            'use std.list\n'
            'fn main() {\n'
            '  let nums = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]\n'
            '  let evens = list.filter(nums, |x| x % 2 == 0)\n'
            '  let doubled = list.map(evens, |x| x * 2)\n'
            '  let sum = list.reduce(doubled, |a, b| a + b, 0)\n'
            '  println(sum)\n'
            '}'
        )
        assert out == ["60"]

    def test_string_processing(self) -> None:
        out = run(
            'use std.string\n'
            'fn main() {\n'
            '  let raw = "  Hello, World!  "\n'
            '  let cleaned = string.trim(raw)\n'
            '  let upper = string.to_upper(cleaned)\n'
            '  let replaced = string.replace(upper, "WORLD", "ZYRA")\n'
            '  println(replaced)\n'
            '}'
        )
        assert out == ["HELLO, ZYRA!"]

    def test_math_composition(self) -> None:
        out = run(
            'use std.math\n'
            'fn main() {\n'
            '  let x = math.pow(2.0, 8.0)\n'
            '  let root = math.sqrt(x)\n'
            '  let rounded = math.floor(root)\n'
            '  println(rounded)\n'
            '}'
        )
        assert out == ["16"]

    def test_file_roundtrip(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                         delete=False) as f:
            tmp_path = f.name

        out = run(
            'use std.io\n'
            'use std.string\n'
            'fn main() {\n'
            f'  io.write_file("{tmp_path}", "hello from zyra")\n'
            f'  let result = io.read_file("{tmp_path}")\n'
            '  match result {\n'
            '    Ok(content) => println(string.to_upper(content))\n'
            '    Err(e) => println(e)\n'
            '  }\n'
            '}'
        )
        assert out == ["HELLO FROM ZYRA"]
        Path(tmp_path).unlink()
