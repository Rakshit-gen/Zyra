"""Tests for the Zyra interpreter (Phase 5).

Covers: literal evaluation, arithmetic, string interpolation, variables,
control flow, functions, structs, enums, pattern matching, Option/Result,
error propagation, pipe/compose, methods, built-ins, and all 5 example
programs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from zyra.src.ast_nodes import Module
from zyra.src.error_handler import ZyraError
from zyra.src.interpreter import (
    BuiltinFunction,
    ComposedFunction,
    EnumVariantValue,
    Environment,
    Interpreter,
    PanicError,
    StructInstance,
    ZyraFunction,
    _display,
)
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


# ── Display Tests ────────────────────────────────────────────────


class TestDisplay:
    """Test _display for different value types."""

    def test_int(self) -> None:
        assert _display(42) == "42"

    def test_float(self) -> None:
        assert _display(3.0) == "3.0"

    def test_bool(self) -> None:
        assert _display(True) == "true"
        assert _display(False) == "false"

    def test_str(self) -> None:
        assert _display("hello") == "hello"

    def test_none(self) -> None:
        assert _display(None) == "unit"

    def test_list(self) -> None:
        assert _display([1, 2, 3]) == "[1, 2, 3]"

    def test_tuple(self) -> None:
        assert _display((1, "a")) == "(1, a)"

    def test_struct(self) -> None:
        s = StructInstance(type_name="Point", fields={"x": 1, "y": 2})
        result = _display(s)
        assert "Point" in result
        assert "x: 1" in result

    def test_enum_variant(self) -> None:
        v = EnumVariantValue(enum_name="Option", variant="Some", data=[42])
        assert _display(v) == "Some(42)"

    def test_enum_unit_variant(self) -> None:
        v = EnumVariantValue(enum_name="Color", variant="Red", data=[])
        assert _display(v) == "Red"


# ── Environment Tests ────────────────────────────────────────────


class TestEnvironment:
    """Test the Environment scope chain."""

    def test_define_and_get(self) -> None:
        env = Environment()
        env.define("x", 42)
        assert env.get("x") == 42

    def test_parent_lookup(self) -> None:
        parent = Environment()
        parent.define("x", 42)
        child = Environment(parent=parent)
        assert child.get("x") == 42

    def test_undefined_raises(self) -> None:
        env = Environment()
        with pytest.raises(PanicError, match="undefined variable"):
            env.get("x")

    def test_immutable_assignment_raises(self) -> None:
        env = Environment()
        env.define("x", 42)
        with pytest.raises(PanicError, match="immutable"):
            env.set("x", 99)

    def test_mutable_assignment(self) -> None:
        env = Environment()
        env.define("x", 42, mutable=True)
        env.set("x", 99)
        assert env.get("x") == 99


# ── Literal Evaluation Tests ─────────────────────────────────────


class TestLiterals:
    """Test that literals evaluate to correct values."""

    def test_int(self) -> None:
        out = run('fn main() -> unit { println(42) }')
        assert out == ["42"]

    def test_float(self) -> None:
        out = run('fn main() -> unit { println(3.14) }')
        assert out == ["3.14"]

    def test_bool(self) -> None:
        out = run('fn main() -> unit { println(true) }')
        assert out == ["true"]

    def test_string(self) -> None:
        out = run('fn main() -> unit { println("hello") }')
        assert out == ["hello"]

    def test_char(self) -> None:
        out = run("fn main() -> unit { println('a') }")
        assert out == ["a"]

    def test_list(self) -> None:
        out = run("fn main() -> unit { println([1, 2, 3]) }")
        assert out == ["[1, 2, 3]"]

    def test_tuple(self) -> None:
        out = run('fn main() -> unit { println((1, "a")) }')
        assert out == ['(1, a)']

    def test_map(self) -> None:
        out = run('fn main() -> unit { let m = {"a": 1} \n println(m) }')
        assert out == ["{a: 1}"]


# ── Arithmetic Tests ─────────────────────────────────────────────


class TestArithmetic:
    """Test arithmetic operators."""

    def test_addition(self) -> None:
        out = run("fn main() -> unit { println(2 + 3) }")
        assert out == ["5"]

    def test_subtraction(self) -> None:
        out = run("fn main() -> unit { println(10 - 3) }")
        assert out == ["7"]

    def test_multiplication(self) -> None:
        out = run("fn main() -> unit { println(4 * 5) }")
        assert out == ["20"]

    def test_division(self) -> None:
        out = run("fn main() -> unit { println(10 / 4) }")
        assert out == ["2.5"]

    def test_integer_division(self) -> None:
        out = run("fn main() -> unit { println(10 // 3) }")
        assert out == ["3"]

    def test_modulo(self) -> None:
        out = run("fn main() -> unit { println(10 % 3) }")
        assert out == ["1"]

    def test_power(self) -> None:
        out = run("fn main() -> unit { println(2 ** 10) }")
        assert out == ["1024"]

    def test_comparison(self) -> None:
        out = run("fn main() -> unit { println(3 > 2) }")
        assert out == ["true"]

    def test_equality(self) -> None:
        out = run("fn main() -> unit { println(42 == 42) }")
        assert out == ["true"]

    def test_logical_and(self) -> None:
        out = run("fn main() -> unit { println(true and false) }")
        assert out == ["false"]

    def test_logical_or(self) -> None:
        out = run("fn main() -> unit { println(false or true) }")
        assert out == ["true"]

    def test_unary_minus(self) -> None:
        out = run("fn main() -> unit { println(-5) }")
        assert out == ["-5"]

    def test_unary_not(self) -> None:
        out = run("fn main() -> unit { println(not true) }")
        assert out == ["false"]

    def test_string_concat(self) -> None:
        out = run('fn main() -> unit { println("hello" + " world") }')
        assert out == ["hello world"]

    def test_list_concat(self) -> None:
        out = run("fn main() -> unit { println([1, 2] + [3, 4]) }")
        assert out == ["[1, 2, 3, 4]"]

    def test_division_by_zero(self) -> None:
        errors = run_errors("fn main() -> unit { let x = 1 / 0 }")
        assert len(errors) > 0
        assert "division by zero" in errors[0].message


# ── String Interpolation Tests ───────────────────────────────────


class TestStringInterpolation:
    """Test string interpolation."""

    def test_simple(self) -> None:
        out = run("""
            fn main() -> unit {
                let x = 42
                println("{x}")
            }
        """)
        assert out == ["42"]

    def test_multiple_vars(self) -> None:
        out = run("""
            fn main() -> unit {
                let a = 1
                let b = 2
                println("{a} + {b} = {a + b}")
            }
        """)
        assert out == ["1 + 2 = 3"]

    def test_expression_in_interp(self) -> None:
        out = run("""
            fn main() -> unit {
                let name = "Zyra"
                println("Hello, {name}!")
            }
        """)
        assert out == ["Hello, Zyra!"]


# ── Variable Binding Tests ───────────────────────────────────────


class TestVariables:
    """Test let bindings and assignments."""

    def test_let_binding(self) -> None:
        out = run("""
            fn main() -> unit {
                let x = 42
                println(x)
            }
        """)
        assert out == ["42"]

    def test_mutable_binding(self) -> None:
        out = run("""
            fn main() -> unit {
                let mut x = 0
                x = 10
                println(x)
            }
        """)
        assert out == ["10"]

    def test_compound_assignment(self) -> None:
        out = run("""
            fn main() -> unit {
                let mut x = 5
                x += 3
                println(x)
            }
        """)
        assert out == ["8"]

    def test_const_definition(self) -> None:
        out = run("""
            const MAX: int = 100
            fn main() -> unit { println(MAX) }
        """)
        assert out == ["100"]


# ── Control Flow Tests ───────────────────────────────────────────


class TestControlFlow:
    """Test control flow constructs."""

    def test_if_true(self) -> None:
        out = run("""
            fn main() -> unit {
                if true { println("yes") }
            }
        """)
        assert out == ["yes"]

    def test_if_false_else(self) -> None:
        out = run("""
            fn main() -> unit {
                if false { println("yes") } else { println("no") }
            }
        """)
        assert out == ["no"]

    def test_if_else_if(self) -> None:
        out = run("""
            fn main() -> unit {
                let x = 2
                if x == 1 { println("one") }
                else if x == 2 { println("two") }
                else { println("other") }
            }
        """)
        assert out == ["two"]

    def test_while_loop(self) -> None:
        out = run("""
            fn main() -> unit {
                let mut i = 0
                while i < 3 {
                    println(i)
                    i += 1
                }
            }
        """)
        assert out == ["0", "1", "2"]

    def test_for_loop_range(self) -> None:
        out = run("""
            fn main() -> unit {
                for i in 0..3 {
                    println(i)
                }
            }
        """)
        assert out == ["0", "1", "2"]

    def test_for_loop_inclusive_range(self) -> None:
        out = run("""
            fn main() -> unit {
                for i in 1..=3 {
                    println(i)
                }
            }
        """)
        assert out == ["1", "2", "3"]

    def test_for_loop_list(self) -> None:
        out = run("""
            fn main() -> unit {
                let items = [10, 20, 30]
                for x in items {
                    println(x)
                }
            }
        """)
        assert out == ["10", "20", "30"]

    def test_break(self) -> None:
        out = run("""
            fn main() -> unit {
                let mut i = 0
                loop {
                    if i >= 3 { break }
                    println(i)
                    i += 1
                }
            }
        """)
        assert out == ["0", "1", "2"]

    def test_continue(self) -> None:
        out = run("""
            fn main() -> unit {
                for i in 0..5 {
                    if i == 2 { continue }
                    if i == 4 { continue }
                    println(i)
                }
            }
        """)
        assert out == ["0", "1", "3"]

    def test_return_statement(self) -> None:
        out = run("""
            fn early(x: int) -> int {
                if x > 0 { return x }
                0
            }
            fn main() -> unit {
                println(early(5))
                println(early(-1))
            }
        """)
        assert out == ["5", "0"]

    def test_guard_statement(self) -> None:
        out = run("""
            fn check(x: int) -> unit {
                guard x > 0 else { return }
                println("positive")
            }
            fn main() -> unit {
                check(5)
                check(-1)
            }
        """)
        assert out == ["positive"]

    def test_match_literals(self) -> None:
        out = run("""
            fn classify(n: int) -> str {
                match n {
                    0 => "zero"
                    1 => "one"
                    _ => "other"
                }
            }
            fn main() -> unit {
                println(classify(0))
                println(classify(1))
                println(classify(42))
            }
        """)
        assert out == ["zero", "one", "other"]

    def test_if_expression_value(self) -> None:
        out = run("""
            fn abs(x: int) -> int {
                if x < 0 { -x } else { x }
            }
            fn main() -> unit {
                println(abs(-5))
                println(abs(3))
            }
        """)
        assert out == ["5", "3"]


# ── Function Tests ───────────────────────────────────────────────


class TestFunctions:
    """Test function calls and closures."""

    def test_simple_function(self) -> None:
        out = run("""
            fn double(x: int) -> int { x * 2 }
            fn main() -> unit { println(double(5)) }
        """)
        assert out == ["10"]

    def test_recursion(self) -> None:
        out = run("""
            fn factorial(n: int) -> int {
                if n <= 1 { 1 } else { n * factorial(n - 1) }
            }
            fn main() -> unit { println(factorial(5)) }
        """)
        assert out == ["120"]

    def test_multiple_params(self) -> None:
        out = run("""
            fn add(a: int, b: int, c: int) -> int { a + b + c }
            fn main() -> unit { println(add(1, 2, 3)) }
        """)
        assert out == ["6"]

    def test_lambda(self) -> None:
        out = run("""
            fn main() -> unit {
                let double = |x: int| x * 2
                println(double(5))
            }
        """)
        assert out == ["10"]

    def test_function_as_value(self) -> None:
        out = run("""
            fn add_one(x: int) -> int { x + 1 }
            fn apply(f: (int) -> int, x: int) -> int { f(x) }
            fn main() -> unit {
                println(apply(add_one, 10))
            }
        """)
        assert out == ["11"]


# ── Struct Tests ─────────────────────────────────────────────────


class TestStructs:
    """Test struct instantiation and field access."""

    def test_struct_init(self) -> None:
        out = run("""
            struct Point { x: int, y: int }
            fn main() -> unit {
                let p = Point { x: 1, y: 2 }
                println(p.x)
                println(p.y)
            }
        """)
        assert out == ["1", "2"]

    def test_struct_update(self) -> None:
        out = run("""
            struct Point { x: int, y: int }
            fn main() -> unit {
                let p = Point { x: 1, y: 2 }
                let q = Point { x: 10, ..p }
                println(q.x)
                println(q.y)
            }
        """)
        assert out == ["10", "2"]

    def test_struct_method(self) -> None:
        out = run("""
            struct Counter { value: int }
            impl Counter {
                fn new() -> Counter { Counter { value: 0 } }
                fn get(self) -> int { self.value }
            }
            fn main() -> unit {
                let c = Counter.new()
                println(c.get())
            }
        """)
        assert out == ["0"]


# ── Enum & Pattern Matching Tests ────────────────────────────────


class TestEnums:
    """Test enum variants and pattern matching."""

    def test_unit_variant(self) -> None:
        out = run("""
            enum Color { Red, Green, Blue }
            fn main() -> unit {
                let c = Red
                println(c)
            }
        """)
        assert out == ["Red"]

    def test_data_variant(self) -> None:
        out = run("""
            enum Shape { Circle(radius: float), Rect(w: float, h: float) }
            fn main() -> unit {
                let s = Circle(5.0)
                match s {
                    Circle(r) => println(r)
                    Rect(w, h) => println(w)
                }
            }
        """)
        assert out == ["5.0"]

    def test_match_enum(self) -> None:
        out = run("""
            enum Color { Red, Green, Blue }
            fn name(c: Color) -> str {
                match c {
                    Red => "red"
                    Green => "green"
                    Blue => "blue"
                    _ => "unknown"
                }
            }
            fn main() -> unit {
                println(name(Red))
                println(name(Blue))
            }
        """)
        assert out == ["red", "blue"]


# ── Option/Result Tests ──────────────────────────────────────────


class TestOptionResult:
    """Test Option and Result types."""

    def test_some_none(self) -> None:
        out = run("""
            fn main() -> unit {
                let x = Some(42)
                let y = None
                match x {
                    Some(v) => println(v)
                    None => println("none")
                }
                match y {
                    Some(v) => println(v)
                    None => println("none")
                }
            }
        """)
        assert out == ["42", "none"]

    def test_ok_err(self) -> None:
        out = run("""
            fn main() -> unit {
                let x = Ok(42)
                let y = Err("fail")
                match x {
                    Ok(v) => println(v)
                    Err(e) => println(e)
                }
                match y {
                    Ok(v) => println(v)
                    Err(e) => println(e)
                }
            }
        """)
        assert out == ["42", "fail"]

    def test_null_coalesce(self) -> None:
        out = run("""
            fn main() -> unit {
                let x = Some(42)
                let y = None
                println(x ?? 0)
                println(y ?? 99)
            }
        """)
        assert out == ["42", "99"]

    def test_error_propagation(self) -> None:
        out = run("""
            fn might_fail(ok: bool) -> Result[int, str] {
                if ok { Ok(42) } else { Err("fail") }
            }
            fn caller() -> Result[int, str] {
                let x = might_fail(true)!
                Ok(x + 1)
            }
            fn main() -> unit {
                match caller() {
                    Ok(v) => println(v)
                    Err(e) => println(e)
                }
            }
        """)
        assert out == ["43"]

    def test_error_propagation_err_case(self) -> None:
        out = run("""
            fn fail() -> Result[int, str] { Err("oops") }
            fn caller() -> Result[int, str] {
                let x = fail()!
                Ok(x)
            }
            fn main() -> unit {
                match caller() {
                    Ok(v) => println(v)
                    Err(e) => println(e)
                }
            }
        """)
        assert out == ["oops"]

    def test_result_ok_method(self) -> None:
        out = run("""
            fn main() -> unit {
                let r = Ok(42)
                let opt = r.ok()
                match opt {
                    Some(v) => println(v)
                    None => println("none")
                }
            }
        """)
        assert out == ["42"]


# ── Pipe & Compose Tests ────────────────────────────────────────


class TestPipeCompose:
    """Test pipe and compose operators."""

    def test_pipe(self) -> None:
        out = run("""
            fn double(x: int) -> int { x * 2 }
            fn main() -> unit {
                let r = 5 |> double
                println(r)
            }
        """)
        assert out == ["10"]

    def test_pipe_with_call(self) -> None:
        out = run("""
            fn main() -> unit {
                let items = [1, 2, 3]
                let n = items |> len()
                println(n)
            }
        """)
        assert out == ["3"]

    def test_compose(self) -> None:
        out = run("""
            fn double(x: int) -> int { x * 2 }
            fn add_one(x: int) -> int { x + 1 }
            fn main() -> unit {
                let f = double >> add_one
                println(f(5))
            }
        """)
        assert out == ["11"]


# ── Built-in Function Tests ─────────────────────────────────────


class TestBuiltins:
    """Test built-in functions."""

    def test_len(self) -> None:
        out = run("""
            fn main() -> unit {
                println(len([1, 2, 3]))
                println(len("hello"))
            }
        """)
        assert out == ["3", "5"]

    def test_range(self) -> None:
        out = run("""
            fn main() -> unit {
                for i in range(3) {
                    println(i)
                }
            }
        """)
        assert out == ["0", "1", "2"]

    def test_abs(self) -> None:
        out = run("""
            fn main() -> unit {
                println(abs(-5))
                println(abs(5))
            }
        """)
        assert out == ["5", "5"]

    def test_min_max(self) -> None:
        out = run("""
            fn main() -> unit {
                println(min(3, 7))
                println(max(3, 7))
            }
        """)
        assert out == ["3", "7"]

    def test_type_conversions(self) -> None:
        out = run("""
            fn main() -> unit {
                println(str(42))
                println(int(3.14))
                println(float(5))
            }
        """)
        assert out == ["42", "3", "5.0"]

    def test_contains(self) -> None:
        out = run("""
            fn main() -> unit {
                println(contains([1, 2, 3], 2))
                println(contains("hello", "ell"))
            }
        """)
        assert out == ["true", "true"]

    def test_type_of(self) -> None:
        out = run("""
            fn main() -> unit {
                println(type_of(42))
                println(type_of("hello"))
                println(type_of(true))
            }
        """)
        assert out == ["int", "str", "bool"]

    def test_panic(self) -> None:
        errors = run_errors('fn main() -> unit { panic("boom") }')
        assert len(errors) > 0
        assert "boom" in errors[0].message


# ── Index Access Tests ───────────────────────────────────────────


class TestIndexAccess:
    """Test index access on collections."""

    def test_list_index(self) -> None:
        out = run("""
            fn main() -> unit {
                let items = [10, 20, 30]
                println(items[0])
                println(items[2])
            }
        """)
        assert out == ["10", "30"]

    def test_list_slice(self) -> None:
        out = run("""
            fn main() -> unit {
                let items = [10, 20, 30, 40]
                println(items[1..3])
            }
        """)
        assert out == ["[20, 30]"]

    def test_string_index(self) -> None:
        out = run("""
            fn main() -> unit {
                let s = "hello"
                println(s[0])
            }
        """)
        assert out == ["h"]

    def test_index_out_of_bounds(self) -> None:
        errors = run_errors("""
            fn main() -> unit {
                let items = [1, 2, 3]
                println(items[10])
            }
        """)
        assert len(errors) > 0
        assert "out of bounds" in errors[0].message


# ── Method Call Tests ────────────────────────────────────────────


class TestMethodCalls:
    """Test method calls on structs and built-in types."""

    def test_struct_method_with_self(self) -> None:
        out = run("""
            struct Box { value: int }
            impl Box {
                fn get(self) -> int { self.value }
            }
            fn main() -> unit {
                let b = Box { value: 42 }
                println(b.get())
            }
        """)
        assert out == ["42"]

    def test_chained_methods(self) -> None:
        out = run("""
            struct Stack { items: [int] }
            impl Stack {
                fn new() -> Stack { Stack { items: [] } }
                fn push(self, x: int) -> Stack {
                    Stack { items: self.items + [x] }
                }
                fn size(self) -> int { self.items |> len() }
            }
            fn main() -> unit {
                let s = Stack.new().push(1).push(2).push(3)
                println(s.size())
            }
        """)
        assert out == ["3"]


# ── Example Program Integration Tests ────────────────────────────


class TestExamplePrograms:
    """Test that all 5 canonical example programs produce correct output."""

    EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"

    def _run_file(self, path: Path) -> list[str]:
        """Parse and run a .zy file, returning captured output."""
        source = path.read_text(encoding="utf-8")
        tokens = Lexer(source, str(path)).tokenize()
        module = Parser(tokens, str(path)).parse()
        interp = Interpreter(capture_output=True)
        errors = interp.run(module)
        assert errors == [], f"Errors: {[e.message for e in errors]}"
        return interp.output

    def test_01_hello_world(self) -> None:
        """Example 01 runs and produces correct output."""
        out = self._run_file(self.EXAMPLES_DIR / "01_hello_world.zy")
        assert out[0] == "Hello, Zyra!"
        assert "counter = 3" in out
        assert out[-1] == r"no \escape \here"

    def test_02_fibonacci(self) -> None:
        """Example 02 runs and produces correct fibonacci values."""
        out = self._run_file(self.EXAMPLES_DIR / "02_fibonacci.zy")
        assert "Recursive:" in out
        assert "Iterative:" in out
        assert "fib(10) = 55" in out
        assert "All results match!" in out

    def test_03_generics_stack(self) -> None:
        """Example 03 runs with generics and pattern matching."""
        out = self._run_file(self.EXAMPLES_DIR / "03_generics_stack.zy")
        assert "--- Integer Stack ---" in out
        assert "size: 3" in out
        assert "peek: 30" in out
        assert "popped: 30" in out
        assert "remaining size: 2" in out
        assert "--- String Stack ---" in out
        assert "peek: zyra" in out

    def test_04_error_handling(self) -> None:
        """Example 04 runs with Result, !, and ?? operators."""
        out = self._run_file(self.EXAMPLES_DIR / "04_error_handling.zy")
        assert "--- Valid User ---" in out
        assert "Created: Alice, age 30, email alice@example.com" in out
        assert "Nickname: Ali" in out
        assert "Error in name: name cannot be empty" in out
        assert "Error in age: age must be between 0 and 150" in out
        assert "Error in email: email must contain @" in out
        assert "Age: 25" in out
        assert "Bad age as option: -1" in out

    def test_05_modules(self) -> None:
        """Example 05 runs with module imports."""
        mu_path = self.EXAMPLES_DIR / "05_modules" / "math_utils.zy"
        main_path = self.EXAMPLES_DIR / "05_modules" / "main.zy"

        mu_source = mu_path.read_text(encoding="utf-8")
        mu_tokens = Lexer(mu_source, str(mu_path)).tokenize()
        mu_module = Parser(mu_tokens, str(mu_path)).parse()

        main_source = main_path.read_text(encoding="utf-8")
        main_tokens = Lexer(main_source, str(main_path)).tokenize()
        main_module = Parser(main_tokens, str(main_path)).parse()

        interp = Interpreter(capture_output=True)
        interp.load_module("math_utils", mu_module)
        interp.import_names(
            "math_utils",
            [("clamp", "clamp"), ("gcd", "greatest_common_divisor")],
            mu_module,
        )
        errors = interp.run(main_module)
        assert errors == [], f"Errors: {[e.message for e in errors]}"

        out = interp.output
        assert "--- Qualified Access ---" in out
        assert "abs(-7) = 7" in out
        assert "min(3, 8) = 3" in out
        assert "--- Named Imports ---" in out
        assert "clamp(15, 0, 10) = 10" in out
        assert "--- Aliased Import ---" in out
        assert "gcd(12, 8) = 4" in out
        assert "--- Combined ---" in out
        assert "abs(-42) = 42" in out
        assert "gcd(42, 18) = 6" in out
