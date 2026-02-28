"""Tests for the Zyra type checker (Phase 4).

Covers: type inference, type checking, operators, generics, Option/Result,
error propagation, no implicit coercion, method resolution, and all 5
example programs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from zyra.src.ast_nodes import Module
from zyra.src.error_handler import ZyraError
from zyra.src.lexer import Lexer
from zyra.src.parser import Parser
from zyra.src.type_checker import TypeChecker
from zyra.src.types import (
    BOOL_TYPE,
    CHAR_TYPE,
    FLOAT_TYPE,
    INT_TYPE,
    STR_TYPE,
    UNIT_TYPE,
    FunctionType,
    ListType,
    MapType,
    OptionType,
    ResultType,
    SetType,
    StructType,
    TupleType,
    TypeVar,
    ZyraType,
    type_equals,
    type_to_string,
)


# ── Helpers ───────────────────────────────────────────────────────


def parse(source: str, filename: str = "<test>") -> Module:
    """Lex and parse a source string."""
    tokens = Lexer(source, filename).tokenize()
    return Parser(tokens, filename).parse()


def type_check(source: str) -> list[ZyraError]:
    """Parse and type-check, returning errors."""
    module = parse(source)
    checker = TypeChecker()
    return checker.check(module)


def check_ok(source: str) -> None:
    """Assert type checking produces no errors."""
    errors = type_check(source)
    assert errors == [], f"Expected no errors, got: {[e.message for e in errors]}"


def check_errors(source: str) -> list[ZyraError]:
    """Assert type checking produces errors and return them."""
    errors = type_check(source)
    assert len(errors) > 0, "Expected errors but got none"
    return errors


def error_codes(errors: list[ZyraError]) -> list[str]:
    """Extract error codes."""
    return [e.code for e in errors]


# ── Type Inference Tests ──────────────────────────────────────────


class TestTypeInference:
    """Test that types are correctly inferred from expressions."""

    def test_int_literal(self) -> None:
        """42 infers as int."""
        check_ok("fn main() -> unit { let x = 42 }")

    def test_float_literal(self) -> None:
        """3.14 infers as float."""
        check_ok("fn main() -> unit { let x = 3.14 }")

    def test_bool_literal(self) -> None:
        """true infers as bool."""
        check_ok("fn main() -> unit { let x = true }")

    def test_string_literal(self) -> None:
        """\"hello\" infers as str."""
        check_ok('fn main() -> unit { let x = "hello" }')

    def test_char_literal(self) -> None:
        """'a' infers as char."""
        check_ok("fn main() -> unit { let x = 'a' }")

    def test_list_literal(self) -> None:
        """[1, 2, 3] infers as [int]."""
        check_ok("fn main() -> unit { let x = [1, 2, 3] }")

    def test_tuple_literal(self) -> None:
        """(1, \"a\") infers as (int, str)."""
        check_ok('fn main() -> unit { let x = (1, "a") }')

    def test_empty_list(self) -> None:
        """[] infers with unknown element type."""
        check_ok("fn main() -> unit { let x = [] }")

    def test_map_literal(self) -> None:
        """{\"a\": 1} infers as {str: int}."""
        check_ok('fn main() -> unit { let x = {"a": 1} }')

    def test_set_literal(self) -> None:
        """{1, 2, 3} infers as set."""
        check_ok("fn main() -> unit { let x = {1, 2, 3} }")

    def test_function_return_inferred(self) -> None:
        """Function body type matches declared return."""
        check_ok("""
            fn double(x: int) -> int {
                x * 2
            }
        """)


# ── Type Checking (Mismatch) Tests ───────────────────────────────


class TestTypeChecking:
    """Test that type mismatches are caught."""

    def test_let_annotation_mismatch(self) -> None:
        """let x: int = \"hello\" -> E300."""
        errors = check_errors('fn main() -> unit { let x: int = "hello" }')
        assert "E300" in error_codes(errors)

    def test_return_type_mismatch(self) -> None:
        """Function returning wrong type -> E301."""
        errors = check_errors("""
            fn foo() -> int {
                "not an int"
            }
        """)
        assert "E301" in error_codes(errors)

    def test_condition_not_bool(self) -> None:
        """if 42 { ... } -> E314."""
        errors = check_errors("""
            fn main() -> unit {
                if 42 {
                    println("hi")
                }
            }
        """)
        assert "E314" in error_codes(errors)

    def test_while_condition_not_bool(self) -> None:
        """while \"yes\" { ... } -> E314."""
        errors = check_errors("""
            fn main() -> unit {
                while "yes" {
                    break
                }
            }
        """)
        assert "E314" in error_codes(errors)


# ── Operator Tests ────────────────────────────────────────────────


class TestOperators:
    """Test operator type checking."""

    def test_int_addition(self) -> None:
        """int + int -> int."""
        check_ok("fn add(a: int, b: int) -> int { a + b }")

    def test_float_addition(self) -> None:
        """float + float -> float."""
        check_ok("fn add(a: float, b: float) -> float { a + b }")

    def test_string_concat(self) -> None:
        """str + str -> str."""
        check_ok('fn cat(a: str, b: str) -> str { a + b }')

    def test_int_float_mismatch(self) -> None:
        """int + float -> error (no implicit coercion)."""
        errors = check_errors("""
            fn bad(a: int, b: float) -> float {
                a + b
            }
        """)
        assert "E306" in error_codes(errors)

    def test_comparison_returns_bool(self) -> None:
        """a == b -> bool."""
        check_ok("fn eq(a: int, b: int) -> bool { a == b }")

    def test_logical_operators(self) -> None:
        """and/or -> bool."""
        check_ok("fn both(a: bool, b: bool) -> bool { a and b }")

    def test_unary_minus(self) -> None:
        """-x preserves type."""
        check_ok("fn neg(x: int) -> int { -x }")

    def test_unary_not(self) -> None:
        """not x -> bool."""
        check_ok("fn negate(x: bool) -> bool { not x }")

    def test_list_concat(self) -> None:
        """[int] + [int] -> [int]."""
        check_ok("fn main() -> unit { let x = [1, 2] + [3, 4] }")

    def test_division_returns_float(self) -> None:
        """int / int -> float."""
        check_ok("fn div(a: int, b: int) -> float { a / b }")


# ── No Implicit Coercion Tests ────────────────────────────────────


class TestNoCoercion:
    """Test that implicit type coercions are rejected."""

    def test_int_to_float_coercion_rejected(self) -> None:
        """let x: float = 42 should fail (no int -> float coercion)."""
        errors = check_errors("fn main() -> unit { let x: float = 42 }")
        assert "E300" in error_codes(errors)

    def test_bool_to_int_coercion_rejected(self) -> None:
        """let x: int = true should fail."""
        errors = check_errors("fn main() -> unit { let x: int = true }")
        assert "E300" in error_codes(errors)

    def test_str_to_int_coercion_rejected(self) -> None:
        """let x: int = \"5\" should fail."""
        errors = check_errors('fn main() -> unit { let x: int = "5" }')
        assert "E300" in error_codes(errors)


# ── Struct Tests ──────────────────────────────────────────────────


class TestStructs:
    """Test struct type checking."""

    def test_struct_init(self) -> None:
        """Struct init type-checks field values."""
        check_ok("""
            struct Point { x: float, y: float }
            fn main() -> unit {
                let p = Point { x: 1.0, y: 2.0 }
            }
        """)

    def test_struct_field_access(self) -> None:
        """Field access resolves to field type."""
        check_ok("""
            struct Point { x: float, y: float }
            fn main() -> unit {
                let p = Point { x: 1.0, y: 2.0 }
                let x = p.x
            }
        """)

    def test_struct_field_not_found(self) -> None:
        """Accessing non-existent field -> E310."""
        errors = check_errors("""
            struct Point { x: float, y: float }
            fn main() -> unit {
                let p = Point { x: 1.0, y: 2.0 }
                let z = p.z
            }
        """)
        assert "E310" in error_codes(errors)

    def test_nominal_typing(self) -> None:
        """Two structs with same fields are not interchangeable."""
        errors = check_errors("""
            struct Meters { value: float }
            struct Seconds { value: float }
            fn measure(d: Meters) -> unit { }
            fn main() -> unit {
                let t = Seconds { value: 5.0 }
                measure(t)
            }
        """)
        assert "E304" in error_codes(errors)


# ── Enum & Option/Result Tests ────────────────────────────────────


class TestEnumOptionResult:
    """Test enum, Option, and Result type checking."""

    def test_enum_variant_resolves(self) -> None:
        """Enum variant use is valid."""
        check_ok("""
            enum Color { Red, Green, Blue }
            fn main() -> unit {
                let c = Red
            }
        """)

    def test_some_construction(self) -> None:
        """Some(42) is valid."""
        check_ok("fn main() -> unit { let x = Some(42) }")

    def test_none_identifier(self) -> None:
        """None is valid."""
        check_ok("fn main() -> unit { let x = None }")

    def test_ok_construction(self) -> None:
        """Ok(42) is valid."""
        check_ok("fn main() -> unit { let x = Ok(42) }")

    def test_err_construction(self) -> None:
        """Err(\"fail\") is valid."""
        check_ok('fn main() -> unit { let x = Err("fail") }')

    def test_match_on_option(self) -> None:
        """Match on Option variants."""
        check_ok("""
            fn main() -> unit {
                let x = Some(42)
                match x {
                    Some(v) => println(v)
                    None => println("none")
                }
            }
        """)

    def test_match_on_result(self) -> None:
        """Match on Result variants."""
        check_ok("""
            fn main() -> unit {
                let x = Ok(42)
                match x {
                    Ok(v) => println(v)
                    Err(e) => println(e)
                }
            }
        """)


# ── Error Propagation Tests ───────────────────────────────────────


class TestErrorPropagation:
    """Test the ! operator type checking."""

    def test_propagation_in_result_function(self) -> None:
        """! inside Result-returning function is OK."""
        check_ok("""
            fn might_fail() -> Result[int, str] {
                Ok(42)
            }
            fn caller() -> Result[int, str] {
                let x = might_fail()!
                Ok(x)
            }
        """)

    def test_propagation_outside_result_error(self) -> None:
        """! outside Result-returning function -> E308."""
        errors = check_errors("""
            fn might_fail() -> Result[int, str] {
                Ok(42)
            }
            fn caller() -> int {
                let x = might_fail()!
                x
            }
        """)
        assert "E308" in error_codes(errors)


# ── Method Resolution Tests ───────────────────────────────────────


class TestMethodResolution:
    """Test method lookup on types via impl blocks."""

    def test_impl_method_resolves(self) -> None:
        """Methods defined in impl blocks are callable."""
        check_ok("""
            struct Counter { value: int }
            impl Counter {
                fn new() -> Counter {
                    Counter { value: 0 }
                }
                fn increment(self) -> Counter {
                    Counter { value: self.value + 1 }
                }
                fn get(self) -> int {
                    self.value
                }
            }
            fn main() -> unit {
                let c = Counter.new()
                let c2 = c.increment()
                let val = c2.get()
            }
        """)

    def test_generic_impl(self) -> None:
        """Generic impl methods work."""
        check_ok("""
            struct Box[T] { value: T }
            impl[T] Box[T] {
                fn new(v: T) -> Box[T] {
                    Box { value: v }
                }
                fn get(self) -> T {
                    self.value
                }
            }
        """)


# ── Complex Expression Tests ─────────────────────────────────────


class TestComplexExpressions:
    """Test type checking of complex expressions."""

    def test_pipe_expression(self) -> None:
        """value |> func resolves to func's return type."""
        check_ok("""
            fn double(x: int) -> int { x * 2 }
            fn main() -> unit {
                let result = 5 |> double
            }
        """)

    def test_null_coalesce(self) -> None:
        """x ?? default unwraps to the default type."""
        check_ok("""
            fn main() -> unit {
                let x = None
                let y = x ?? 42
            }
        """)

    def test_string_interpolation(self) -> None:
        """String interpolation produces str."""
        check_ok("""
            fn main() -> unit {
                let name = "world"
                let msg = "hello {name}"
            }
        """)

    def test_lambda_typed(self) -> None:
        """Lambda with typed params infers correctly."""
        check_ok("""
            fn main() -> unit {
                let f = |x: int| x * 2
            }
        """)

    def test_range_expression(self) -> None:
        """0..10 is a list-like range."""
        check_ok("""
            fn main() -> unit {
                for i in 0..10 {
                    println(i)
                }
            }
        """)

    def test_for_loop_binding(self) -> None:
        """For loop binding gets element type from iterable."""
        check_ok("""
            fn main() -> unit {
                let items = [1, 2, 3]
                for i in items {
                    let doubled = i * 2
                }
            }
        """)

    def test_if_expression_type(self) -> None:
        """If expression body is checked."""
        check_ok("""
            fn main() -> unit {
                if true {
                    println("yes")
                } else {
                    println("no")
                }
            }
        """)

    def test_match_expression_type(self) -> None:
        """Match expression arms are checked."""
        check_ok("""
            fn classify(n: int) -> str {
                match n {
                    0 => "zero"
                    _ => "nonzero"
                }
            }
        """)

    def test_index_access_list(self) -> None:
        """List index returns element type."""
        check_ok("""
            fn main() -> unit {
                let items = [1, 2, 3]
                let first = items[0]
            }
        """)

    def test_guard_statement(self) -> None:
        """Guard condition type checks."""
        check_ok("""
            fn check(x: int) -> unit {
                guard x > 0 else {
                    return
                }
                println(x)
            }
        """)

    def test_const_type_check(self) -> None:
        """Const value matches annotation."""
        check_ok("""
            const MAX: int = 100
        """)


# ── Type Display Tests ────────────────────────────────────────────


class TestTypeDisplay:
    """Test type_to_string produces correct output."""

    def test_primitive_display(self) -> None:
        assert type_to_string(INT_TYPE) == "int"
        assert type_to_string(FLOAT_TYPE) == "float"
        assert type_to_string(BOOL_TYPE) == "bool"
        assert type_to_string(STR_TYPE) == "str"
        assert type_to_string(CHAR_TYPE) == "char"
        assert type_to_string(UNIT_TYPE) == "unit"

    def test_list_display(self) -> None:
        assert type_to_string(ListType(element=INT_TYPE)) == "[int]"

    def test_map_display(self) -> None:
        assert type_to_string(MapType(key=STR_TYPE, value=INT_TYPE)) == "{str: int}"

    def test_tuple_display(self) -> None:
        assert type_to_string(TupleType(elements=[INT_TYPE, STR_TYPE])) == "(int, str)"

    def test_option_display(self) -> None:
        assert type_to_string(OptionType(inner=INT_TYPE)) == "Option[int]"

    def test_result_display(self) -> None:
        assert type_to_string(ResultType(ok=INT_TYPE, err=STR_TYPE)) == "Result[int, str]"

    def test_function_display(self) -> None:
        ft = FunctionType(params=[INT_TYPE, STR_TYPE], return_type=BOOL_TYPE)
        assert type_to_string(ft) == "(int, str) -> bool"


# ── Type Equality Tests ──────────────────────────────────────────


class TestTypeEquality:
    """Test type_equals function."""

    def test_same_primitives(self) -> None:
        assert type_equals(INT_TYPE, INT_TYPE)
        assert type_equals(STR_TYPE, STR_TYPE)

    def test_different_primitives(self) -> None:
        assert not type_equals(INT_TYPE, FLOAT_TYPE)
        assert not type_equals(STR_TYPE, BOOL_TYPE)

    def test_list_equality(self) -> None:
        assert type_equals(ListType(element=INT_TYPE), ListType(element=INT_TYPE))
        assert not type_equals(ListType(element=INT_TYPE), ListType(element=STR_TYPE))

    def test_tuple_equality(self) -> None:
        a = TupleType(elements=[INT_TYPE, STR_TYPE])
        b = TupleType(elements=[INT_TYPE, STR_TYPE])
        c = TupleType(elements=[INT_TYPE, INT_TYPE])
        assert type_equals(a, b)
        assert not type_equals(a, c)

    def test_struct_nominal(self) -> None:
        """Struct equality is nominal (by name)."""
        a = StructType(name="Foo", fields={"x": INT_TYPE})
        b = StructType(name="Foo", fields={"x": INT_TYPE})
        c = StructType(name="Bar", fields={"x": INT_TYPE})
        assert type_equals(a, b)
        assert not type_equals(a, c)

    def test_option_equality(self) -> None:
        assert type_equals(OptionType(inner=INT_TYPE), OptionType(inner=INT_TYPE))
        assert not type_equals(OptionType(inner=INT_TYPE), OptionType(inner=STR_TYPE))

    def test_result_equality(self) -> None:
        a = ResultType(ok=INT_TYPE, err=STR_TYPE)
        b = ResultType(ok=INT_TYPE, err=STR_TYPE)
        assert type_equals(a, b)


# ── Example Program Integration Tests ────────────────────────────


class TestExamplePrograms:
    """Test that all 5 canonical example programs pass type checking."""

    EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"

    def _check_file(self, path: Path) -> list[ZyraError]:
        """Parse and type-check a .zy file."""
        source = path.read_text(encoding="utf-8")
        tokens = Lexer(source, str(path)).tokenize()
        module = Parser(tokens, str(path)).parse()
        checker = TypeChecker()
        return checker.check(module)

    def test_01_hello_world(self) -> None:
        """Example 01 passes type checking."""
        errors = self._check_file(self.EXAMPLES_DIR / "01_hello_world.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"

    def test_02_fibonacci(self) -> None:
        """Example 02 passes type checking."""
        errors = self._check_file(self.EXAMPLES_DIR / "02_fibonacci.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"

    def test_03_generics_stack(self) -> None:
        """Example 03 passes type checking."""
        errors = self._check_file(self.EXAMPLES_DIR / "03_generics_stack.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"

    def test_04_error_handling(self) -> None:
        """Example 04 passes type checking."""
        errors = self._check_file(self.EXAMPLES_DIR / "04_error_handling.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"

    def test_05_modules_math_utils(self) -> None:
        """Example 05 math_utils passes type checking."""
        errors = self._check_file(self.EXAMPLES_DIR / "05_modules" / "math_utils.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"

    def test_05_modules_main(self) -> None:
        """Example 05 main passes type checking."""
        errors = self._check_file(self.EXAMPLES_DIR / "05_modules" / "main.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"
