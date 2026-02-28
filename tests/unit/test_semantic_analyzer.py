"""Tests for the Zyra semantic analyzer (Phase 3).

Covers: name resolution, scope management, mutability checking,
pattern binding, import validation, and all 5 example programs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pytest

from zyra.src.ast_nodes import (
    Expression,
    Module,
    SourceLocation,
    Statement,
)
from zyra.src.error_handler import ZyraError
from zyra.src.lexer import Lexer
from zyra.src.module_loader import ModuleLoader
from zyra.src.parser import Parser
from zyra.src.semantic_analyzer import SemanticAnalyzer


# ── Helpers ───────────────────────────────────────────────────────


def parse(source: str, filename: str = "<test>") -> Module:
    """Lex and parse a source string into a Module AST."""
    tokens = Lexer(source, filename).tokenize()
    return Parser(tokens, filename).parse()


def analyze(source: str) -> list[ZyraError]:
    """Parse and analyze a source string, returning errors."""
    module = parse(source)
    analyzer = SemanticAnalyzer()
    return analyzer.analyze(module)


def analyze_ok(source: str) -> None:
    """Assert that semantic analysis produces no errors."""
    errors = analyze(source)
    assert errors == [], f"Expected no errors, got: {[e.message for e in errors]}"


def analyze_errors(source: str) -> list[ZyraError]:
    """Assert that semantic analysis produces errors and return them."""
    errors = analyze(source)
    assert len(errors) > 0, "Expected errors but got none"
    return errors


def error_codes(errors: list[ZyraError]) -> list[str]:
    """Extract error codes from a list of errors."""
    return [e.code for e in errors]


def error_messages(errors: list[ZyraError]) -> list[str]:
    """Extract messages from a list of errors."""
    return [e.message for e in errors]


# ── Name Resolution Tests ─────────────────────────────────────────


class TestNameResolution:
    """Test that name lookups succeed or fail as expected."""

    def test_variable_in_scope(self) -> None:
        """let x = 1 followed by x resolves."""
        analyze_ok("""
            fn main() -> unit {
                let x = 42
                println(x)
            }
        """)

    def test_undefined_variable(self) -> None:
        """Using an undefined name produces E201."""
        errors = analyze_errors("""
            fn main() -> unit {
                println(y)
            }
        """)
        assert "E201" in error_codes(errors)
        assert any("'y'" in m for m in error_messages(errors))

    def test_function_resolves(self) -> None:
        """A function defined at module level is callable."""
        analyze_ok("""
            fn greet() -> unit {
                println("hello")
            }
            fn main() -> unit {
                greet()
            }
        """)

    def test_forward_reference(self) -> None:
        """Functions can call other functions defined later (forward declaration)."""
        analyze_ok("""
            fn a() -> unit {
                b()
            }
            fn b() -> unit {
                println("b")
            }
        """)

    def test_struct_name_resolves(self) -> None:
        """Struct names are accessible for initialization."""
        analyze_ok("""
            struct Point {
                x: float
                y: float
            }
            fn main() -> unit {
                let p = Point { x: 1.0, y: 2.0 }
            }
        """)

    def test_enum_name_resolves(self) -> None:
        """Enum type name resolves."""
        analyze_ok("""
            enum Color {
                Red
                Green
                Blue
            }
            fn main() -> unit {
                let c = Red
            }
        """)

    def test_type_alias_resolves(self) -> None:
        """Type alias name is defined at module level."""
        analyze_ok("""
            type Meters = float
            fn distance() -> Meters {
                42.0
            }
        """)

    def test_const_resolves(self) -> None:
        """Const name resolves in expressions."""
        analyze_ok("""
            const PI: float = 3.14159
            fn main() -> unit {
                println(PI)
            }
        """)

    def test_suggestion_for_typo(self) -> None:
        """Undefined name near a valid name suggests the correct one."""
        errors = analyze_errors("""
            fn main() -> unit {
                let count = 10
                println(coutn)
            }
        """)
        assert "E201" in error_codes(errors)
        # Should suggest 'count'.
        assert any("count" in e.hint for e in errors)

    def test_builtin_functions(self) -> None:
        """Built-in functions like println, len are available."""
        analyze_ok("""
            fn main() -> unit {
                println("hello")
                let x = len
            }
        """)

    def test_self_in_method(self) -> None:
        """self is available inside impl methods."""
        analyze_ok("""
            struct Foo {
                x: int
            }
            impl Foo {
                fn get_x(self) -> int {
                    self.x
                }
            }
        """)


# ── Shadowing Tests ───────────────────────────────────────────────


class TestShadowing:
    """Test nested-scope shadowing vs same-scope redefinition."""

    def test_nested_scope_shadow_ok(self) -> None:
        """Nested scope can shadow outer scope names."""
        analyze_ok("""
            fn main() -> unit {
                let x = 1
                if true {
                    let x = 2
                    println(x)
                }
                println(x)
            }
        """)

    def test_same_scope_redefinition_error(self) -> None:
        """Same-scope re-binding produces E202."""
        errors = analyze_errors("""
            fn main() -> unit {
                let x = 1
                let x = 2
            }
        """)
        assert "E202" in error_codes(errors)

    def test_function_scope_shadow_ok(self) -> None:
        """Function parameter can shadow module-level name."""
        analyze_ok("""
            let x = 1
            fn foo(x: int) -> int {
                x
            }
        """)

    def test_loop_scope_shadow_ok(self) -> None:
        """Loop binding can shadow outer variable."""
        analyze_ok("""
            fn main() -> unit {
                let i = 100
                for i in 0..10 {
                    println(i)
                }
            }
        """)


# ── Mutability Tests ──────────────────────────────────────────────


class TestMutability:
    """Test that assignment to immutable variables is rejected."""

    def test_assign_to_let_error(self) -> None:
        """Assignment to immutable let binding produces E203."""
        errors = analyze_errors("""
            fn main() -> unit {
                let x = 1
                x = 2
            }
        """)
        assert "E203" in error_codes(errors)

    def test_assign_to_let_mut_ok(self) -> None:
        """Assignment to mutable binding is fine."""
        analyze_ok("""
            fn main() -> unit {
                let mut x = 1
                x = 2
            }
        """)

    def test_assign_to_parameter_error(self) -> None:
        """Assignment to function parameter produces E204."""
        errors = analyze_errors("""
            fn foo(x: int) -> unit {
                x = 2
            }
        """)
        assert "E204" in error_codes(errors)

    def test_assign_to_const_error(self) -> None:
        """Assignment to const produces E203."""
        errors = analyze_errors("""
            const MAX: int = 100
            fn main() -> unit {
                MAX = 200
            }
        """)
        assert "E203" in error_codes(errors)

    def test_compound_assign_to_immutable_error(self) -> None:
        """Compound assignment (+=) to immutable let is an error."""
        errors = analyze_errors("""
            fn main() -> unit {
                let x = 1
                x += 2
            }
        """)
        assert "E203" in error_codes(errors)

    def test_compound_assign_to_mutable_ok(self) -> None:
        """Compound assignment to let mut is fine."""
        analyze_ok("""
            fn main() -> unit {
                let mut x = 1
                x += 2
            }
        """)

    def test_field_assign_on_mutable_ok(self) -> None:
        """Field assignment on a mutable variable is fine."""
        analyze_ok("""
            struct Point { x: float, y: float }
            fn main() -> unit {
                let mut p = Point { x: 0.0, y: 0.0 }
                p.x = 1.0
            }
        """)

    def test_field_assign_on_immutable_error(self) -> None:
        """Field assignment on immutable variable is an error."""
        errors = analyze_errors("""
            struct Point { x: float, y: float }
            fn main() -> unit {
                let p = Point { x: 0.0, y: 0.0 }
                p.x = 1.0
            }
        """)
        assert "E203" in error_codes(errors)


# ── Scope Kind Tests ──────────────────────────────────────────────


class TestScopeKinds:
    """Test that various constructs create proper scopes."""

    def test_function_body_new_scope(self) -> None:
        """Variables inside a function aren't visible outside."""
        errors = analyze_errors("""
            fn foo() -> unit {
                let inner = 42
            }
            fn main() -> unit {
                println(inner)
            }
        """)
        assert "E201" in error_codes(errors)

    def test_if_branch_new_scope(self) -> None:
        """Variables in if/else branches aren't visible outside."""
        errors = analyze_errors("""
            fn main() -> unit {
                if true {
                    let a = 1
                }
                println(a)
            }
        """)
        assert "E201" in error_codes(errors)

    def test_for_loop_new_scope(self) -> None:
        """For loop binding is scoped to the loop."""
        errors = analyze_errors("""
            fn main() -> unit {
                for i in 0..10 {
                    let temp = i
                }
                println(temp)
            }
        """)
        assert "E201" in error_codes(errors)

    def test_while_loop_new_scope(self) -> None:
        """While body is a new scope."""
        errors = analyze_errors("""
            fn main() -> unit {
                while true {
                    let w = 1
                    break
                }
                println(w)
            }
        """)
        assert "E201" in error_codes(errors)

    def test_match_arm_scope(self) -> None:
        """Match arm bindings are scoped to that arm."""
        errors = analyze_errors("""
            fn main() -> unit {
                match 42 {
                    x => println(x)
                }
                println(x)
            }
        """)
        assert "E201" in error_codes(errors)

    def test_match_arm_bindings_visible_in_body(self) -> None:
        """Pattern bindings are visible within their arm body."""
        analyze_ok("""
            fn main() -> unit {
                match Some(42) {
                    Some(val) => println(val)
                    None => println("none")
                }
            }
        """)

    def test_lambda_scope(self) -> None:
        """Lambda parameters are visible in the lambda body."""
        analyze_ok("""
            fn main() -> unit {
                let f = |x: int| x + 1
            }
        """)

    def test_lambda_captures_outer(self) -> None:
        """Lambda can reference names from enclosing scope."""
        analyze_ok("""
            fn main() -> unit {
                let y = 10
                let f = |x: int| x + y
            }
        """)

    def test_block_expression_scope(self) -> None:
        """Nested if block creates its own scope; inner vars not visible outside."""
        errors = analyze_errors("""
            fn main() -> unit {
                if true {
                    let inner = 42
                    println(inner)
                }
                println(inner)
            }
        """)
        assert "E201" in error_codes(errors)


# ── Control Flow Tests ────────────────────────────────────────────


class TestControlFlow:
    """Test break/continue validation."""

    def test_break_in_loop_ok(self) -> None:
        """break inside a loop is fine."""
        analyze_ok("""
            fn main() -> unit {
                loop {
                    break
                }
            }
        """)

    def test_break_outside_loop_error(self) -> None:
        """break outside a loop produces E208."""
        errors = analyze_errors("""
            fn main() -> unit {
                break
            }
        """)
        assert "E208" in error_codes(errors)

    def test_continue_outside_loop_error(self) -> None:
        """continue outside a loop produces E209."""
        errors = analyze_errors("""
            fn main() -> unit {
                continue
            }
        """)
        assert "E209" in error_codes(errors)

    def test_break_in_for_loop_ok(self) -> None:
        """break inside a for loop is fine."""
        analyze_ok("""
            fn main() -> unit {
                for i in 0..10 {
                    if i == 5 {
                        break
                    }
                }
            }
        """)

    def test_break_in_while_loop_ok(self) -> None:
        """break inside a while loop is fine."""
        analyze_ok("""
            fn main() -> unit {
                while true {
                    break
                }
            }
        """)


# ── Pattern Binding Tests ─────────────────────────────────────────


class TestPatternBinding:
    """Test that patterns correctly bind variables."""

    def test_tuple_destructure(self) -> None:
        """Tuple pattern binds component names."""
        analyze_ok("""
            fn main() -> unit {
                let (a, b) = (1, 2)
                println(a)
                println(b)
            }
        """)

    def test_enum_pattern_binding(self) -> None:
        """Enum pattern binds inner value."""
        analyze_ok("""
            fn main() -> unit {
                match Ok(42) {
                    Ok(val) => println(val)
                    Err(e) => println(e)
                }
            }
        """)

    def test_wildcard_no_binding(self) -> None:
        """Wildcard _ doesn't bind a name."""
        errors = analyze_errors("""
            fn main() -> unit {
                match 42 {
                    _ => println(_)
                }
            }
        """)
        assert "E201" in error_codes(errors)

    def test_nested_tuple_destructure(self) -> None:
        """Nested tuple patterns bind correctly."""
        analyze_ok("""
            fn main() -> unit {
                match Ok((1, 2)) {
                    Ok((a, b)) => println(a)
                    Err(e) => println(e)
                }
            }
        """)


# ── Import Tests ──────────────────────────────────────────────────


class TestImports:
    """Test use import validation."""

    def test_whole_module_import(self) -> None:
        """use module registers the module name."""
        analyze_ok("""
            use std.io
            fn main() -> unit {
                println("hello")
            }
        """)

    def test_named_import_validates_exports(self) -> None:
        """Named imports from a known module check exports."""
        source = "use math_utils.{add, multiply}\n"
        module = parse(source)

        # Create a fake math_utils module with exports.
        math_module = parse("""
            pub fn add(a: int, b: int) -> int { a + b }
            pub fn multiply(a: int, b: int) -> int { a * b }
        """, "math_utils")

        analyzer = SemanticAnalyzer()
        errors = analyzer.analyze_with_modules(module, {"math_utils": math_module})
        assert errors == [], f"Expected no errors, got: {[e.message for e in errors]}"

    def test_import_unexported_name_error(self) -> None:
        """Importing a non-pub name produces E207."""
        source = "use mymod.{secret}\n"
        module = parse(source)

        # Module with a private function.
        mymod = parse("""
            fn secret() -> unit { }
        """, "mymod")

        analyzer = SemanticAnalyzer()
        errors = analyzer.analyze_with_modules(module, {"mymod": mymod})
        assert any(e.code == "E207" for e in errors)


# ── Impl Block Tests ─────────────────────────────────────────────


class TestImplBlocks:
    """Test impl block semantics."""

    def test_impl_methods_have_scope(self) -> None:
        """Methods in impl blocks have their own scope."""
        analyze_ok("""
            struct Foo { x: int }
            impl Foo {
                fn new() -> Foo {
                    Foo { x: 0 }
                }
                fn get(self) -> int {
                    self.x
                }
            }
        """)

    def test_impl_generic(self) -> None:
        """Generic impl blocks work."""
        analyze_ok("""
            struct Stack[T] { items: [T] }
            impl[T] Stack[T] {
                fn new() -> Stack[T] {
                    Stack { items: [] }
                }
                fn push(self, item: T) -> Stack[T] {
                    Stack { items: self.items }
                }
            }
        """)

    def test_trait_impl(self) -> None:
        """impl Trait for Type works."""
        analyze_ok("""
            trait Printable {
                fn to_string(self) -> str
            }
            struct Foo { x: int }
            impl Printable for Foo {
                fn to_string(self) -> str {
                    "Foo"
                }
            }
        """)


# ── Module Loader Tests ──────────────────────────────────────────


class TestModuleLoader:
    """Test the module loader."""

    EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"

    def test_load_math_utils(self) -> None:
        """Loading 05_modules resolves math_utils."""
        base = self.EXAMPLES_DIR / "05_modules"
        if not base.exists():
            pytest.skip("examples/05_modules not found")

        main_src = (base / "main.zy").read_text()
        main_tokens = Lexer(main_src, str(base / "main.zy")).tokenize()
        main_module = Parser(main_tokens, str(base / "main.zy")).parse()

        loader = ModuleLoader(base)
        modules = loader.load_all(main_module)

        assert not loader.has_errors, f"Loader errors: {[e.message for e in loader.errors]}"
        assert "math_utils" in modules

    def test_nonexistent_module_error(self) -> None:
        """Loading a use for a non-existent file produces E206."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            src = 'use nonexistent\nfn main() -> unit { }'
            module = parse(src, str(Path(tmp) / "test.zy"))
            loader = ModuleLoader(Path(tmp))
            loader.load_all(module)
            assert loader.has_errors
            assert any(e.code == "E206" for e in loader.errors)

    def test_circular_import_detection(self) -> None:
        """Circular imports are detected with E205."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # a.zy imports b, b.zy imports a.
            (tmp_path / "a.zy").write_text("use b\nfn a_fn() -> unit { }\n")
            (tmp_path / "b.zy").write_text("use a\nfn b_fn() -> unit { }\n")

            a_src = (tmp_path / "a.zy").read_text()
            a_tokens = Lexer(a_src, str(tmp_path / "a.zy")).tokenize()
            a_module = Parser(a_tokens, str(tmp_path / "a.zy")).parse()

            loader = ModuleLoader(tmp_path)
            loader.load_all(a_module)
            assert loader.has_errors
            assert any(e.code == "E205" for e in loader.errors)


# ── Guard Statement Tests ─────────────────────────────────────────


class TestGuardStatement:
    """Test guard statement analysis."""

    def test_guard_ok(self) -> None:
        """Guard with valid condition."""
        analyze_ok("""
            fn check(x: int) -> unit {
                guard x > 0 else {
                    return
                }
                println(x)
            }
        """)


# ── Complex Expression Tests ──────────────────────────────────────


class TestComplexExpressions:
    """Test analysis of complex expression forms."""

    def test_pipe_expression(self) -> None:
        """Pipe expressions resolve names on both sides."""
        analyze_ok("""
            fn double(x: int) -> int { x * 2 }
            fn main() -> unit {
                let result = 5 |> double
            }
        """)

    def test_optional_chain(self) -> None:
        """Optional chain resolves the object name."""
        analyze_ok("""
            fn main() -> unit {
                let x = Some(42)
                let y = x?.value
            }
        """)

    def test_null_coalesce(self) -> None:
        """Null coalesce resolves both operands."""
        analyze_ok("""
            fn main() -> unit {
                let x = None
                let y = x ?? 42
            }
        """)

    def test_string_interpolation(self) -> None:
        """String interpolation resolves embedded names."""
        analyze_ok("""
            fn main() -> unit {
                let name = "world"
                println("hello {name}")
            }
        """)

    def test_range_expression(self) -> None:
        """Range endpoints resolve."""
        analyze_ok("""
            fn main() -> unit {
                let n = 10
                for i in 0..n {
                    println(i)
                }
            }
        """)


# ── Example Program Integration Tests ────────────────────────────


class TestExamplePrograms:
    """Test that all 5 canonical example programs pass semantic analysis."""

    EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"

    def _analyze_file(self, path: Path) -> list[ZyraError]:
        """Parse and analyze a .zy file."""
        source = path.read_text(encoding="utf-8")
        tokens = Lexer(source, str(path)).tokenize()
        module = Parser(tokens, str(path)).parse()
        analyzer = SemanticAnalyzer()
        return analyzer.analyze(module)

    def test_01_hello_world(self) -> None:
        """Example 01 passes semantic analysis."""
        errors = self._analyze_file(self.EXAMPLES_DIR / "01_hello_world.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"

    def test_02_fibonacci(self) -> None:
        """Example 02 passes semantic analysis."""
        errors = self._analyze_file(self.EXAMPLES_DIR / "02_fibonacci.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"

    def test_03_generics_stack(self) -> None:
        """Example 03 passes semantic analysis."""
        errors = self._analyze_file(self.EXAMPLES_DIR / "03_generics_stack.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"

    def test_04_error_handling(self) -> None:
        """Example 04 passes semantic analysis."""
        errors = self._analyze_file(self.EXAMPLES_DIR / "04_error_handling.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"

    def test_05_modules_math_utils(self) -> None:
        """Example 05 math_utils module passes semantic analysis."""
        errors = self._analyze_file(self.EXAMPLES_DIR / "05_modules" / "math_utils.zy")
        assert errors == [], f"Errors: {[e.message for e in errors]}"

    def test_05_modules_main(self) -> None:
        """Example 05 main module passes semantic analysis (with module loading)."""
        base = self.EXAMPLES_DIR / "05_modules"
        main_path = base / "main.zy"

        # First load modules.
        source = main_path.read_text(encoding="utf-8")
        tokens = Lexer(source, str(main_path)).tokenize()
        main_module = Parser(tokens, str(main_path)).parse()

        loader = ModuleLoader(base)
        available = loader.load_all(main_module)
        assert not loader.has_errors, f"Loader: {[e.message for e in loader.errors]}"

        # Remove the main module from available (it's being analyzed).
        available.pop(main_module.name, None)

        analyzer = SemanticAnalyzer()
        errors = analyzer.analyze_with_modules(main_module, available)
        assert errors == [], f"Errors: {[e.message for e in errors]}"
