"""Comprehensive test suite for the Zyra parser.

Covers: variable bindings, functions, operators, control flow, data structures,
error handling, modules, patterns, type expressions, error recovery,
AST serialization, and integration with all 5 example programs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pytest

from zyra.src.lexer import Lexer
from zyra.src.parser import Parser
from zyra.src.error_handler import ParseError
from zyra.src.ast_nodes import (
    Assignment,
    BinaryOp,
    Block,
    BoolLiteral,
    BreakStmt,
    Call,
    CharLiteral,
    ComposeExpr,
    ConstDef,
    ContinueStmt,
    EnumDef,
    EnumPattern,
    ErrorPropagate,
    Expression,
    ExpressionStmt,
    FieldAccess,
    FloatLiteral,
    ForLoop,
    FunctionDef,
    GuardStmt,
    Identifier,
    IfExpr,
    ImplBlock,
    IndexAccess,
    IntLiteral,
    Lambda,
    LetBinding,
    ListLiteral,
    Loop,
    MapLiteral,
    MatchArm,
    MatchExpr,
    MethodCall,
    Module,
    NullCoalesce,
    OptionalChain,
    OrPattern,
    PipeExpr,
    RangeExpr,
    RangePattern,
    ReturnStmt,
    SetLiteral,
    Spread,
    Statement,
    StringInterp,
    StringLiteral,
    StructDef,
    StructInit,
    TraitDef,
    TupleLiteral,
    TuplePattern,
    TypeAlias,
    TypeGeneric,
    TypeList,
    TypeMap,
    TypeName,
    TypeSet,
    TypeTuple,
    UnaryOp,
    UseImport,
    VariablePattern,
    WhileLoop,
    WildcardPattern,
)
from zyra.src.ast_serializer import to_json, from_json


# ── Helpers ────────────────────────────────────────────────────────

def parse(source: str) -> Module:
    """Lex + parse source and return the Module AST."""
    tokens = Lexer(source, "<test>").tokenize()
    return Parser(tokens, "<test>").parse()


def parse_stmt(source: str) -> Union[Statement, Expression]:
    """Parse source and return the first statement."""
    module = parse(source)
    assert len(module.statements) > 0, "no statements parsed"
    return module.statements[0]


def parse_expr(source: str) -> Expression:
    """Parse source expecting a single expression statement, return the expression."""
    stmt = parse_stmt(source)
    if isinstance(stmt, ExpressionStmt):
        assert stmt.expr is not None
        return stmt.expr
    if isinstance(stmt, Expression):
        return stmt
    raise AssertionError(f"expected expression, got {type(stmt).__name__}")


# ══════════════════════════════════════════════════════════════════
# VARIABLE BINDINGS
# ══════════════════════════════════════════════════════════════════

class TestLetBindings:
    """Test let binding parsing."""

    def test_simple_let(self) -> None:
        """let x = 5."""
        stmt = parse_stmt("let x = 5")
        assert isinstance(stmt, LetBinding)
        assert stmt.name == "x"
        assert not stmt.is_mutable
        assert isinstance(stmt.value, IntLiteral)
        assert stmt.value.value == 5

    def test_mutable_let(self) -> None:
        """let mut y = 10."""
        stmt = parse_stmt("let mut y = 10")
        assert isinstance(stmt, LetBinding)
        assert stmt.name == "y"
        assert stmt.is_mutable

    def test_typed_let(self) -> None:
        """let x: int = 5."""
        stmt = parse_stmt("let x: int = 5")
        assert isinstance(stmt, LetBinding)
        assert stmt.type_annotation is not None
        assert isinstance(stmt.type_annotation, TypeName)
        assert stmt.type_annotation.name == "int"

    def test_tuple_destructure(self) -> None:
        """let (a, b) = (1, 2)."""
        stmt = parse_stmt("let (a, b) = (1, 2)")
        assert isinstance(stmt, LetBinding)
        assert stmt.pattern is not None
        assert isinstance(stmt.pattern, TuplePattern)
        assert len(stmt.pattern.elements) == 2

    def test_string_value(self) -> None:
        """let name = 'hello'."""
        stmt = parse_stmt('let name = "hello"')
        assert isinstance(stmt, LetBinding)
        assert isinstance(stmt.value, StringLiteral)
        assert stmt.value.value == "hello"


# ══════════════════════════════════════════════════════════════════
# FUNCTIONS
# ══════════════════════════════════════════════════════════════════

class TestFunctions:
    """Test function definition parsing."""

    def test_simple_function(self) -> None:
        """fn add(a: int, b: int) -> int { a + b }."""
        stmt = parse_stmt("fn add(a: int, b: int) -> int { a + b }")
        assert isinstance(stmt, FunctionDef)
        assert stmt.name == "add"
        assert len(stmt.params) == 2
        assert stmt.params[0].name == "a"
        assert stmt.params[1].name == "b"
        assert isinstance(stmt.return_type, TypeName)
        assert stmt.return_type.name == "int"

    def test_pub_function(self) -> None:
        """pub fn greet() -> unit { }."""
        stmt = parse_stmt("pub fn greet() -> unit { }")
        assert isinstance(stmt, FunctionDef)
        assert stmt.is_pub

    def test_pure_function(self) -> None:
        """pure fn double(x: int) -> int { x * 2 }."""
        stmt = parse_stmt("pure fn double(x: int) -> int { x * 2 }")
        assert isinstance(stmt, FunctionDef)
        assert stmt.is_pure

    def test_default_parameter(self) -> None:
        """fn connect(host: str, port: int = 8080) -> unit { }."""
        stmt = parse_stmt('fn connect(host: str, port: int = 8080) -> unit { }')
        assert isinstance(stmt, FunctionDef)
        assert stmt.params[1].default is not None
        assert isinstance(stmt.params[1].default, IntLiteral)

    def test_variadic_parameter(self) -> None:
        """fn sum(nums: ..int) -> int { }."""
        stmt = parse_stmt("fn sum(..nums: int) -> int { 0 }")
        assert isinstance(stmt, FunctionDef)
        assert stmt.params[0].is_variadic

    def test_self_parameter(self) -> None:
        """fn method(self) -> int { 0 }."""
        src = """
impl Point {
  fn distance(self) -> int { 0 }
}
"""
        module = parse(src)
        impl = module.statements[0]
        assert isinstance(impl, ImplBlock)
        assert impl.methods[0].params[0].name == "self"

    def test_inferred_return(self) -> None:
        """fn double(x: int) { x * 2 } — no return annotation."""
        stmt = parse_stmt("fn double(x: int) { x * 2 }")
        assert isinstance(stmt, FunctionDef)
        assert stmt.return_type is None

    def test_generic_function(self) -> None:
        """fn first[T](items: [T]) -> T { }."""
        stmt = parse_stmt("fn first[T](items: [T]) -> T { 0 }")
        assert isinstance(stmt, FunctionDef)
        assert len(stmt.type_params) == 1
        assert stmt.type_params[0].name == "T"

    def test_bounded_generic(self) -> None:
        """fn show[T: Printable](x: T) -> unit { }."""
        stmt = parse_stmt("fn show[T: Printable](x: T) -> unit { }")
        assert isinstance(stmt, FunctionDef)
        assert stmt.type_params[0].bounds == ["Printable"]


# ══════════════════════════════════════════════════════════════════
# OPERATORS
# ══════════════════════════════════════════════════════════════════

class TestOperators:
    """Test operator precedence and parsing."""

    def test_addition(self) -> None:
        """1 + 2."""
        expr = parse_expr("1 + 2")
        assert isinstance(expr, BinaryOp)
        assert expr.operator == "+"

    def test_precedence_mul_over_add(self) -> None:
        """1 + 2 * 3 should be 1 + (2 * 3)."""
        expr = parse_expr("1 + 2 * 3")
        assert isinstance(expr, BinaryOp)
        assert expr.operator == "+"
        assert isinstance(expr.right, BinaryOp)
        assert expr.right.operator == "*"

    def test_precedence_power_right_assoc(self) -> None:
        """2 ** 3 ** 4 should be 2 ** (3 ** 4)."""
        expr = parse_expr("2 ** 3 ** 4")
        assert isinstance(expr, BinaryOp)
        assert expr.operator == "**"
        assert isinstance(expr.right, BinaryOp)
        assert expr.right.operator == "**"

    def test_parentheses(self) -> None:
        """(1 + 2) * 3."""
        expr = parse_expr("(1 + 2) * 3")
        assert isinstance(expr, BinaryOp)
        assert expr.operator == "*"
        assert isinstance(expr.left, BinaryOp)
        assert expr.left.operator == "+"

    def test_unary_minus(self) -> None:
        """-x."""
        expr = parse_expr("-x")
        assert isinstance(expr, UnaryOp)
        assert expr.operator == "-"
        assert isinstance(expr.operand, Identifier)

    def test_unary_not(self) -> None:
        """not flag."""
        expr = parse_expr("not flag")
        assert isinstance(expr, UnaryOp)
        assert expr.operator == "not"

    def test_logical_and_or(self) -> None:
        """a and b or c should be (a and b) or c."""
        expr = parse_expr("a and b or c")
        assert isinstance(expr, BinaryOp)
        assert expr.operator == "or"
        assert isinstance(expr.left, BinaryOp)
        assert expr.left.operator == "and"

    def test_comparison(self) -> None:
        """x == y."""
        expr = parse_expr("x == y")
        assert isinstance(expr, BinaryOp)
        assert expr.operator == "=="

    def test_pipe(self) -> None:
        """x |> f."""
        expr = parse_expr("x |> f")
        assert isinstance(expr, PipeExpr)

    def test_pipe_chain(self) -> None:
        """x |> f |> g should be (x |> f) |> g."""
        expr = parse_expr("x |> f |> g")
        assert isinstance(expr, PipeExpr)
        assert isinstance(expr.left, PipeExpr)

    def test_null_coalesce(self) -> None:
        """x ?? 0."""
        expr = parse_expr("x ?? 0")
        assert isinstance(expr, NullCoalesce)

    def test_error_propagation(self) -> None:
        """result!"""
        expr = parse_expr("result!")
        assert isinstance(expr, ErrorPropagate)

    def test_optional_chain(self) -> None:
        """x?.field."""
        expr = parse_expr("x?.field")
        assert isinstance(expr, OptionalChain)
        assert expr.field == "field"

    def test_range(self) -> None:
        """0..10."""
        expr = parse_expr("0..10")
        assert isinstance(expr, RangeExpr)
        assert not expr.inclusive

    def test_inclusive_range(self) -> None:
        """0..=10."""
        expr = parse_expr("0..=10")
        assert isinstance(expr, RangeExpr)
        assert expr.inclusive


# ══════════════════════════════════════════════════════════════════
# CONTROL FLOW
# ══════════════════════════════════════════════════════════════════

class TestControlFlow:
    """Test control flow parsing."""

    def test_if_else(self) -> None:
        """if x > 0 { 1 } else { 2 }."""
        expr = parse_expr("if x > 0 { 1 } else { 2 }")
        assert isinstance(expr, IfExpr)
        assert expr.else_body is not None

    def test_if_else_if(self) -> None:
        """if a { 1 } else if b { 2 } else { 3 }."""
        expr = parse_expr("if a { 1 } else if b { 2 } else { 3 }")
        assert isinstance(expr, IfExpr)
        assert len(expr.else_if_clauses) == 1
        assert expr.else_body is not None

    def test_match_expression(self) -> None:
        """match x { 0 => 1, _ => 2 }."""
        expr = parse_expr("match x { 0 => 1 _ => 2 }")
        assert isinstance(expr, MatchExpr)
        assert len(expr.arms) == 2

    def test_match_with_guard(self) -> None:
        """match x { n if n > 0 => n, _ => 0 }."""
        expr = parse_expr("match x { n if n > 0 => n _ => 0 }")
        assert isinstance(expr, MatchExpr)
        assert expr.arms[0].guard is not None

    def test_match_enum_pattern(self) -> None:
        """match r { Ok(v) => v, Err(e) => 0 }."""
        expr = parse_expr("match r { Ok(v) => v Err(e) => 0 }")
        assert isinstance(expr, MatchExpr)
        assert isinstance(expr.arms[0].pattern, EnumPattern)
        assert expr.arms[0].pattern.variant == "Ok"

    def test_match_or_pattern(self) -> None:
        """match x { 1 | 2 | 3 => true, _ => false }."""
        expr = parse_expr("match x { 1 | 2 | 3 => true _ => false }")
        assert isinstance(expr, MatchExpr)
        assert isinstance(expr.arms[0].pattern, OrPattern)
        assert len(expr.arms[0].pattern.patterns) == 3

    def test_for_loop_range(self) -> None:
        """for i in 0..10 { }."""
        stmt = parse_stmt("for i in 0..10 { }")
        assert isinstance(stmt, ForLoop)
        assert isinstance(stmt.binding, VariablePattern)

    def test_for_loop_labeled(self) -> None:
        """for:outer i in 0..10 { }."""
        stmt = parse_stmt("for:outer i in 0..10 { }")
        assert isinstance(stmt, ForLoop)
        assert stmt.label == "outer"

    def test_while_loop(self) -> None:
        """while x > 0 { }."""
        stmt = parse_stmt("while x > 0 { }")
        assert isinstance(stmt, WhileLoop)

    def test_infinite_loop(self) -> None:
        """loop { break }."""
        stmt = parse_stmt("loop { break }")
        assert isinstance(stmt, Loop)

    def test_break_with_label(self) -> None:
        """break:outer."""
        module = parse("loop { break:outer }")
        block = module.statements[0]
        assert isinstance(block, Loop)
        assert block.body is not None
        brk = block.body.statements[0]
        assert isinstance(brk, BreakStmt)
        assert brk.label == "outer"

    def test_return_with_value(self) -> None:
        """return 42."""
        module = parse("fn f() { return 42 }")
        fn = module.statements[0]
        assert isinstance(fn, FunctionDef)
        assert fn.body is not None
        ret = fn.body.statements[0]
        assert isinstance(ret, ReturnStmt)
        assert ret.value is not None

    def test_guard_statement(self) -> None:
        """guard x > 0 else { return }."""
        module = parse("fn f(x: int) { guard x > 0 else { return } }")
        fn = module.statements[0]
        assert isinstance(fn, FunctionDef)
        assert fn.body is not None
        guard = fn.body.statements[0]
        assert isinstance(guard, GuardStmt)


# ══════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════

class TestDataStructures:
    """Test struct, enum, trait, impl parsing."""

    def test_struct_def(self) -> None:
        """struct Point { x: float, y: float }."""
        stmt = parse_stmt("struct Point { x: float y: float }")
        assert isinstance(stmt, StructDef)
        assert stmt.name == "Point"
        assert len(stmt.fields) == 2

    def test_generic_struct(self) -> None:
        """struct Stack[T] { items: [T] }."""
        stmt = parse_stmt("struct Stack[T] { items: [T] }")
        assert isinstance(stmt, StructDef)
        assert len(stmt.type_params) == 1

    def test_enum_def(self) -> None:
        """enum Shape { Circle(radius: float) Rect(w: float, h: float) Point }."""
        stmt = parse_stmt("enum Shape { Circle(radius: float) Rect(w: float, h: float) Point }")
        assert isinstance(stmt, EnumDef)
        assert stmt.name == "Shape"
        assert len(stmt.variants) == 3
        assert len(stmt.variants[0].fields) == 1
        assert len(stmt.variants[2].fields) == 0

    def test_trait_def(self) -> None:
        """trait Printable { fn to_string(self) -> str { } }."""
        stmt = parse_stmt('trait Printable { fn to_string(self) -> str { "" } }')
        assert isinstance(stmt, TraitDef)
        assert stmt.name == "Printable"
        assert len(stmt.methods) == 1

    def test_impl_block(self) -> None:
        """impl Point { fn origin() -> Point { } }."""
        stmt = parse_stmt("impl Point { fn origin() -> Point { 0 } }")
        assert isinstance(stmt, ImplBlock)
        assert isinstance(stmt.target_type, TypeName)

    def test_impl_trait_for(self) -> None:
        """impl Printable for Point { fn to_string(self) -> str { } }."""
        stmt = parse_stmt('impl Printable for Point { fn to_string(self) -> str { "" } }')
        assert isinstance(stmt, ImplBlock)
        assert stmt.trait_name == "Printable"

    def test_struct_init(self) -> None:
        """Point { x: 1.0, y: 2.0 }."""
        expr = parse_expr("Point { x: 1.0, y: 2.0 }")
        assert isinstance(expr, StructInit)
        assert expr.struct_name == "Point"
        assert len(expr.fields) == 2

    def test_struct_update(self) -> None:
        """Point { ..p, x: 5.0 }."""
        expr = parse_expr("Point { ..p, x: 5.0 }")
        assert isinstance(expr, StructInit)
        assert expr.spread is not None


# ══════════════════════════════════════════════════════════════════
# ERROR HANDLING SYNTAX
# ══════════════════════════════════════════════════════════════════

class TestErrorHandling:
    """Test Result/Option syntax parsing."""

    def test_ok_construction(self) -> None:
        """Ok(42)."""
        expr = parse_expr("Ok(42)")
        assert isinstance(expr, Call)
        assert isinstance(expr.callee, Identifier)
        assert expr.callee.name == "Ok"

    def test_err_construction(self) -> None:
        """Err("bad")."""
        expr = parse_expr('Err("bad")')
        assert isinstance(expr, Call)

    def test_some_construction(self) -> None:
        """Some(5)."""
        expr = parse_expr("Some(5)")
        assert isinstance(expr, Call)

    def test_none_identifier(self) -> None:
        """None."""
        expr = parse_expr("None")
        assert isinstance(expr, Identifier)
        assert expr.name == "None"

    def test_error_propagation_chained(self) -> None:
        """validate(x)!"""
        expr = parse_expr("validate(x)!")
        assert isinstance(expr, ErrorPropagate)
        assert isinstance(expr.expr, Call)


# ══════════════════════════════════════════════════════════════════
# MODULE SYSTEM
# ══════════════════════════════════════════════════════════════════

class TestModuleSystem:
    """Test use import parsing."""

    def test_use_whole_module(self) -> None:
        """use math_utils."""
        stmt = parse_stmt("use math_utils")
        assert isinstance(stmt, UseImport)
        assert stmt.module_path == ["math_utils"]

    def test_use_named_imports(self) -> None:
        """use math_utils.{add, sub}."""
        stmt = parse_stmt("use math_utils.{add, sub}")
        assert isinstance(stmt, UseImport)
        assert stmt.names is not None
        assert len(stmt.names) == 2

    def test_use_aliased(self) -> None:
        """use math_utils as mu."""
        stmt = parse_stmt("use math_utils as mu")
        assert isinstance(stmt, UseImport)
        assert stmt.alias == "mu"

    def test_use_named_aliased(self) -> None:
        """use mod.{gcd as greatest}."""
        stmt = parse_stmt("use mod.{gcd as greatest}")
        assert isinstance(stmt, UseImport)
        assert stmt.names is not None
        assert stmt.names[0].alias == "greatest"

    def test_use_nested_path(self) -> None:
        """use std.io."""
        stmt = parse_stmt("use std.io")
        assert isinstance(stmt, UseImport)
        assert stmt.module_path == ["std", "io"]


# ══════════════════════════════════════════════════════════════════
# MISCELLANEOUS
# ══════════════════════════════════════════════════════════════════

class TestMisc:
    """Test type alias, const, literals, calls, lambdas, etc."""

    def test_type_alias(self) -> None:
        """type Name = str."""
        stmt = parse_stmt("type Name = str")
        assert isinstance(stmt, TypeAlias)
        assert stmt.name == "Name"

    def test_const_def(self) -> None:
        """const MAX: int = 100."""
        stmt = parse_stmt("const MAX: int = 100")
        assert isinstance(stmt, ConstDef)
        assert stmt.name == "MAX"

    def test_function_call(self) -> None:
        """println("hello")."""
        expr = parse_expr('println("hello")')
        assert isinstance(expr, Call)

    def test_method_call(self) -> None:
        """list.push(5)."""
        expr = parse_expr("list.push(5)")
        assert isinstance(expr, MethodCall)
        assert expr.method == "push"

    def test_field_access(self) -> None:
        """point.x."""
        expr = parse_expr("point.x")
        assert isinstance(expr, FieldAccess)
        assert expr.field == "x"

    def test_index_access(self) -> None:
        """list[0]."""
        expr = parse_expr("list[0]")
        assert isinstance(expr, IndexAccess)

    def test_lambda_simple(self) -> None:
        """|x: int| x * 2."""
        expr = parse_expr("|x: int| x * 2")
        assert isinstance(expr, Lambda)
        assert len(expr.params) == 1

    def test_lambda_block(self) -> None:
        """|x: int| { x * 2 }."""
        expr = parse_expr("|x: int| { x * 2 }")
        assert isinstance(expr, Lambda)
        assert isinstance(expr.body, Block)

    def test_string_interpolation(self) -> None:
        """"{x} + {y}"."""
        expr = parse_expr('"{x} + {y}"')
        assert isinstance(expr, StringInterp)
        assert len(expr.parts) >= 3  # x, " + ", y

    def test_list_literal(self) -> None:
        """[1, 2, 3]."""
        expr = parse_expr("[1, 2, 3]")
        assert isinstance(expr, ListLiteral)
        assert len(expr.elements) == 3

    def test_map_literal(self) -> None:
        """{"a": 1, "b": 2}."""
        expr = parse_expr('{"a": 1, "b": 2}')
        assert isinstance(expr, MapLiteral)
        assert len(expr.entries) == 2

    def test_set_literal(self) -> None:
        """{"a", "b"}."""
        expr = parse_expr('{"a", "b"}')
        assert isinstance(expr, SetLiteral)
        assert len(expr.elements) == 2

    def test_tuple_literal(self) -> None:
        """(1, 2, 3)."""
        expr = parse_expr("(1, 2, 3)")
        assert isinstance(expr, TupleLiteral)
        assert len(expr.elements) == 3

    def test_assignment(self) -> None:
        """x = 5."""
        stmt = parse_stmt("x = 5")
        assert isinstance(stmt, Assignment)
        assert stmt.operator is None

    def test_compound_assignment(self) -> None:
        """x += 5."""
        stmt = parse_stmt("x += 5")
        assert isinstance(stmt, Assignment)
        assert stmt.operator == "+="

    def test_named_argument(self) -> None:
        """connect(host: "localhost", port: 9090)."""
        expr = parse_expr('connect(host: "localhost", port: 9090)')
        assert isinstance(expr, Call)
        assert expr.arguments[0].name == "host"
        assert expr.arguments[1].name == "port"

    def test_chained_method_calls(self) -> None:
        """a.push(1).push(2)."""
        expr = parse_expr("a.push(1).push(2)")
        assert isinstance(expr, MethodCall)
        assert expr.method == "push"
        assert isinstance(expr.object, MethodCall)

    def test_pipe_with_call(self) -> None:
        """items |> filter(f) |> map(g)."""
        expr = parse_expr("items |> filter(f) |> map(g)")
        assert isinstance(expr, PipeExpr)


# ══════════════════════════════════════════════════════════════════
# TYPE EXPRESSIONS
# ══════════════════════════════════════════════════════════════════

class TestTypeExpressions:
    """Test type annotation parsing."""

    def test_simple_type(self) -> None:
        """int."""
        module = parse("let x: int = 5")
        stmt = module.statements[0]
        assert isinstance(stmt, LetBinding)
        assert isinstance(stmt.type_annotation, TypeName)
        assert stmt.type_annotation.name == "int"

    def test_list_type(self) -> None:
        """[int]."""
        module = parse("let x: [int] = [1]")
        stmt = module.statements[0]
        assert isinstance(stmt, LetBinding)
        assert isinstance(stmt.type_annotation, TypeList)

    def test_map_type(self) -> None:
        """{str: int}."""
        module = parse("let x: {str: int} = {}")
        stmt = module.statements[0]
        assert isinstance(stmt, LetBinding)
        assert isinstance(stmt.type_annotation, TypeMap)

    def test_set_type(self) -> None:
        """{str}."""
        module = parse('let x: {str} = {"a"}')
        stmt = module.statements[0]
        assert isinstance(stmt, LetBinding)
        assert isinstance(stmt.type_annotation, TypeSet)

    def test_tuple_type(self) -> None:
        """(int, str)."""
        module = parse('let x: (int, str) = (1, "a")')
        stmt = module.statements[0]
        assert isinstance(stmt, LetBinding)
        assert isinstance(stmt.type_annotation, TypeTuple)
        assert len(stmt.type_annotation.elements) == 2

    def test_generic_type(self) -> None:
        """Result[int, str]."""
        module = parse('let x: Result[int, str] = Ok(5)')
        stmt = module.statements[0]
        assert isinstance(stmt, LetBinding)
        assert isinstance(stmt.type_annotation, TypeGeneric)
        assert stmt.type_annotation.name == "Result"
        assert len(stmt.type_annotation.args) == 2

    def test_option_type(self) -> None:
        """Option[int]."""
        module = parse("let x: Option[int] = None")
        stmt = module.statements[0]
        assert isinstance(stmt, LetBinding)
        assert isinstance(stmt.type_annotation, TypeGeneric)
        assert stmt.type_annotation.name == "Option"


# ══════════════════════════════════════════════════════════════════
# AST SERIALIZATION
# ══════════════════════════════════════════════════════════════════

class TestSerialization:
    """Test AST JSON round-trip serialization."""

    def test_round_trip_simple(self) -> None:
        """Simple let binding round-trips."""
        module = parse("let x = 42")
        json_str = to_json(module)
        restored = from_json(json_str)
        json_str2 = to_json(restored)
        assert json_str == json_str2

    def test_round_trip_function(self) -> None:
        """Function definition round-trips."""
        module = parse("fn add(a: int, b: int) -> int { a + b }")
        json_str = to_json(module)
        restored = from_json(json_str)
        json_str2 = to_json(restored)
        assert json_str == json_str2

    def test_round_trip_complex(self) -> None:
        """Complex expression round-trips."""
        src = """
let x = 42
let y = x + 1
if y > 10 { println("big") } else { println("small") }
"""
        module = parse(src)
        json_str = to_json(module)
        restored = from_json(json_str)
        json_str2 = to_json(restored)
        assert json_str == json_str2

    def test_round_trip_match(self) -> None:
        """Match expression round-trips."""
        src = "match x { Ok(v) => v Err(e) => 0 }"
        module = parse(src)
        json_str = to_json(module)
        restored = from_json(json_str)
        json_str2 = to_json(restored)
        assert json_str == json_str2


# ══════════════════════════════════════════════════════════════════
# INTEGRATION: EXAMPLE PROGRAMS
# ══════════════════════════════════════════════════════════════════

class TestExamplePrograms:
    """Test that all 5 example programs parse without error."""

    EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"

    def _parse_file(self, path: Path) -> Module:
        """Read, lex, and parse a .zy file."""
        source = path.read_text(encoding="utf-8")
        tokens = Lexer(source, str(path)).tokenize()
        return Parser(tokens, str(path)).parse()

    def test_01_hello_world(self) -> None:
        """Example 01 parses successfully."""
        module = self._parse_file(self.EXAMPLES_DIR / "01_hello_world.zy")
        assert len(module.statements) > 0

    def test_02_fibonacci(self) -> None:
        """Example 02 parses successfully."""
        module = self._parse_file(self.EXAMPLES_DIR / "02_fibonacci.zy")
        assert len(module.statements) > 0

    def test_03_generics_stack(self) -> None:
        """Example 03 parses successfully."""
        module = self._parse_file(self.EXAMPLES_DIR / "03_generics_stack.zy")
        assert len(module.statements) > 0

    def test_04_error_handling(self) -> None:
        """Example 04 parses successfully."""
        module = self._parse_file(self.EXAMPLES_DIR / "04_error_handling.zy")
        assert len(module.statements) > 0

    def test_05_modules_math_utils(self) -> None:
        """Example 05 math_utils parses successfully."""
        module = self._parse_file(self.EXAMPLES_DIR / "05_modules" / "math_utils.zy")
        assert len(module.statements) > 0

    def test_05_modules_main(self) -> None:
        """Example 05 main parses successfully."""
        module = self._parse_file(self.EXAMPLES_DIR / "05_modules" / "main.zy")
        assert len(module.statements) > 0

    def test_01_serialization_round_trip(self) -> None:
        """Example 01 AST round-trips through JSON."""
        module = self._parse_file(self.EXAMPLES_DIR / "01_hello_world.zy")
        json1 = to_json(module)
        restored = from_json(json1)
        json2 = to_json(restored)
        assert json1 == json2

    def test_02_serialization_round_trip(self) -> None:
        """Example 02 AST round-trips through JSON."""
        module = self._parse_file(self.EXAMPLES_DIR / "02_fibonacci.zy")
        json1 = to_json(module)
        restored = from_json(json1)
        json2 = to_json(restored)
        assert json1 == json2
