"""Tree-walking interpreter for the Zyra programming language.

Executes a type-checked AST by walking the tree, evaluating expressions
bottom-up and executing statements in order. Maintains a lexical scope
chain via ``Environment`` objects and uses Python exceptions for control
flow signals (return, break, continue).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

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
    EnumVariant,
    EnumVariantInit,
    ErrorPropagate,
    Expression,
    ExpressionStmt,
    FieldAccess,
    FieldInit,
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
    LiteralPattern,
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
    Parameter,
    Pattern,
    PipeExpr,
    RangeExpr,
    RangePattern,
    RestPattern,
    ReturnStmt,
    SetLiteral,
    SourceLocation,
    Spread,
    Statement,
    StringInterp,
    StringLiteral,
    StructDef,
    StructInit,
    StructPattern,
    FieldPattern,
    TraitDef,
    TupleLiteral,
    TuplePattern,
    TypeAlias,
    TypeExpr,
    TypeGeneric,
    TypeName,
    UnaryOp,
    UseImport,
    VariablePattern,
    WhileLoop,
    WildcardPattern,
)
from zyra.src.error_handler import (
    ErrorCategory,
    SourceLocation as ErrSourceLocation,
    ZyraError,
)


# ── Control flow signals ─────────────────────────────────────────


class ReturnSignal(Exception):
    """Raised by return statements to unwind to the function boundary."""

    def __init__(self, value: Any = None) -> None:
        self.value = value
        super().__init__()


class BreakSignal(Exception):
    """Raised by break statements to exit a loop."""

    def __init__(self, label: Optional[str] = None) -> None:
        self.label = label
        super().__init__()


class ContinueSignal(Exception):
    """Raised by continue statements to skip to next iteration."""

    def __init__(self, label: Optional[str] = None) -> None:
        self.label = label
        super().__init__()


class PanicError(Exception):
    """Raised by panic() or runtime errors."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class ErrorPropagateSignal(Exception):
    """Raised by ! to propagate an Err value up the call stack."""

    def __init__(self, error: Any) -> None:
        self.error = error
        super().__init__()


# ── Runtime value types ──────────────────────────────────────────


@dataclass
class StructInstance:
    """Runtime representation of a struct value."""

    type_name: str
    fields: dict[str, Any]

    def __repr__(self) -> str:
        fields_str = ", ".join(f"{k}: {_display(v)}" for k, v in self.fields.items())
        return f"{self.type_name} {{ {fields_str} }}"


@dataclass
class EnumVariantValue:
    """Runtime representation of an enum variant value."""

    enum_name: str
    variant: str
    data: list[Any] = field(default_factory=list)

    def __repr__(self) -> str:
        if not self.data:
            return self.variant
        if len(self.data) == 1:
            return f"{self.variant}({_display(self.data[0])})"
        inner = ", ".join(_display(d) for d in self.data)
        return f"{self.variant}({inner})"


@dataclass
class ZyraFunction:
    """Runtime representation of a user-defined function."""

    name: str
    params: list[Parameter]
    body: Optional[Block]
    closure_env: Environment
    type_params: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"<fn {self.name}>"


@dataclass
class BuiltinFunction:
    """Runtime representation of a built-in function."""

    name: str
    func: Callable[..., Any]

    def __repr__(self) -> str:
        return f"<builtin {self.name}>"


@dataclass
class ComposedFunction:
    """Runtime representation of f >> g composition."""

    left: Any
    right: Any

    def __repr__(self) -> str:
        return f"<composed>"


# ── Display helper ───────────────────────────────────────────────


def _display(value: Any) -> str:
    """Convert a Zyra runtime value to its display string."""
    if value is None:
        return "unit"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        # Match common float display: no trailing zeros, but keep .0
        if value == int(value) and not math.isinf(value):
            return f"{value:.1f}"
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        inner = ", ".join(_display(v) for v in value)
        return f"[{inner}]"
    if isinstance(value, tuple):
        inner = ", ".join(_display(v) for v in value)
        return f"({inner})"
    if isinstance(value, dict):
        pairs = ", ".join(f"{_display(k)}: {_display(v)}" for k, v in value.items())
        return f"{{{pairs}}}"
    if isinstance(value, set):
        inner = ", ".join(_display(v) for v in sorted(value, key=str))
        return f"{{{inner}}}"
    if isinstance(value, StructInstance):
        return repr(value)
    if isinstance(value, EnumVariantValue):
        return repr(value)
    if isinstance(value, (ZyraFunction, BuiltinFunction, ComposedFunction)):
        return repr(value)
    return str(value)


# ── Environment ──────────────────────────────────────────────────


class Environment:
    """Lexical scope with variable bindings and mutability tracking."""

    def __init__(self, parent: Optional[Environment] = None) -> None:
        self._bindings: dict[str, Any] = {}
        self._mutable: set[str] = set()
        self.parent = parent

    def define(self, name: str, value: Any, *, mutable: bool = False) -> None:
        """Define a new variable in this scope."""
        self._bindings[name] = value
        if mutable:
            self._mutable.add(name)

    def get(self, name: str) -> Any:
        """Look up a variable by name, searching parent scopes."""
        if name in self._bindings:
            return self._bindings[name]
        if self.parent is not None:
            return self.parent.get(name)
        raise PanicError(f"undefined variable '{name}'")

    def has(self, name: str) -> bool:
        """Check if a variable exists in any scope."""
        if name in self._bindings:
            return True
        if self.parent is not None:
            return self.parent.has(name)
        return False

    def set(self, name: str, value: Any) -> None:
        """Assign to an existing variable (must be mutable)."""
        if name in self._bindings:
            if name not in self._mutable:
                raise PanicError(f"cannot assign to immutable variable '{name}'")
            self._bindings[name] = value
            return
        if self.parent is not None:
            self.parent.set(name, value)
            return
        raise PanicError(f"undefined variable '{name}'")

    def force_set(self, name: str, value: Any) -> None:
        """Set a variable without mutability check (for internal use)."""
        if name in self._bindings:
            self._bindings[name] = value
            return
        if self.parent is not None:
            self.parent.force_set(name, value)
            return
        raise PanicError(f"undefined variable '{name}'")


# ── Interpreter ──────────────────────────────────────────────────


class Interpreter:
    """Tree-walking interpreter for Zyra programs."""

    def __init__(self, *, capture_output: bool = False) -> None:
        self._global = Environment()
        self._env = self._global
        self._output: list[str] = []
        self._capture_output = capture_output
        # impl methods: {type_name: {method_name: ZyraFunction}}
        self._methods: dict[str, dict[str, ZyraFunction]] = {}
        # struct defs: {name: StructDef}
        self._struct_defs: dict[str, StructDef] = {}
        # enum defs: {name: EnumDef}
        self._enum_defs: dict[str, EnumDef] = {}
        # Already-loaded module names (avoids re-loading).
        self._loaded_modules: set[str] = set()
        self._register_builtins()

    @property
    def output(self) -> list[str]:
        """Return captured output lines."""
        return list(self._output)

    def run(self, module: Module) -> list[ZyraError]:
        """Execute a module. Returns runtime errors (empty on success)."""
        try:
            self._exec_module(module)
            return []
        except PanicError as e:
            loc = ErrSourceLocation(file="<runtime>", line=0, column=0,
                                    end_line=0, end_column=0)
            return [ZyraError(
                code="E500", category=ErrorCategory.RUNTIME,
                message=e.message, location=loc,
                source_line="", hint="check the error message",
            )]

    def _exec_module(self, module: Module) -> None:
        """Execute all top-level statements in a module."""
        # First pass: register declarations.
        for stmt in module.statements:
            self._register_declaration(stmt)

        # Second pass: execute non-declaration statements and find main.
        for stmt in module.statements:
            if isinstance(stmt, (StructDef, EnumDef, TraitDef, ImplBlock,
                                 TypeAlias)):
                continue
            if isinstance(stmt, UseImport):
                self._exec_use_import(stmt)
                continue
            if isinstance(stmt, FunctionDef):
                continue
            if isinstance(stmt, ConstDef):
                self._exec_const(stmt)
                continue
            self._exec_statement(stmt)

        # Call main() if it exists.
        if self._global.has("main"):
            main_fn = self._global.get("main")
            self._call_function(main_fn, [])

    def _register_declaration(self, stmt: Union[Statement, Expression]) -> None:
        """Register top-level declarations in the global environment."""
        if isinstance(stmt, FunctionDef):
            fn = ZyraFunction(
                name=stmt.name,
                params=stmt.params,
                body=stmt.body,
                closure_env=self._env,
                type_params=[tp.name for tp in stmt.type_params],
            )
            self._env.define(stmt.name, fn)

        elif isinstance(stmt, StructDef):
            self._struct_defs[stmt.name] = stmt

        elif isinstance(stmt, EnumDef):
            self._enum_defs[stmt.name] = stmt
            # Register variant constructors.
            for variant in stmt.variants:
                if variant.fields:
                    # Variant with data: register as constructor function.
                    self._register_enum_constructor(stmt.name, variant)
                else:
                    # Unit variant: register as a value.
                    self._env.define(
                        variant.name,
                        EnumVariantValue(enum_name=stmt.name,
                                         variant=variant.name),
                    )

        elif isinstance(stmt, ImplBlock):
            type_name = self._type_expr_name(stmt.target_type)
            if type_name not in self._methods:
                self._methods[type_name] = {}
            for method in stmt.methods:
                fn = ZyraFunction(
                    name=method.name,
                    params=method.params,
                    body=method.body,
                    closure_env=self._env,
                    type_params=[tp.name for tp in method.type_params],
                )
                self._methods[type_name][method.name] = fn

        elif isinstance(stmt, ConstDef):
            pass  # handled in second pass

        elif isinstance(stmt, UseImport):
            pass  # module loading handled externally

        elif isinstance(stmt, TraitDef):
            pass  # traits are type-level only

        elif isinstance(stmt, TypeAlias):
            pass  # type aliases are type-level only

    # ── Stdlib / Module Loading ────────────────────────────────────

    def _exec_use_import(self, stmt: UseImport) -> None:
        """Handle a ``use`` import statement.

        For ``use std.X`` paths the stdlib module is auto-loaded from
        ``zyra/stdlib/X.zy``.  For other paths the module must already
        be loaded via ``load_module`` / ``import_names``.
        """
        path = stmt.module_path
        if not path:
            return

        if path[0] == "std" and len(path) == 2:
            mod_name = path[1]
            self._load_stdlib_module(mod_name)

            if stmt.names:
                # use std.math.{sqrt, floor}
                mod_env = self._global.get(mod_name)
                if isinstance(mod_env, Environment):
                    for imp in stmt.names:
                        alias = imp.alias if imp.alias else imp.name
                        if mod_env.has(imp.name):
                            self._global.define(
                                alias, mod_env.get(imp.name)
                            )
            elif stmt.alias:
                # use std.math as m
                val = self._global.get(mod_name)
                self._global.define(stmt.alias, val)
            # else: use std.math  — module already registered as mod_name

    def _load_stdlib_module(self, mod_name: str) -> None:
        """Load a stdlib ``.zy`` file into the global environment.

        Resolves ``zyra/stdlib/<mod_name>.zy`` relative to the package
        root, parses it, and registers it as a module namespace.
        """
        if mod_name in self._loaded_modules:
            return

        self._loaded_modules.add(mod_name)

        # Resolve stdlib path relative to zyra package.
        stdlib_dir = Path(__file__).resolve().parent.parent / "stdlib"
        mod_path = stdlib_dir / f"{mod_name}.zy"

        if not mod_path.exists():
            raise PanicError(f"stdlib module not found: std.{mod_name}")

        source = mod_path.read_text(encoding="utf-8")

        from zyra.src.lexer import Lexer
        from zyra.src.parser import Parser

        tokens = Lexer(source, str(mod_path)).tokenize()
        mod_ast = Parser(tokens, str(mod_path)).parse()

        self.load_module(mod_name, mod_ast)

    def _register_enum_constructor(self, enum_name: str,
                                   variant: EnumVariant) -> None:
        """Register a data-carrying enum variant as a constructor function."""
        vname = variant.name
        nfields = len(variant.fields)

        def constructor(*args: Any) -> EnumVariantValue:
            return EnumVariantValue(enum_name=enum_name, variant=vname,
                                    data=list(args))

        self._env.define(
            vname,
            BuiltinFunction(name=vname, func=constructor),
        )

    def _type_expr_name(self, te: Optional[TypeExpr]) -> str:
        """Extract the base type name from a TypeExpr."""
        if isinstance(te, TypeName):
            return te.name
        if isinstance(te, TypeGeneric):
            return te.name
        return "<unknown>"

    def _try_static_type_name(self, expr: Optional[Expression]) -> Optional[str]:
        """If expr refers to a type name, return it; else None."""
        if isinstance(expr, Identifier):
            if expr.name in self._struct_defs or expr.name in self._enum_defs:
                return expr.name
            if expr.name in self._methods:
                return expr.name
        if isinstance(expr, IndexAccess) and isinstance(expr.object, Identifier):
            name = expr.object.name
            if name in self._struct_defs or name in self._enum_defs:
                return name
            if name in self._methods:
                return name
        return None

    # ── Statement execution ───────────────────────────────────────

    def _exec_statement(self, stmt: Union[Statement, Expression]) -> Any:
        """Execute a statement, returning its value (if expression-like)."""
        if isinstance(stmt, LetBinding):
            return self._exec_let(stmt)
        if isinstance(stmt, Assignment):
            return self._exec_assignment(stmt)
        if isinstance(stmt, ExpressionStmt):
            if stmt.expr is not None:
                return self._eval(stmt.expr)
            return None
        if isinstance(stmt, ReturnStmt):
            val = self._eval(stmt.value) if stmt.value else None
            raise ReturnSignal(val)
        if isinstance(stmt, BreakStmt):
            raise BreakSignal(stmt.label)
        if isinstance(stmt, ContinueStmt):
            raise ContinueSignal(stmt.label)
        if isinstance(stmt, ForLoop):
            return self._exec_for(stmt)
        if isinstance(stmt, WhileLoop):
            return self._exec_while(stmt)
        if isinstance(stmt, Loop):
            return self._exec_loop(stmt)
        if isinstance(stmt, GuardStmt):
            return self._exec_guard(stmt)
        if isinstance(stmt, FunctionDef):
            fn = ZyraFunction(
                name=stmt.name, params=stmt.params, body=stmt.body,
                closure_env=self._env,
                type_params=[tp.name for tp in stmt.type_params],
            )
            self._env.define(stmt.name, fn)
            return None
        if isinstance(stmt, StructDef):
            self._struct_defs[stmt.name] = stmt
            return None
        if isinstance(stmt, EnumDef):
            self._register_declaration(stmt)
            return None
        if isinstance(stmt, ImplBlock):
            self._register_declaration(stmt)
            return None
        if isinstance(stmt, ConstDef):
            self._exec_const(stmt)
            return None
        # Expression nodes used as statements.
        if isinstance(stmt, Expression):
            return self._eval(stmt)
        return None

    def _exec_let(self, node: LetBinding) -> None:
        """Execute a let binding."""
        value = self._eval(node.value) if node.value else None

        if node.name is not None:
            self._env.define(node.name, value, mutable=node.is_mutable)
        elif node.pattern is not None:
            self._bind_pattern(node.pattern, value, mutable=node.is_mutable)

    def _exec_assignment(self, node: Assignment) -> None:
        """Execute an assignment statement."""
        value = self._eval(node.value) if node.value else None
        target = node.target

        if node.operator is not None and target is not None and value is not None:
            # Compound assignment: +=, -=, *=, etc.
            current = self._eval(target)
            op = node.operator.rstrip("=")
            value = self._apply_binary_op(op, current, value)

        if isinstance(target, Identifier):
            self._env.set(target.name, value)
        elif isinstance(target, FieldAccess) and target.object is not None:
            obj = self._eval(target.object)
            if isinstance(obj, StructInstance):
                obj.fields[target.field] = value
            else:
                raise PanicError(f"cannot set field on {type(obj).__name__}")
        elif isinstance(target, IndexAccess) and target.object is not None:
            obj = self._eval(target.object)
            idx = self._eval(target.index) if target.index else None
            if isinstance(obj, list) and isinstance(idx, int):
                obj[idx] = value
            elif isinstance(obj, dict):
                obj[idx] = value
            else:
                raise PanicError("invalid index assignment target")
        else:
            raise PanicError("invalid assignment target")

    def _exec_const(self, node: ConstDef) -> None:
        """Execute a const definition."""
        value = self._eval(node.value) if node.value else None
        self._env.define(node.name, value)

    def _exec_for(self, node: ForLoop) -> None:
        """Execute a for loop."""
        iterable = self._eval(node.iterable) if node.iterable else []
        if not isinstance(iterable, (list, range)):
            raise PanicError(f"cannot iterate over {type(iterable).__name__}")

        for item in iterable:
            prev_env = self._env
            self._env = Environment(parent=prev_env)
            try:
                if node.binding is not None:
                    self._bind_pattern(node.binding, item)
                if node.body is not None:
                    self._exec_block(node.body)
            except BreakSignal as b:
                if b.label is None or b.label == node.label:
                    self._env = prev_env
                    break
                self._env = prev_env
                raise
            except ContinueSignal as c:
                if c.label is None or c.label == node.label:
                    self._env = prev_env
                    continue
                self._env = prev_env
                raise
            finally:
                self._env = prev_env

    def _exec_while(self, node: WhileLoop) -> None:
        """Execute a while loop."""
        while True:
            cond = self._eval(node.condition) if node.condition else False
            if not cond:
                break
            try:
                if node.body is not None:
                    self._exec_block(node.body)
            except BreakSignal:
                break
            except ContinueSignal:
                continue

    def _exec_loop(self, node: Loop) -> None:
        """Execute an infinite loop."""
        while True:
            try:
                if node.body is not None:
                    self._exec_block(node.body)
            except BreakSignal as b:
                if b.label is None or b.label == node.label:
                    break
                raise
            except ContinueSignal as c:
                if c.label is None or c.label == node.label:
                    continue
                raise

    def _exec_guard(self, node: GuardStmt) -> None:
        """Execute a guard statement."""
        cond = self._eval(node.condition) if node.condition else False
        if not cond:
            if node.else_body is not None:
                self._exec_block(node.else_body)

    def _exec_block(self, block: Block) -> Any:
        """Execute a block, returning the value of the last expression."""
        prev_env = self._env
        self._env = Environment(parent=prev_env)
        result: Any = None
        try:
            for i, stmt in enumerate(block.statements):
                is_last = i == len(block.statements) - 1
                if is_last and isinstance(stmt, Expression) and not isinstance(
                    stmt, (Block,)
                ):
                    result = self._eval(stmt)
                elif isinstance(stmt, ExpressionStmt):
                    if is_last and stmt.expr is not None:
                        result = self._eval(stmt.expr)
                    elif stmt.expr is not None:
                        self._eval(stmt.expr)
                else:
                    self._exec_statement(stmt)
        finally:
            self._env = prev_env
        return result

    # ── Expression evaluation ─────────────────────────────────────

    def _eval(self, expr: Optional[Expression]) -> Any:
        """Evaluate an expression, returning its runtime value."""
        if expr is None:
            return None

        if isinstance(expr, IntLiteral):
            return expr.value
        if isinstance(expr, FloatLiteral):
            return expr.value
        if isinstance(expr, BoolLiteral):
            return expr.value
        if isinstance(expr, StringLiteral):
            return expr.value
        if isinstance(expr, CharLiteral):
            return expr.value
        if isinstance(expr, StringInterp):
            return self._eval_string_interp(expr)
        if isinstance(expr, ListLiteral):
            return [self._eval(e) for e in expr.elements]
        if isinstance(expr, TupleLiteral):
            return tuple(self._eval(e) for e in expr.elements)
        if isinstance(expr, MapLiteral):
            return {self._eval(k): self._eval(v) for k, v in expr.entries}
        if isinstance(expr, SetLiteral):
            return {self._eval(e) for e in expr.elements}
        if isinstance(expr, Identifier):
            return self._env.get(expr.name)
        if isinstance(expr, BinaryOp):
            return self._eval_binary(expr)
        if isinstance(expr, UnaryOp):
            return self._eval_unary(expr)
        if isinstance(expr, Call):
            return self._eval_call(expr)
        if isinstance(expr, MethodCall):
            return self._eval_method_call(expr)
        if isinstance(expr, FieldAccess):
            return self._eval_field_access(expr)
        if isinstance(expr, IndexAccess):
            return self._eval_index_access(expr)
        if isinstance(expr, IfExpr):
            return self._eval_if(expr)
        if isinstance(expr, MatchExpr):
            return self._eval_match(expr)
        if isinstance(expr, Lambda):
            return self._eval_lambda(expr)
        if isinstance(expr, PipeExpr):
            return self._eval_pipe(expr)
        if isinstance(expr, ComposeExpr):
            return self._eval_compose(expr)
        if isinstance(expr, NullCoalesce):
            return self._eval_null_coalesce(expr)
        if isinstance(expr, ErrorPropagate):
            return self._eval_error_propagate(expr)
        if isinstance(expr, OptionalChain):
            return self._eval_optional_chain(expr)
        if isinstance(expr, StructInit):
            return self._eval_struct_init(expr)
        if isinstance(expr, EnumVariantInit):
            return self._eval_enum_variant_init(expr)
        if isinstance(expr, RangeExpr):
            return self._eval_range(expr)
        if isinstance(expr, Block):
            return self._exec_block(expr)
        if isinstance(expr, Spread):
            return self._eval(expr.expr)

        raise PanicError(f"unhandled expression type: {type(expr).__name__}")

    def _eval_string_interp(self, expr: StringInterp) -> str:
        """Evaluate string interpolation."""
        parts: list[str] = []
        for part in expr.parts:
            val = self._eval(part)
            parts.append(_display(val))
        return "".join(parts)

    def _eval_binary(self, expr: BinaryOp) -> Any:
        """Evaluate a binary operation."""
        # Short-circuit for logical operators.
        if expr.operator == "and":
            left = self._eval(expr.left)
            if not left:
                return left
            return self._eval(expr.right)
        if expr.operator == "or":
            left = self._eval(expr.left)
            if left:
                return left
            return self._eval(expr.right)

        left = self._eval(expr.left)
        right = self._eval(expr.right)
        return self._apply_binary_op(expr.operator, left, right)

    def _apply_binary_op(self, op: str, left: Any, right: Any) -> Any:
        """Apply a binary operator to two values."""
        if op == "+":
            if isinstance(left, str) and isinstance(right, str):
                return left + right
            if isinstance(left, list) and isinstance(right, list):
                return left + right
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if op == "/":
            if isinstance(left, int) and isinstance(right, int):
                if right == 0:
                    raise PanicError("division by zero")
                return left / right
            if right == 0 or right == 0.0:
                raise PanicError("division by zero")
            return left / right
        if op == "//":
            if right == 0:
                raise PanicError("division by zero")
            return left // right
        if op == "%":
            if right == 0:
                raise PanicError("modulo by zero")
            return left % right
        if op == "**":
            return left ** right
        if op == "==":
            return self._values_equal(left, right)
        if op == "!=":
            return not self._values_equal(left, right)
        if op == "<":
            return left < right
        if op == "<=":
            return left <= right
        if op == ">":
            return left > right
        if op == ">=":
            return left >= right
        if op == "|":
            return left | right
        if op == "&":
            return left & right
        if op == "^":
            return left ^ right
        if op == "<<":
            return left << right
        if op == ">>":
            return left >> right
        if op == "++":
            return str(left) + str(right)
        raise PanicError(f"unknown operator '{op}'")

    def _values_equal(self, a: Any, b: Any) -> bool:
        """Check equality of two Zyra values."""
        if isinstance(a, EnumVariantValue) and isinstance(b, EnumVariantValue):
            return (a.variant == b.variant
                    and len(a.data) == len(b.data)
                    and all(self._values_equal(x, y)
                            for x, y in zip(a.data, b.data)))
        if isinstance(a, StructInstance) and isinstance(b, StructInstance):
            if a.type_name != b.type_name:
                return False
            return all(
                self._values_equal(a.fields.get(k), b.fields.get(k))
                for k in a.fields
            )
        return bool(a == b)

    def _eval_unary(self, expr: UnaryOp) -> Any:
        """Evaluate a unary operation."""
        val = self._eval(expr.operand)
        if expr.operator == "-":
            return -val
        if expr.operator == "not":
            return not val
        if expr.operator == "~":
            return ~val
        raise PanicError(f"unknown unary operator '{expr.operator}'")

    def _eval_call(self, expr: Call) -> Any:
        """Evaluate a function call."""
        # Handle Type.method() static calls (e.g. Stack[int].new()).
        if isinstance(expr.callee, FieldAccess):
            obj_expr = expr.callee.object
            method_name = expr.callee.field
            # Check for Type.method() pattern.
            type_name: Optional[str] = None
            if isinstance(obj_expr, Identifier):
                type_name = obj_expr.name
            elif isinstance(obj_expr, IndexAccess) and isinstance(
                obj_expr.object, Identifier
            ):
                type_name = obj_expr.object.name

            if type_name is not None and type_name in self._methods:
                methods = self._methods[type_name]
                if method_name in methods:
                    fn = methods[method_name]
                    # Static call: no self argument.
                    if not fn.params or fn.params[0].name != "self":
                        args = [self._eval(a.value) for a in expr.arguments]
                        return self._call_function(fn, args)

        callee = self._eval(expr.callee)
        args = [self._eval(a.value) for a in expr.arguments]
        return self._call_function(callee, args)

    def _eval_method_call(self, expr: MethodCall) -> Any:
        """Evaluate a method call on an object."""
        # Check for static type method calls: Type.method() or Type[T].method()
        static_type = self._try_static_type_name(expr.object)
        if static_type is not None and static_type in self._methods:
            methods = self._methods[static_type]
            if expr.method in methods:
                fn = methods[expr.method]
                if not fn.params or fn.params[0].name != "self":
                    args = [self._eval(a.value) for a in expr.arguments]
                    return self._call_function(fn, args)

        obj = self._eval(expr.object)
        args = [self._eval(a.value) for a in expr.arguments]
        method_name = expr.method

        # Module namespace: math_utils.abs(-7) calls abs from the module env.
        if isinstance(obj, Environment):
            if obj.has(method_name):
                func = obj.get(method_name)
                return self._call_function(func, args)
            raise PanicError(f"module has no export '{method_name}'")

        # Look up impl methods.
        type_name = self._runtime_type_name(obj)
        if type_name in self._methods:
            methods = self._methods[type_name]
            if method_name in methods:
                fn = methods[method_name]
                return self._call_function(fn, [obj] + args)

        # Built-in methods on types.
        return self._call_builtin_method(obj, method_name, args)

    def _call_builtin_method(self, obj: Any, method: str,
                             args: list[Any]) -> Any:
        """Handle built-in methods on collection types."""
        # Result methods.
        if isinstance(obj, EnumVariantValue):
            if method == "ok":
                if obj.variant == "Ok" and obj.data:
                    return EnumVariantValue(
                        enum_name="Option", variant="Some", data=[obj.data[0]]
                    )
                return EnumVariantValue(
                    enum_name="Option", variant="None", data=[]
                )

        # List methods.
        if isinstance(obj, list):
            if method == "len":
                return len(obj)
            if method == "push":
                return obj + [args[0]]
            if method == "pop":
                if not obj:
                    raise PanicError("pop from empty list")
                return obj[:-1]
            if method == "contains":
                return args[0] in obj
            if method == "sort":
                return sorted(obj)
            if method == "reverse":
                return list(reversed(obj))
            if method == "map":
                return [self._call_function(args[0], [x]) for x in obj]
            if method == "filter":
                return [x for x in obj if self._call_function(args[0], [x])]

        # String methods.
        if isinstance(obj, str):
            if method == "len":
                return len(obj)
            if method == "contains":
                return args[0] in obj
            if method == "split":
                return obj.split(args[0] if args else " ")
            if method == "trim":
                return obj.strip()
            if method == "to_upper":
                return obj.upper()
            if method == "to_lower":
                return obj.lower()
            if method == "starts_with":
                return obj.startswith(args[0])
            if method == "ends_with":
                return obj.endswith(args[0])

        # Map methods.
        if isinstance(obj, dict):
            if method == "len":
                return len(obj)
            if method == "keys":
                return list(obj.keys())
            if method == "values":
                return list(obj.values())
            if method == "contains":
                return args[0] in obj
            if method == "get":
                val = obj.get(args[0])
                if val is not None:
                    return EnumVariantValue(
                        enum_name="Option", variant="Some", data=[val]
                    )
                return EnumVariantValue(
                    enum_name="Option", variant="None", data=[]
                )

        raise PanicError(f"no method '{method}' on type '{self._runtime_type_name(obj)}'")

    def _runtime_type_name(self, obj: Any) -> str:
        """Get the Zyra type name for a runtime value."""
        if isinstance(obj, StructInstance):
            return obj.type_name
        if isinstance(obj, EnumVariantValue):
            return obj.enum_name
        if isinstance(obj, bool):
            return "bool"
        if isinstance(obj, int):
            return "int"
        if isinstance(obj, float):
            return "float"
        if isinstance(obj, str):
            return "str"
        if isinstance(obj, list):
            return "list"
        if isinstance(obj, dict):
            return "map"
        if isinstance(obj, tuple):
            return "tuple"
        if isinstance(obj, set):
            return "set"
        return "<unknown>"

    def _eval_field_access(self, expr: FieldAccess) -> Any:
        """Evaluate field access on a struct or module namespace."""
        obj = self._eval(expr.object)
        if isinstance(obj, StructInstance):
            if expr.field in obj.fields:
                return obj.fields[expr.field]
            raise PanicError(
                f"struct '{obj.type_name}' has no field '{expr.field}'"
            )
        if isinstance(obj, dict):
            return obj.get(expr.field)
        # Module namespace (stored as dict-like env).
        if isinstance(obj, Environment):
            return obj.get(expr.field)
        raise PanicError(f"cannot access field '{expr.field}' on {type(obj).__name__}")

    def _eval_index_access(self, expr: IndexAccess) -> Any:
        """Evaluate index access on a list, map, or string."""
        obj = self._eval(expr.object)
        index = self._eval(expr.index)

        if isinstance(obj, list):
            if isinstance(index, range):
                return obj[index.start:index.stop]
            if isinstance(index, int):
                if index < 0 or index >= len(obj):
                    raise PanicError(
                        f"index {index} out of bounds (len={len(obj)})"
                    )
                return obj[index]
        if isinstance(obj, str):
            if isinstance(index, range):
                return obj[index.start:index.stop]
            if isinstance(index, int):
                if index < 0 or index >= len(obj):
                    raise PanicError(
                        f"index {index} out of bounds (len={len(obj)})"
                    )
                return obj[index]
        if isinstance(obj, dict):
            if index in obj:
                return obj[index]
            raise PanicError(f"key not found in map")
        if isinstance(obj, tuple):
            if isinstance(index, int):
                return obj[index]
        raise PanicError(f"cannot index {type(obj).__name__}")

    def _eval_if(self, expr: IfExpr) -> Any:
        """Evaluate an if expression."""
        cond = self._eval(expr.condition)
        if cond:
            if expr.then_body is not None:
                return self._exec_block(expr.then_body)
            return None

        for elif_cond, elif_body in expr.else_if_clauses:
            if self._eval(elif_cond):
                return self._exec_block(elif_body)

        if expr.else_body is not None:
            return self._exec_block(expr.else_body)
        return None

    def _eval_match(self, expr: MatchExpr) -> Any:
        """Evaluate a match expression."""
        subject = self._eval(expr.subject)

        for arm in expr.arms:
            if arm.pattern is None:
                continue
            bindings: dict[str, Any] = {}
            if self._match_pattern(arm.pattern, subject, bindings):
                # Check guard.
                if arm.guard is not None:
                    prev_env = self._env
                    self._env = Environment(parent=prev_env)
                    for name, val in bindings.items():
                        self._env.define(name, val)
                    guard_ok = self._eval(arm.guard)
                    self._env = prev_env
                    if not guard_ok:
                        continue

                # Execute arm body.
                prev_env = self._env
                self._env = Environment(parent=prev_env)
                for name, val in bindings.items():
                    self._env.define(name, val)
                try:
                    result = self._eval(arm.body)
                finally:
                    self._env = prev_env
                return result

        raise PanicError("non-exhaustive match")

    def _eval_lambda(self, expr: Lambda) -> ZyraFunction:
        """Evaluate a lambda expression, creating a closure."""
        return ZyraFunction(
            name="<lambda>",
            params=expr.params,
            body=Block(statements=[
                ExpressionStmt(expr=expr.body)
            ]) if not isinstance(expr.body, Block) else expr.body,
            closure_env=self._env,
        )

    def _eval_pipe(self, expr: PipeExpr) -> Any:
        """Evaluate a pipe expression: value |> function.

        If the right side is a Call expression, prepend the piped value
        as the first argument.  When the parser produces
        ``value |> call() == x`` (BinaryOp wrapping a Call on the left),
        we pipe into the call, then apply the binary operator.
        """
        value = self._eval(expr.left)
        rhs = expr.right
        if isinstance(rhs, Call) and rhs.callee is not None:
            callee = self._eval(rhs.callee)
            args = [value] + [self._eval(a.value) for a in rhs.arguments]
            return self._call_function(callee, args)
        # Handle: value |> func() op rhs  →  (value |> func()) op rhs
        if isinstance(rhs, BinaryOp) and isinstance(rhs.left, Call):
            call_node = rhs.left
            callee = self._eval(call_node.callee)
            args = [value] + [self._eval(a.value) for a in call_node.arguments]
            left_result = self._call_function(callee, args)
            right_result = self._eval(rhs.right)
            return self._apply_binary_op(rhs.operator, left_result, right_result)
        if isinstance(rhs, Identifier):
            func = self._eval(rhs)
            return self._call_function(func, [value])
        func = self._eval(rhs)
        return self._call_function(func, [value])

    def _eval_compose(self, expr: ComposeExpr) -> ComposedFunction:
        """Evaluate function composition: f >> g."""
        left = self._eval(expr.left)
        right = self._eval(expr.right)
        return ComposedFunction(left=left, right=right)

    def _eval_null_coalesce(self, expr: NullCoalesce) -> Any:
        """Evaluate null coalescing: opt ?? default."""
        value = self._eval(expr.left)
        # Option: Some(x) -> x, None -> default.
        if isinstance(value, EnumVariantValue):
            if value.variant == "Some" and value.data:
                return value.data[0]
            if value.variant == "None":
                return self._eval(expr.right)
        if value is None:
            return self._eval(expr.right)
        return value

    def _eval_error_propagate(self, expr: ErrorPropagate) -> Any:
        """Evaluate error propagation: expr!"""
        value = self._eval(expr.expr)
        if isinstance(value, EnumVariantValue):
            if value.variant == "Ok" and value.data:
                return value.data[0]
            if value.variant == "Err":
                raise ErrorPropagateSignal(value)
        raise PanicError("! used on non-Result value")

    def _eval_optional_chain(self, expr: OptionalChain) -> Any:
        """Evaluate optional chaining: obj?.field."""
        obj = self._eval(expr.object)
        if isinstance(obj, EnumVariantValue):
            if obj.variant == "None":
                return EnumVariantValue(
                    enum_name="Option", variant="None", data=[]
                )
            if obj.variant == "Some" and obj.data:
                inner = obj.data[0]
                if isinstance(inner, StructInstance) and expr.field in inner.fields:
                    return EnumVariantValue(
                        enum_name="Option", variant="Some",
                        data=[inner.fields[expr.field]],
                    )
        if obj is None:
            return None
        if isinstance(obj, StructInstance):
            return obj.fields.get(expr.field)
        return None

    def _eval_struct_init(self, expr: StructInit) -> StructInstance:
        """Evaluate struct instantiation."""
        fields: dict[str, Any] = {}
        # Start with spread values if present.
        if expr.spread is not None:
            spread_val = self._eval(expr.spread)
            if isinstance(spread_val, StructInstance):
                fields.update(spread_val.fields)
        # Override with explicit field values.
        for fi in expr.fields:
            fields[fi.name] = self._eval(fi.value)
        return StructInstance(type_name=expr.struct_name, fields=fields)

    def _eval_enum_variant_init(self, expr: EnumVariantInit) -> EnumVariantValue:
        """Evaluate enum variant construction."""
        data = [self._eval(f) for f in expr.fields]
        enum_name = expr.enum_name or self._find_enum_for_variant(expr.variant)
        return EnumVariantValue(enum_name=enum_name, variant=expr.variant,
                                 data=data)

    def _find_enum_for_variant(self, variant: str) -> str:
        """Find which enum a variant belongs to."""
        for ename, edef in self._enum_defs.items():
            for v in edef.variants:
                if v.name == variant:
                    return ename
        # Built-in Option/Result.
        if variant in ("Some", "None"):
            return "Option"
        if variant in ("Ok", "Err"):
            return "Result"
        return "<unknown>"

    def _eval_range(self, expr: RangeExpr) -> range:
        """Evaluate a range expression."""
        start = self._eval(expr.start) if expr.start else 0
        end = self._eval(expr.end) if expr.end else 0
        if expr.inclusive:
            return range(start, end + 1)
        return range(start, end)

    # ── Function calling ──────────────────────────────────────────

    def _call_function(self, callee: Any, args: list[Any]) -> Any:
        """Call a function value with arguments."""
        if isinstance(callee, BuiltinFunction):
            return callee.func(*args)

        if isinstance(callee, ZyraFunction):
            prev_env = self._env
            self._env = Environment(parent=callee.closure_env)
            try:
                # Bind parameters.
                for i, param in enumerate(callee.params):
                    if param.name == "self":
                        self._env.define("self", args[i] if i < len(args) else None)
                    elif i < len(args):
                        self._env.define(param.name, args[i])
                    elif param.default is not None:
                        # Save/restore env for default eval in closure scope.
                        self._env.define(param.name, self._eval(param.default))
                    else:
                        self._env.define(param.name, None)

                # Execute body.
                result: Any = None
                if callee.body is not None:
                    result = self._exec_block(callee.body)
            except ReturnSignal as r:
                result = r.value
            except ErrorPropagateSignal as ep:
                # Re-wrap as Err and return.
                self._env = prev_env
                return ep.error
            finally:
                self._env = prev_env
            return result

        if isinstance(callee, ComposedFunction):
            mid = self._call_function(callee.left, args)
            return self._call_function(callee.right, [mid])

        raise PanicError(f"'{_display(callee)}' is not callable")

    # ── Pattern matching ──────────────────────────────────────────

    def _match_pattern(self, pattern: Pattern, value: Any,
                       bindings: dict[str, Any]) -> bool:
        """Try to match a pattern against a value, collecting bindings."""
        if isinstance(pattern, WildcardPattern):
            return True

        if isinstance(pattern, VariablePattern):
            # Check if the name is a known enum variant (unit variant).
            if self._env.has(pattern.name):
                known = self._env.get(pattern.name)
                if isinstance(known, EnumVariantValue) and not known.data:
                    # Match by variant name, don't bind.
                    if isinstance(value, EnumVariantValue):
                        return value.variant == known.variant
                    return False
            bindings[pattern.name] = value
            return True

        if isinstance(pattern, LiteralPattern):
            lit_val = self._eval(pattern.value)
            return self._values_equal(lit_val, value)

        if isinstance(pattern, TuplePattern):
            if not isinstance(value, tuple):
                return False
            if len(pattern.elements) != len(value):
                return False
            return all(
                self._match_pattern(p, v, bindings)
                for p, v in zip(pattern.elements, value)
            )

        if isinstance(pattern, EnumPattern):
            if not isinstance(value, EnumVariantValue):
                return False
            if pattern.variant != value.variant:
                return False
            if not pattern.fields:
                return True
            if len(pattern.fields) != len(value.data):
                return False
            return all(
                self._match_pattern(p, v, bindings)
                for p, v in zip(pattern.fields, value.data)
            )

        if isinstance(pattern, StructPattern):
            if not isinstance(value, StructInstance):
                return False
            for fp in pattern.fields:
                if fp.name not in value.fields:
                    return False
                fval = value.fields[fp.name]
                if fp.pattern is not None:
                    if not self._match_pattern(fp.pattern, fval, bindings):
                        return False
                else:
                    bindings[fp.name] = fval
            return True

        if isinstance(pattern, OrPattern):
            for p in pattern.patterns:
                trial: dict[str, Any] = {}
                if self._match_pattern(p, value, trial):
                    bindings.update(trial)
                    return True
            return False

        if isinstance(pattern, RangePattern):
            start = self._eval(pattern.start) if pattern.start else None
            end = self._eval(pattern.end) if pattern.end else None
            if start is not None and end is not None:
                if pattern.inclusive:
                    return bool(start <= value <= end)
                return bool(start <= value < end)
            return False

        if isinstance(pattern, RestPattern):
            # Rest pattern in list destructuring.
            if pattern.name is not None:
                bindings[pattern.name] = value
            return True

        return False

    def _bind_pattern(self, pattern: Pattern, value: Any, *,
                      mutable: bool = False) -> None:
        """Bind variables from a pattern match into the current environment."""
        bindings: dict[str, Any] = {}
        if self._match_pattern(pattern, value, bindings):
            for name, val in bindings.items():
                self._env.define(name, val, mutable=mutable)
        else:
            raise PanicError("pattern match failed in let binding")

    # ── Built-in functions ────────────────────────────────────────

    def _register_builtins(self) -> None:
        """Register all built-in functions."""
        def _println(*args: Any) -> None:
            text = " ".join(_display(a) for a in args)
            if self._capture_output:
                self._output.append(text)
            else:
                print(text)

        def _print(*args: Any) -> None:
            text = " ".join(_display(a) for a in args)
            if self._capture_output:
                self._output.append(text)
            else:
                print(text, end="")

        def _len(obj: Any) -> int:
            if isinstance(obj, (list, str, dict, set, tuple)):
                return len(obj)
            raise PanicError(f"len() not supported for {type(obj).__name__}")

        def _range_fn(*args: Any) -> range:
            if len(args) == 1:
                return range(args[0])
            if len(args) == 2:
                return range(args[0], args[1])
            if len(args) == 3:
                return range(args[0], args[1], args[2])
            raise PanicError("range() expects 1-3 arguments")

        def _str_convert(val: Any) -> str:
            return _display(val)

        def _int_convert(val: Any) -> int:
            if isinstance(val, float):
                return int(val)
            if isinstance(val, str):
                return int(val)
            if isinstance(val, bool):
                return 1 if val else 0
            if isinstance(val, int):
                return val
            raise PanicError(f"cannot convert {type(val).__name__} to int")

        def _float_convert(val: Any) -> float:
            if isinstance(val, int):
                return float(val)
            if isinstance(val, str):
                return float(val)
            if isinstance(val, float):
                return val
            raise PanicError(f"cannot convert {type(val).__name__} to float")

        def _abs(x: Any) -> Any:
            return abs(x)

        def _min_fn(a: Any, b: Any) -> Any:
            return min(a, b)

        def _max_fn(a: Any, b: Any) -> Any:
            return max(a, b)

        def _panic(msg: Any) -> None:
            raise PanicError(_display(msg))

        def _type_of(val: Any) -> str:
            return self._runtime_type_name(val)

        def _contains(collection: Any, item: Any) -> bool:
            if isinstance(collection, (list, set, str, dict)):
                return item in collection
            raise PanicError(
                f"contains() not supported for {type(collection).__name__}"
            )

        def _push(lst: Any, item: Any) -> list[Any]:
            if isinstance(lst, list):
                return lst + [item]
            raise PanicError("push() requires a list")

        def _append(lst: Any, item: Any) -> list[Any]:
            return _push(lst, item)

        def _keys(m: Any) -> list[Any]:
            if isinstance(m, dict):
                return list(m.keys())
            raise PanicError("keys() requires a map")

        def _values(m: Any) -> list[Any]:
            if isinstance(m, dict):
                return list(m.values())
            raise PanicError("values() requires a map")

        def _sort(lst: Any) -> list[Any]:
            if isinstance(lst, list):
                return sorted(lst)
            raise PanicError("sort() requires a list")

        def _reverse(lst: Any) -> list[Any]:
            if isinstance(lst, list):
                return list(reversed(lst))
            raise PanicError("reverse() requires a list")

        def _map_fn(lst: Any, func: Any) -> list[Any]:
            if isinstance(lst, list):
                return [self._call_function(func, [x]) for x in lst]
            raise PanicError("map() requires a list")

        def _filter_fn(lst: Any, func: Any) -> list[Any]:
            if isinstance(lst, list):
                return [x for x in lst if self._call_function(func, [x])]
            raise PanicError("filter() requires a list")

        def _reduce_fn(lst: Any, func: Any, init: Any) -> Any:
            if isinstance(lst, list):
                acc = init
                for x in lst:
                    acc = self._call_function(func, [acc, x])
                return acc
            raise PanicError("reduce() requires a list")

        def _zip_fn(*lists: Any) -> list[tuple[Any, ...]]:
            return [tuple(x) for x in zip(*lists)]

        def _enumerate_fn(lst: Any) -> list[tuple[int, Any]]:
            if isinstance(lst, list):
                return [(i, v) for i, v in enumerate(lst)]
            raise PanicError("enumerate() requires a list")

        def _assert_fn(cond: Any, msg: Any = "assertion failed") -> None:
            if not cond:
                raise PanicError(_display(msg))

        def _todo() -> None:
            raise PanicError("not yet implemented")

        def _unreachable() -> None:
            raise PanicError("entered unreachable code")

        def _some(val: Any) -> EnumVariantValue:
            return EnumVariantValue(enum_name="Option", variant="Some",
                                    data=[val])

        def _none() -> EnumVariantValue:
            return EnumVariantValue(enum_name="Option", variant="None",
                                    data=[])

        def _ok(val: Any) -> EnumVariantValue:
            return EnumVariantValue(enum_name="Result", variant="Ok",
                                    data=[val])

        def _err(val: Any) -> EnumVariantValue:
            return EnumVariantValue(enum_name="Result", variant="Err",
                                    data=[val])

        builtins: dict[str, Callable[..., Any]] = {
            "println": _println,
            "print": _print,
            "len": _len,
            "range": _range_fn,
            "str": _str_convert,
            "int": _int_convert,
            "float": _float_convert,
            "abs": _abs,
            "min": _min_fn,
            "max": _max_fn,
            "panic": _panic,
            "type_of": _type_of,
            "contains": _contains,
            "push": _push,
            "append": _append,
            "keys": _keys,
            "values": _values,
            "sort": _sort,
            "reverse": _reverse,
            "map": _map_fn,
            "filter": _filter_fn,
            "reduce": _reduce_fn,
            "zip": _zip_fn,
            "enumerate": _enumerate_fn,
            "assert": _assert_fn,
            "todo": _todo,
            "unreachable": _unreachable,
            "Some": _some,
            "Ok": _ok,
            "Err": _err,
        }

        for name, func in builtins.items():
            self._env.define(name, BuiltinFunction(name=name, func=func))

        # None is a direct value, not a function.
        self._env.define("None", _none())

        # ── Intrinsic functions for stdlib ─────────────────────────────
        self._register_intrinsics()

    def _register_intrinsics(self) -> None:
        """Register __intrinsic_* functions used by stdlib .zy files."""

        def _isqrt(x: Any) -> float:
            return math.sqrt(float(x))

        def _ifloor(x: Any) -> int:
            return math.floor(float(x))

        def _iceil(x: Any) -> int:
            return math.ceil(float(x))

        def _ipow(base: Any, exp: Any) -> float:
            return math.pow(float(base), float(exp))

        def _ito_upper(s: Any) -> str:
            return str(s).upper()

        def _ito_lower(s: Any) -> str:
            return str(s).lower()

        def _ireplace(s: Any, old: Any, new: Any) -> str:
            return str(s).replace(str(old), str(new))

        def _isplit(s: Any, sep: Any) -> list[str]:
            return str(s).split(str(sep))

        def _ijoin(parts: Any, sep: Any) -> str:
            if isinstance(parts, list):
                return str(sep).join(_display(p) for p in parts)
            raise PanicError("join() requires a list")

        def _itrim(s: Any) -> str:
            return str(s).strip()

        def _istarts_with(s: Any, prefix: Any) -> bool:
            return str(s).startswith(str(prefix))

        def _iends_with(s: Any, suffix: Any) -> bool:
            return str(s).endswith(str(suffix))

        def _iread_line() -> str:
            if self._capture_output:
                return ""
            return input()

        def _iread_file(path: Any) -> EnumVariantValue:
            try:
                content = Path(str(path)).read_text(encoding="utf-8")
                return EnumVariantValue(
                    enum_name="Result", variant="Ok", data=[content]
                )
            except OSError as e:
                return EnumVariantValue(
                    enum_name="Result", variant="Err", data=[str(e)]
                )

        def _iwrite_file(path: Any, content: Any) -> EnumVariantValue:
            try:
                Path(str(path)).write_text(str(content), encoding="utf-8")
                return EnumVariantValue(
                    enum_name="Result", variant="Ok", data=[None]
                )
            except OSError as e:
                return EnumVariantValue(
                    enum_name="Result", variant="Err", data=[str(e)]
                )

        def _isort(lst: Any) -> list[Any]:
            if isinstance(lst, list):
                return sorted(lst)
            raise PanicError("sort() requires a list")

        def _ireverse(lst: Any) -> list[Any]:
            if isinstance(lst, list):
                return list(reversed(lst))
            raise PanicError("reverse() requires a list")

        def _iflatten(lst: Any) -> list[Any]:
            if isinstance(lst, list):
                result: list[Any] = []
                for item in lst:
                    if isinstance(item, list):
                        result.extend(item)
                    else:
                        result.append(item)
                return result
            raise PanicError("flatten() requires a list")

        def _imap(lst: Any, func: Any) -> list[Any]:
            if isinstance(lst, list):
                return [self._call_function(func, [x]) for x in lst]
            raise PanicError("map() requires a list")

        def _ifilter(lst: Any, func: Any) -> list[Any]:
            if isinstance(lst, list):
                return [x for x in lst if self._call_function(func, [x])]
            raise PanicError("filter() requires a list")

        def _ireduce(lst: Any, func: Any, init: Any) -> Any:
            if isinstance(lst, list):
                acc = init
                for x in lst:
                    acc = self._call_function(func, [acc, x])
                return acc
            raise PanicError("reduce() requires a list")

        def _izip(*lists: Any) -> list[tuple[Any, ...]]:
            return [tuple(x) for x in zip(*lists)]

        def _ienumerate(lst: Any) -> list[tuple[int, Any]]:
            if isinstance(lst, list):
                return [(i, v) for i, v in enumerate(lst)]
            raise PanicError("enumerate() requires a list")

        def _ientries(m: Any) -> list[tuple[Any, Any]]:
            if isinstance(m, dict):
                return list(m.items())
            raise PanicError("entries() requires a map")

        def _imerge(m1: Any, m2: Any) -> dict[Any, Any]:
            if isinstance(m1, dict) and isinstance(m2, dict):
                result = dict(m1)
                result.update(m2)
                return result
            raise PanicError("merge() requires two maps")

        def _icontains(collection: Any, item: Any) -> bool:
            if isinstance(collection, (list, set, str, dict)):
                return item in collection
            raise PanicError(
                f"contains() not supported for {type(collection).__name__}"
            )

        def _ichar_at(s: Any, idx: Any) -> str:
            st = str(s)
            i = int(idx)
            if 0 <= i < len(st):
                return st[i]
            raise PanicError(f"char_at: index {i} out of bounds")

        intrinsics: dict[str, Callable[..., Any]] = {
            "__intrinsic_sqrt": _isqrt,
            "__intrinsic_floor": _ifloor,
            "__intrinsic_ceil": _iceil,
            "__intrinsic_pow": _ipow,
            "__intrinsic_to_upper": _ito_upper,
            "__intrinsic_to_lower": _ito_lower,
            "__intrinsic_replace": _ireplace,
            "__intrinsic_split": _isplit,
            "__intrinsic_join": _ijoin,
            "__intrinsic_trim": _itrim,
            "__intrinsic_starts_with": _istarts_with,
            "__intrinsic_ends_with": _iends_with,
            "__intrinsic_read_line": _iread_line,
            "__intrinsic_read_file": _iread_file,
            "__intrinsic_write_file": _iwrite_file,
            "__intrinsic_sort": _isort,
            "__intrinsic_reverse": _ireverse,
            "__intrinsic_flatten": _iflatten,
            "__intrinsic_map": _imap,
            "__intrinsic_filter": _ifilter,
            "__intrinsic_reduce": _ireduce,
            "__intrinsic_zip": _izip,
            "__intrinsic_enumerate": _ienumerate,
            "__intrinsic_entries": _ientries,
            "__intrinsic_merge": _imerge,
            "__intrinsic_contains": _icontains,
            "__intrinsic_char_at": _ichar_at,
            "__intrinsic_abs": lambda x: abs(x),
            "__intrinsic_min": lambda a, b: min(a, b),
            "__intrinsic_max": lambda a, b: max(a, b),
            "__intrinsic_len": lambda obj: len(obj),
            "__intrinsic_println": lambda *a: self._env.get("println"),
            "__intrinsic_print": lambda *a: self._env.get("print"),
        }
        # println/print intrinsics are special — use the actual builtins.
        intrinsics["__intrinsic_println"] = self._global.get("println").func
        intrinsics["__intrinsic_print"] = self._global.get("print").func

        for name, func in intrinsics.items():
            self._global.define(
                name, BuiltinFunction(name=name, func=func)
            )

    def load_module(self, name: str, module: Module) -> None:
        """Load and register a module's exports as a namespace."""
        self._loaded_modules.add(name)
        mod_env = Environment(parent=self._global)
        prev_env = self._env
        self._env = mod_env

        # Register declarations.
        for stmt in module.statements:
            self._register_declaration(stmt)

        # Execute statements (functions, consts, and use-imports).
        for stmt in module.statements:
            if isinstance(stmt, ConstDef):
                self._exec_const(stmt)
            elif isinstance(stmt, UseImport):
                self._exec_use_import(stmt)

        self._env = prev_env
        # Store module environment as a namespace object.
        self._global.define(name, mod_env)

    def import_names(self, module_name: str, names: list[tuple[str, str]],
                     source_module: Module) -> None:
        """Import specific names from a module into global scope."""
        # Ensure module is loaded.
        if not self._global.has(module_name):
            self.load_module(module_name, source_module)

        mod_env = self._global.get(module_name)
        if not isinstance(mod_env, Environment):
            return

        for original_name, alias in names:
            if mod_env.has(original_name):
                self._global.define(alias, mod_env.get(original_name))
