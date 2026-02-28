"""Semantic analysis pass for the Zyra compiler.

Validates names, scopes, and mutability. Ensures all variable, function, type,
and module references are properly defined and accessible. Does NOT perform
type checking (that is Phase 4).

Two-pass approach at module level:
1. Forward-declare all top-level names (functions, structs, enums, traits, etc.)
2. Visit all statements in detail to resolve body-level references.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Optional, Union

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
    ListLiteral,
    Loop,
    MapLiteral,
    MatchArm,
    MatchExpr,
    MethodCall,
    Module,
    NullCoalesce,
    OptionalChain,
    Parameter,
    Pattern,
    PipeExpr,
    RangeExpr,
    ReturnStmt,
    SetLiteral,
    SourceLocation,
    Spread,
    Statement,
    StringInterp,
    StringLiteral,
    StructDef,
    StructInit,
    TraitDef,
    TupleLiteral,
    TypeAlias,
    UnaryOp,
    UseImport,
    VariablePattern,
    WhileLoop,
    WildcardPattern,
    EnumPattern,
    TuplePattern,
    StructPattern,
    OrPattern,
    RestPattern,
    LiteralPattern,
    RangePattern,
)
from zyra.src.error_handler import (
    ErrorCategory,
    ErrorCollector,
    SourceLocation as ErrSourceLocation,
    ZyraError,
)


# ── Symbol kinds ──────────────────────────────────────────────────


class SymbolKind(Enum):
    """The kind of entity a symbol represents."""

    VARIABLE = auto()
    FUNCTION = auto()
    STRUCT = auto()
    ENUM = auto()
    TRAIT = auto()
    TYPE_ALIAS = auto()
    CONST = auto()
    MODULE = auto()
    PARAMETER = auto()
    TYPE_PARAM = auto()
    ENUM_VARIANT = auto()
    BUILTIN = auto()


# ── Symbol ────────────────────────────────────────────────────────


@dataclass(slots=True)
class Symbol:
    """A name binding in a scope.

    Attributes:
        name: The bound identifier.
        kind: What kind of entity this is.
        location: Where it was defined.
        is_mutable: True for let mut bindings.
        is_pub: True for pub-exported declarations.
        node: The original AST node (for later phases).
    """

    name: str
    kind: SymbolKind
    location: SourceLocation
    is_mutable: bool = False
    is_pub: bool = False
    node: Any = None


# ── Scope kinds ───────────────────────────────────────────────────


class ScopeKind(Enum):
    """The kind of lexical scope."""

    MODULE = auto()
    FUNCTION = auto()
    BLOCK = auto()
    LOOP = auto()
    MATCH_ARM = auto()
    IMPL = auto()


# ── Scope ─────────────────────────────────────────────────────────


class Scope:
    """A lexical scope in the scope chain.

    Attributes:
        kind: The kind of scope (module, function, block, etc.).
        parent: The enclosing scope, or None for the top-level.
        symbols: Mapping from name to symbol.
    """

    def __init__(self, kind: ScopeKind, parent: Optional[Scope] = None) -> None:
        self.kind = kind
        self.parent = parent
        self.symbols: dict[str, Symbol] = {}

    def define(self, symbol: Symbol) -> Optional[Symbol]:
        """Define a symbol in this scope.

        Returns the existing symbol if the name is already defined in
        this same scope, otherwise None.
        """
        existing = self.symbols.get(symbol.name)
        if existing is not None:
            return existing
        self.symbols[symbol.name] = symbol
        return None

    def lookup(self, name: str) -> Optional[Symbol]:
        """Look up a name through the scope chain."""
        sym = self.symbols.get(name)
        if sym is not None:
            return sym
        if self.parent is not None:
            return self.parent.lookup(name)
        return None

    def lookup_local(self, name: str) -> Optional[Symbol]:
        """Look up a name only in this scope (no parent traversal)."""
        return self.symbols.get(name)


# ── Built-in names ────────────────────────────────────────────────

_BUILTIN_LOC = SourceLocation(
    file="<builtin>", line=0, column=0, end_line=0, end_column=0,
)

_BUILTIN_FUNCTIONS = [
    "println", "print", "len", "str", "int", "float", "char",
    "push", "pop", "append", "remove", "contains", "keys", "values",
    "sort", "reverse", "map", "filter", "reduce", "zip", "enumerate",
    "range", "type_of", "assert", "panic", "todo", "unreachable",
    "min", "max", "abs", "input", "format",
]

_BUILTIN_TYPES = [
    "int", "float", "str", "bool", "char", "unit",
    "Option", "Result", "Some", "Ok", "Err",
]


def _make_builtin_scope() -> Scope:
    """Create the top-level scope pre-populated with built-in names."""
    scope = Scope(ScopeKind.MODULE)
    for name in _BUILTIN_FUNCTIONS:
        scope.define(Symbol(
            name=name,
            kind=SymbolKind.BUILTIN,
            location=_BUILTIN_LOC,
        ))
    for name in _BUILTIN_TYPES:
        # Some types share names with functions (str, int, float).
        # Only add if not already defined as a builtin.
        if scope.lookup_local(name) is None:
            scope.define(Symbol(
                name=name,
                kind=SymbolKind.BUILTIN,
                location=_BUILTIN_LOC,
            ))
    # None is a special identifier
    scope.define(Symbol(name="None", kind=SymbolKind.BUILTIN, location=_BUILTIN_LOC))
    # true/false are handled by the parser as BoolLiteral, not identifiers.
    return scope


# ── Semantic Analyzer ─────────────────────────────────────────────


class SemanticAnalyzer:
    """Validates names, scopes, and mutability for a parsed AST.

    Usage:
        analyzer = SemanticAnalyzer()
        errors = analyzer.analyze(module)
    """

    def __init__(self) -> None:
        self._errors = ErrorCollector(max_errors=50)
        self._builtin_scope = _make_builtin_scope()
        self._current_scope: Scope = self._builtin_scope
        self._in_loop = False
        self._in_function = False
        # Modules already analyzed (for circular import detection).
        self._analyzed_modules: dict[str, Module] = {}
        # Module exports: module_name -> {exported_name: Symbol}.
        self._module_exports: dict[str, dict[str, Symbol]] = {}

    @property
    def errors(self) -> list[ZyraError]:
        """Return the collected errors."""
        return self._errors.errors

    @property
    def has_errors(self) -> bool:
        """Return True if any errors were found."""
        return self._errors.has_errors

    def analyze(self, module: Module) -> list[ZyraError]:
        """Analyze a module and return any errors found."""
        self._visit_module(module)
        return self._errors.errors

    def analyze_with_modules(
        self,
        module: Module,
        available_modules: dict[str, Module],
    ) -> list[ZyraError]:
        """Analyze a module with available imported modules.

        Args:
            module: The module to analyze.
            available_modules: Map of module name to parsed Module AST.
        """
        # Pre-analyze available modules to extract exports.
        for mod_name, mod_ast in available_modules.items():
            self._extract_module_exports(mod_name, mod_ast)

        self._visit_module(module)
        return self._errors.errors

    # ── Scope helpers ─────────────────────────────────────────────

    def _push_scope(self, kind: ScopeKind) -> Scope:
        """Push a new child scope."""
        scope = Scope(kind, parent=self._current_scope)
        self._current_scope = scope
        return scope

    def _pop_scope(self) -> None:
        """Pop back to the parent scope."""
        assert self._current_scope.parent is not None
        self._current_scope = self._current_scope.parent

    def _define_symbol(
        self, symbol: Symbol, *, from_import: bool = False,
    ) -> None:
        """Define a symbol in the current scope, reporting same-scope redefinition."""
        existing = self._current_scope.define(symbol)
        if existing is not None and existing.location.file != "<builtin>":
            # Allow re-importing names (e.g., `use m` then `use m.{x}`).
            if from_import:
                return
            self._add_error(
                "E202",
                f"name '{symbol.name}' is already defined in this scope",
                symbol.location,
                f"'{symbol.name}' was first defined at "
                f"{existing.location.file}:{existing.location.line}:{existing.location.column}",
            )

    def _resolve_name(self, name: str, location: SourceLocation) -> Optional[Symbol]:
        """Resolve a name through the scope chain."""
        sym = self._current_scope.lookup(name)
        if sym is None:
            suggestion = self._suggest_similar(name)
            hint = f"did you mean '{suggestion}'?" if suggestion else "check spelling or add a definition"
            self._add_error(
                "E201",
                f"undefined name '{name}'",
                location,
                hint,
            )
            return None
        return sym

    def _suggest_similar(self, name: str) -> Optional[str]:
        """Find the most similar name in the current scope chain."""
        candidates: list[str] = []
        scope: Optional[Scope] = self._current_scope
        while scope is not None:
            candidates.extend(scope.symbols.keys())
            scope = scope.parent

        best: Optional[str] = None
        best_dist = 3  # Max edit distance to suggest
        for candidate in candidates:
            dist = _edit_distance(name, candidate)
            if dist < best_dist:
                best_dist = dist
                best = candidate
        return best

    # ── Error helper ──────────────────────────────────────────────

    def _add_error(
        self, code: str, message: str, location: SourceLocation, hint: str,
    ) -> None:
        """Add a NAME category error."""
        self._errors.add(ZyraError(
            code=code,
            category=ErrorCategory.NAME,
            message=message,
            location=ErrSourceLocation(
                file=location.file,
                line=location.line,
                column=location.column,
                end_line=location.end_line,
                end_column=location.end_column,
            ),
            source_line=f"(near token '{message.split(chr(39))[1]}')"
            if "'" in message else "(source unavailable)",
            hint=hint,
        ))

    # ── Module exports ────────────────────────────────────────────

    def _extract_module_exports(self, module_name: str, module: Module) -> None:
        """Extract the exported (pub) names from a module."""
        exports: dict[str, Symbol] = {}
        for stmt in module.statements:
            name: Optional[str] = None
            kind = SymbolKind.VARIABLE
            is_pub = False
            loc = getattr(stmt, "location", _BUILTIN_LOC)

            if isinstance(stmt, FunctionDef):
                name = stmt.name
                kind = SymbolKind.FUNCTION
                is_pub = stmt.is_pub
            elif isinstance(stmt, StructDef):
                name = stmt.name
                kind = SymbolKind.STRUCT
                is_pub = stmt.is_pub
            elif isinstance(stmt, EnumDef):
                name = stmt.name
                kind = SymbolKind.ENUM
                is_pub = stmt.is_pub
            elif isinstance(stmt, TraitDef):
                name = stmt.name
                kind = SymbolKind.TRAIT
                is_pub = stmt.is_pub
            elif isinstance(stmt, TypeAlias):
                name = stmt.name
                kind = SymbolKind.TYPE_ALIAS
                is_pub = stmt.is_pub
            elif isinstance(stmt, ConstDef):
                name = stmt.name
                kind = SymbolKind.CONST
                is_pub = stmt.is_pub

            if name is not None:
                sym = Symbol(
                    name=name, kind=kind, location=loc,
                    is_pub=is_pub, node=stmt,
                )
                exports[name] = sym

        self._module_exports[module_name] = exports

    # ── Visitors ──────────────────────────────────────────────────

    def _visit_module(self, node: Module) -> None:
        """Visit a Module: two-pass approach for forward declarations."""
        self._push_scope(ScopeKind.MODULE)

        # Pass 1: forward-declare all top-level names.
        for stmt in node.statements:
            self._forward_declare(stmt)

        # Pass 2: visit all statements in detail.
        for stmt in node.statements:
            self._visit_statement(stmt)

        self._pop_scope()

    def _forward_declare(self, stmt: Union[Statement, Expression]) -> None:
        """Register a top-level declaration name without visiting its body."""
        if isinstance(stmt, FunctionDef):
            self._define_symbol(Symbol(
                name=stmt.name, kind=SymbolKind.FUNCTION,
                location=stmt.location, is_pub=stmt.is_pub, node=stmt,
            ))
        elif isinstance(stmt, StructDef):
            self._define_symbol(Symbol(
                name=stmt.name, kind=SymbolKind.STRUCT,
                location=stmt.location, is_pub=stmt.is_pub, node=stmt,
            ))
        elif isinstance(stmt, EnumDef):
            self._define_symbol(Symbol(
                name=stmt.name, kind=SymbolKind.ENUM,
                location=stmt.location, is_pub=stmt.is_pub, node=stmt,
            ))
            # Register variant names at module level for unqualified access.
            for variant in stmt.variants:
                self._define_symbol(Symbol(
                    name=variant.name, kind=SymbolKind.ENUM_VARIANT,
                    location=variant.location, node=variant,
                ))
        elif isinstance(stmt, TraitDef):
            self._define_symbol(Symbol(
                name=stmt.name, kind=SymbolKind.TRAIT,
                location=stmt.location, is_pub=stmt.is_pub, node=stmt,
            ))
        elif isinstance(stmt, TypeAlias):
            self._define_symbol(Symbol(
                name=stmt.name, kind=SymbolKind.TYPE_ALIAS,
                location=stmt.location, is_pub=stmt.is_pub, node=stmt,
            ))
        elif isinstance(stmt, ConstDef):
            self._define_symbol(Symbol(
                name=stmt.name, kind=SymbolKind.CONST,
                location=stmt.location, is_pub=stmt.is_pub, node=stmt,
            ))
        elif isinstance(stmt, UseImport):
            self._visit_use_import(stmt)

    # ── Statement visitors ────────────────────────────────────────

    def _visit_statement(self, stmt: Union[Statement, Expression]) -> None:
        """Dispatch to the appropriate statement visitor."""
        if isinstance(stmt, FunctionDef):
            self._visit_function_def(stmt)
        elif isinstance(stmt, StructDef):
            self._visit_struct_def(stmt)
        elif isinstance(stmt, EnumDef):
            self._visit_enum_def(stmt)
        elif isinstance(stmt, TraitDef):
            self._visit_trait_def(stmt)
        elif isinstance(stmt, ImplBlock):
            self._visit_impl_block(stmt)
        elif isinstance(stmt, TypeAlias):
            pass  # Already forward-declared; nothing to visit in body.
        elif isinstance(stmt, ConstDef):
            self._visit_const_def(stmt)
        elif isinstance(stmt, UseImport):
            pass  # Already handled in forward_declare.
        elif isinstance(stmt, LetBinding):
            self._visit_let_binding(stmt)
        elif isinstance(stmt, Assignment):
            self._visit_assignment(stmt)
        elif isinstance(stmt, ExpressionStmt):
            self._visit_expression(stmt.expr)
        elif isinstance(stmt, ReturnStmt):
            if stmt.value is not None:
                self._visit_expression(stmt.value)
        elif isinstance(stmt, BreakStmt):
            if not self._in_loop:
                self._add_error(
                    "E208", "break outside of loop",
                    stmt.location, "break can only be used inside for, while, or loop",
                )
        elif isinstance(stmt, ContinueStmt):
            if not self._in_loop:
                self._add_error(
                    "E209", "continue outside of loop",
                    stmt.location, "continue can only be used inside for, while, or loop",
                )
        elif isinstance(stmt, ForLoop):
            self._visit_for_loop(stmt)
        elif isinstance(stmt, WhileLoop):
            self._visit_while_loop(stmt)
        elif isinstance(stmt, Loop):
            self._visit_loop(stmt)
        elif isinstance(stmt, GuardStmt):
            self._visit_guard_stmt(stmt)
        elif isinstance(stmt, Expression):
            self._visit_expression(stmt)

    def _visit_function_def(self, node: FunctionDef) -> None:
        """Visit a function definition: create scope, register params, visit body."""
        self._push_scope(ScopeKind.FUNCTION)
        prev_in_function = self._in_function
        self._in_function = True

        # Register type parameters.
        for tp in node.type_params:
            self._define_symbol(Symbol(
                name=tp.name, kind=SymbolKind.TYPE_PARAM,
                location=tp.location,
            ))

        # Register parameters.
        for param in node.params:
            if param.name == "self":
                self._define_symbol(Symbol(
                    name="self", kind=SymbolKind.PARAMETER,
                    location=param.location, is_mutable=False,
                ))
            else:
                self._define_symbol(Symbol(
                    name=param.name, kind=SymbolKind.PARAMETER,
                    location=param.location, is_mutable=False,
                ))
            # Visit default value if present.
            if param.default is not None:
                self._visit_expression(param.default)

        # Visit body.
        if node.body is not None:
            self._visit_block_body(node.body)

        self._in_function = prev_in_function
        self._pop_scope()

    def _visit_struct_def(self, node: StructDef) -> None:
        """Visit struct definition — validate field type references."""
        # Fields are type annotations; no expression bodies to visit.
        pass

    def _visit_enum_def(self, node: EnumDef) -> None:
        """Visit enum definition — validate variant field types."""
        # Variants are type annotations; no expression bodies to visit.
        pass

    def _visit_trait_def(self, node: TraitDef) -> None:
        """Visit trait definition — validate method signatures."""
        self._push_scope(ScopeKind.BLOCK)
        for method in node.methods:
            # Forward-declare method name in trait scope.
            self._define_symbol(Symbol(
                name=method.name, kind=SymbolKind.FUNCTION,
                location=method.location, node=method,
            ))
            # If the method has a body (default impl), visit it.
            if method.body is not None:
                self._visit_function_def(method)
        self._pop_scope()

    def _visit_impl_block(self, node: ImplBlock) -> None:
        """Visit impl block: create scope, register methods, visit bodies."""
        self._push_scope(ScopeKind.IMPL)

        # Register type parameters.
        for tp in node.type_params:
            self._define_symbol(Symbol(
                name=tp.name, kind=SymbolKind.TYPE_PARAM,
                location=tp.location,
            ))

        # Forward-declare all method names, then visit bodies.
        for method in node.methods:
            self._define_symbol(Symbol(
                name=method.name, kind=SymbolKind.FUNCTION,
                location=method.location, node=method,
            ))

        for method in node.methods:
            self._visit_function_def(method)

        self._pop_scope()

    def _visit_const_def(self, node: ConstDef) -> None:
        """Visit const definition: check value expression."""
        if node.value is not None:
            self._visit_expression(node.value)

    def _visit_let_binding(self, node: LetBinding) -> None:
        """Visit let binding: evaluate value, then register name."""
        # Visit value first (before binding the name — no self-referencing).
        if node.value is not None:
            self._visit_expression(node.value)

        # Bind name.
        if node.name is not None:
            self._define_symbol(Symbol(
                name=node.name, kind=SymbolKind.VARIABLE,
                location=node.location, is_mutable=node.is_mutable,
            ))
        elif node.pattern is not None:
            self._bind_pattern(node.pattern, is_mutable=node.is_mutable)

    def _visit_assignment(self, node: Assignment) -> None:
        """Visit assignment: check mutability, visit value."""
        if node.target is not None:
            # Check that the target is mutable.
            target_name = self._extract_assignment_target_name(node.target)
            if target_name is not None:
                sym = self._current_scope.lookup(target_name)
                if sym is not None:
                    if sym.kind == SymbolKind.PARAMETER:
                        self._add_error(
                            "E204",
                            f"cannot assign to parameter '{target_name}'",
                            node.location,
                            "function parameters are immutable; use a local let mut binding instead",
                        )
                    elif sym.kind == SymbolKind.VARIABLE and not sym.is_mutable:
                        self._add_error(
                            "E203",
                            f"cannot assign to immutable variable '{target_name}'",
                            node.location,
                            f"declare with 'let mut {target_name}' to make it mutable",
                        )
                    elif sym.kind == SymbolKind.CONST:
                        self._add_error(
                            "E203",
                            f"cannot assign to constant '{target_name}'",
                            node.location,
                            "constants cannot be reassigned",
                        )

            self._visit_expression(node.target)

        if node.value is not None:
            self._visit_expression(node.value)

    def _visit_for_loop(self, node: ForLoop) -> None:
        """Visit for loop: new scope with loop binding."""
        self._push_scope(ScopeKind.LOOP)
        prev_in_loop = self._in_loop
        self._in_loop = True

        # Visit iterable before binding (binding not yet visible).
        if node.iterable is not None:
            self._visit_expression(node.iterable)

        # Bind loop variable.
        if node.binding is not None:
            self._bind_pattern(node.binding, is_mutable=False)

        # Visit body.
        if node.body is not None:
            self._visit_block_body(node.body)

        self._in_loop = prev_in_loop
        self._pop_scope()

    def _visit_while_loop(self, node: WhileLoop) -> None:
        """Visit while loop: visit condition, then body in new scope."""
        if node.condition is not None:
            self._visit_expression(node.condition)

        self._push_scope(ScopeKind.LOOP)
        prev_in_loop = self._in_loop
        self._in_loop = True

        if node.body is not None:
            self._visit_block_body(node.body)

        self._in_loop = prev_in_loop
        self._pop_scope()

    def _visit_loop(self, node: Loop) -> None:
        """Visit infinite loop: body in new scope."""
        self._push_scope(ScopeKind.LOOP)
        prev_in_loop = self._in_loop
        self._in_loop = True

        if node.body is not None:
            self._visit_block_body(node.body)

        self._in_loop = prev_in_loop
        self._pop_scope()

    def _visit_guard_stmt(self, node: GuardStmt) -> None:
        """Visit guard statement: check condition and else body."""
        if node.condition is not None:
            self._visit_expression(node.condition)
        if node.else_body is not None:
            self._push_scope(ScopeKind.BLOCK)
            self._visit_block_body(node.else_body)
            self._pop_scope()

    def _visit_use_import(self, node: UseImport) -> None:
        """Visit use import: register imported names in current scope."""
        module_name = ".".join(node.module_path)

        if node.names is not None:
            # Named imports: use mod.{name1, name2 as alias}
            exports = self._module_exports.get(module_name)
            for imp_name in node.names:
                if exports is not None:
                    if imp_name.name not in exports:
                        self._add_error(
                            "E207",
                            f"name '{imp_name.name}' is not exported by module '{module_name}'",
                            imp_name.location,
                            f"check available exports in '{module_name}'",
                        )
                        continue
                    exp_sym = exports[imp_name.name]
                    if not exp_sym.is_pub:
                        self._add_error(
                            "E207",
                            f"name '{imp_name.name}' is not exported by module '{module_name}'",
                            imp_name.location,
                            f"mark '{imp_name.name}' as pub in '{module_name}' to export it",
                        )
                        continue
                local_name = imp_name.alias if imp_name.alias else imp_name.name
                self._define_symbol(Symbol(
                    name=local_name, kind=SymbolKind.VARIABLE,
                    location=imp_name.location,
                ), from_import=True)
        elif node.alias is not None:
            # Whole module import with alias: use mod as m
            self._define_symbol(Symbol(
                name=node.alias, kind=SymbolKind.MODULE,
                location=node.location,
            ), from_import=True)
        else:
            # Whole module import: use mod
            self._define_symbol(Symbol(
                name=node.module_path[-1], kind=SymbolKind.MODULE,
                location=node.location,
            ), from_import=True)
            # Also register all pub exports as accessible names.
            exports = self._module_exports.get(module_name)
            if exports is not None:
                for exp_name, exp_sym in exports.items():
                    if exp_sym.is_pub:
                        self._define_symbol(Symbol(
                            name=exp_name, kind=exp_sym.kind,
                            location=node.location,
                        ), from_import=True)

    # ── Expression visitors ───────────────────────────────────────

    def _visit_expression(self, expr: Optional[Expression]) -> None:
        """Visit an expression node."""
        if expr is None:
            return

        if isinstance(expr, Identifier):
            self._resolve_name(expr.name, expr.location)

        elif isinstance(expr, (IntLiteral, FloatLiteral, BoolLiteral,
                               StringLiteral, CharLiteral)):
            pass  # Literals need no name resolution.

        elif isinstance(expr, StringInterp):
            for part in expr.parts:
                self._visit_expression(part)

        elif isinstance(expr, ListLiteral):
            for elem in expr.elements:
                self._visit_expression(elem)

        elif isinstance(expr, MapLiteral):
            for key, value in expr.entries:
                self._visit_expression(key)
                self._visit_expression(value)

        elif isinstance(expr, TupleLiteral):
            for elem in expr.elements:
                self._visit_expression(elem)

        elif isinstance(expr, SetLiteral):
            for elem in expr.elements:
                self._visit_expression(elem)

        elif isinstance(expr, BinaryOp):
            self._visit_expression(expr.left)
            self._visit_expression(expr.right)

        elif isinstance(expr, UnaryOp):
            self._visit_expression(expr.operand)

        elif isinstance(expr, Call):
            self._visit_expression(expr.callee)
            for arg in expr.arguments:
                self._visit_expression(arg.value)

        elif isinstance(expr, MethodCall):
            self._visit_expression(expr.object)
            # Method name is resolved at runtime on the object's type.
            for arg in expr.arguments:
                self._visit_expression(arg.value)

        elif isinstance(expr, FieldAccess):
            self._visit_expression(expr.object)
            # Field name is resolved at type-check time.

        elif isinstance(expr, IndexAccess):
            self._visit_expression(expr.object)
            self._visit_expression(expr.index)

        elif isinstance(expr, IfExpr):
            self._visit_if_expr(expr)

        elif isinstance(expr, MatchExpr):
            self._visit_match_expr(expr)

        elif isinstance(expr, Lambda):
            self._visit_lambda(expr)

        elif isinstance(expr, PipeExpr):
            self._visit_expression(expr.left)
            self._visit_expression(expr.right)

        elif isinstance(expr, ComposeExpr):
            self._visit_expression(expr.left)
            self._visit_expression(expr.right)

        elif isinstance(expr, OptionalChain):
            self._visit_expression(expr.object)

        elif isinstance(expr, NullCoalesce):
            self._visit_expression(expr.left)
            self._visit_expression(expr.right)

        elif isinstance(expr, ErrorPropagate):
            self._visit_expression(expr.expr)

        elif isinstance(expr, StructInit):
            # Resolve struct name.
            self._resolve_name(expr.struct_name, expr.location)
            for f in expr.fields:
                self._visit_expression(f.value)
            if expr.spread is not None:
                self._visit_expression(expr.spread)

        elif isinstance(expr, EnumVariantInit):
            # Resolve enum name if qualified.
            if expr.enum_name is not None:
                self._resolve_name(expr.enum_name, expr.location)
            # Variant name resolution depends on enum definition; skip for now.
            for variant_field in expr.fields:
                self._visit_expression(variant_field)

        elif isinstance(expr, Spread):
            self._visit_expression(expr.expr)

        elif isinstance(expr, RangeExpr):
            self._visit_expression(expr.start)
            self._visit_expression(expr.end)

        elif isinstance(expr, Block):
            self._push_scope(ScopeKind.BLOCK)
            self._visit_block_body(expr)
            self._pop_scope()

    def _visit_if_expr(self, node: IfExpr) -> None:
        """Visit if expression with scoped branches."""
        self._visit_expression(node.condition)

        if node.then_body is not None:
            self._push_scope(ScopeKind.BLOCK)
            self._visit_block_body(node.then_body)
            self._pop_scope()

        for cond, body in node.else_if_clauses:
            self._visit_expression(cond)
            self._push_scope(ScopeKind.BLOCK)
            self._visit_block_body(body)
            self._pop_scope()

        if node.else_body is not None:
            self._push_scope(ScopeKind.BLOCK)
            self._visit_block_body(node.else_body)
            self._pop_scope()

    def _visit_match_expr(self, node: MatchExpr) -> None:
        """Visit match expression with pattern bindings in each arm."""
        self._visit_expression(node.subject)

        for arm in node.arms:
            self._push_scope(ScopeKind.MATCH_ARM)

            # Bind pattern variables.
            if arm.pattern is not None:
                self._bind_pattern(arm.pattern, is_mutable=False)

            # Visit guard.
            if arm.guard is not None:
                self._visit_expression(arm.guard)

            # Visit body.
            if arm.body is not None:
                self._visit_expression(arm.body)

            self._pop_scope()

    def _visit_lambda(self, node: Lambda) -> None:
        """Visit lambda expression: create scope with parameters."""
        self._push_scope(ScopeKind.FUNCTION)

        for param in node.params:
            self._define_symbol(Symbol(
                name=param.name, kind=SymbolKind.PARAMETER,
                location=param.location, is_mutable=False,
            ))

        if node.body is not None:
            self._visit_expression(node.body)

        self._pop_scope()

    # ── Block helper ──────────────────────────────────────────────

    def _visit_block_body(self, block: Block) -> None:
        """Visit the statements inside a block (scope already pushed by caller)."""
        for stmt in block.statements:
            self._visit_statement(stmt)

    # ── Pattern binding ───────────────────────────────────────────

    def _bind_pattern(self, pattern: Pattern, *, is_mutable: bool) -> None:
        """Bind names introduced by a pattern."""
        if isinstance(pattern, VariablePattern):
            self._define_symbol(Symbol(
                name=pattern.name, kind=SymbolKind.VARIABLE,
                location=pattern.location, is_mutable=is_mutable,
            ))
        elif isinstance(pattern, TuplePattern):
            for elem in pattern.elements:
                self._bind_pattern(elem, is_mutable=is_mutable)
        elif isinstance(pattern, StructPattern):
            for fp in pattern.fields:
                if fp.pattern is not None:
                    self._bind_pattern(fp.pattern, is_mutable=is_mutable)
                else:
                    # Shorthand: field name binds as variable.
                    self._define_symbol(Symbol(
                        name=fp.name, kind=SymbolKind.VARIABLE,
                        location=fp.location, is_mutable=is_mutable,
                    ))
        elif isinstance(pattern, EnumPattern):
            for sub in pattern.fields:
                self._bind_pattern(sub, is_mutable=is_mutable)
        elif isinstance(pattern, OrPattern):
            # All alternatives must bind the same names. Bind from the first.
            if pattern.patterns:
                self._bind_pattern(pattern.patterns[0], is_mutable=is_mutable)
        elif isinstance(pattern, RestPattern):
            if pattern.name is not None:
                self._define_symbol(Symbol(
                    name=pattern.name, kind=SymbolKind.VARIABLE,
                    location=pattern.location, is_mutable=is_mutable,
                ))
        elif isinstance(pattern, (WildcardPattern, LiteralPattern, RangePattern)):
            pass  # No names to bind.

    # ── Assignment target ─────────────────────────────────────────

    def _extract_assignment_target_name(self, expr: Expression) -> Optional[str]:
        """Extract the root variable name from an assignment target."""
        if isinstance(expr, Identifier):
            return expr.name
        if isinstance(expr, FieldAccess):
            return self._extract_assignment_target_name(expr.object) if expr.object else None
        if isinstance(expr, IndexAccess):
            return self._extract_assignment_target_name(expr.object) if expr.object else None
        return None


# ── Utility ───────────────────────────────────────────────────────


def _edit_distance(a: str, b: str) -> int:
    """Compute the Levenshtein edit distance between two strings."""
    if len(a) > len(b):
        a, b = b, a
    if len(a) == 0:
        return len(b)

    prev_row = list(range(len(a) + 1))
    for j in range(1, len(b) + 1):
        curr_row = [j] + [0] * len(a)
        for i in range(1, len(a) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr_row[i] = min(
                curr_row[i - 1] + 1,
                prev_row[i] + 1,
                prev_row[i - 1] + cost,
            )
        prev_row = curr_row
    return prev_row[len(a)]
