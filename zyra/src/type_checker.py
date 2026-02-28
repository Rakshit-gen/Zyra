"""Bidirectional type checker for the Zyra compiler.

Walks a semantically-validated AST, synthesizes types bottom-up for
expressions and checks types top-down against annotations. Fills in
every expression node's ``resolved_type`` field with a concrete ZyraType.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    TypeExpr,
    TypeFunction,
    TypeGeneric,
    TypeList,
    TypeMap,
    TypeName,
    TypeSet,
    TypeTuple,
    UnaryOp,
    UseImport,
    WhileLoop,
)
from zyra.src.error_handler import (
    ErrorCategory,
    ErrorCollector,
    SourceLocation as ErrSourceLocation,
    ZyraError,
)
from zyra.src.types import (
    BOOL_TYPE,
    CHAR_TYPE,
    FLOAT_TYPE,
    INT_TYPE,
    NEVER_TYPE,
    STR_TYPE,
    UNIT_TYPE,
    EnumType,
    FunctionType,
    ListType,
    MapType,
    OptionType,
    PrimitiveKind,
    PrimitiveType,
    ResultType,
    SetType,
    StructType,
    TraitType,
    TupleType,
    TypeVar,
    ZyraType,
    type_equals,
    type_to_string,
)


# ── Type Environment ──────────────────────────────────────────────


class TypeEnv:
    """Type environment mapping names to ZyraType.

    Supports lexical scoping via parent chain.
    """

    def __init__(self, parent: Optional[TypeEnv] = None) -> None:
        self.bindings: dict[str, ZyraType] = {}
        self.parent = parent

    def define(self, name: str, typ: ZyraType) -> None:
        """Bind a name to a type in this scope."""
        self.bindings[name] = typ

    def lookup(self, name: str) -> Optional[ZyraType]:
        """Look up a name through the scope chain."""
        t = self.bindings.get(name)
        if t is not None:
            return t
        if self.parent is not None:
            return self.parent.lookup(name)
        return None


# ── Built-in type definitions ─────────────────────────────────────

# Built-in Option[T] enum type.
_OPTION_TYPE = EnumType(
    name="Option",
    variants={"Some": [("value", TypeVar(name="T"))], "None": []},
    type_params=[TypeVar(name="T")],
)

# Built-in Result[T, E] enum type.
_RESULT_TYPE = EnumType(
    name="Result",
    variants={
        "Ok": [("value", TypeVar(name="T"))],
        "Err": [("error", TypeVar(name="E"))],
    },
    type_params=[TypeVar(name="T"), TypeVar(name="E")],
)


# ── Type Checker ──────────────────────────────────────────────────


class TypeChecker:
    """Bidirectional type checker for Zyra AST.

    Usage:
        checker = TypeChecker()
        errors = checker.check(module)
    """

    def __init__(self) -> None:
        self._errors = ErrorCollector(max_errors=50)
        self._env = TypeEnv()
        # Registered struct types: name -> StructType.
        self._structs: dict[str, StructType] = {}
        # Registered enum types: name -> EnumType.
        self._enums: dict[str, EnumType] = {}
        # Registered trait types: name -> TraitType.
        self._traits: dict[str, TraitType] = {}
        # Registered type aliases: name -> ZyraType.
        self._aliases: dict[str, ZyraType] = {}
        # Impl methods: (type_name, method_name) -> FunctionType.
        self._methods: dict[tuple[str, str], FunctionType] = {}
        # Current function return type (for return stmt checking).
        self._current_return_type: Optional[ZyraType] = None
        # Register builtins.
        self._register_builtins()

    @property
    def errors(self) -> list[ZyraError]:
        """Return collected errors."""
        return self._errors.errors

    @property
    def has_errors(self) -> bool:
        """Return True if errors were found."""
        return self._errors.has_errors

    def check(self, module: Module) -> list[ZyraError]:
        """Type-check a module, returning any errors found."""
        self._check_module(module)
        return self._errors.errors

    # ── Built-in registration ─────────────────────────────────────

    def _register_builtins(self) -> None:
        """Register built-in types and functions."""
        # Built-in types.
        self._enums["Option"] = _OPTION_TYPE
        self._enums["Result"] = _RESULT_TYPE

        # Built-in functions.
        self._env.define("println", FunctionType(
            params=[TypeVar(name="T")], return_type=UNIT_TYPE,
        ))
        self._env.define("print", FunctionType(
            params=[TypeVar(name="T")], return_type=UNIT_TYPE,
        ))
        self._env.define("len", FunctionType(
            params=[ListType(element=TypeVar(name="T"))],
            return_type=INT_TYPE,
        ))
        self._env.define("range", FunctionType(
            params=[INT_TYPE, INT_TYPE], return_type=ListType(element=INT_TYPE),
        ))
        self._env.define("panic", FunctionType(
            params=[STR_TYPE], return_type=NEVER_TYPE,
        ))
        self._env.define("todo", FunctionType(
            params=[], return_type=NEVER_TYPE,
        ))
        self._env.define("assert", FunctionType(
            params=[BOOL_TYPE], return_type=UNIT_TYPE,
        ))
        self._env.define("input", FunctionType(
            params=[STR_TYPE], return_type=STR_TYPE,
        ))
        # Type conversion functions.
        self._env.define("str", FunctionType(
            params=[TypeVar(name="T")], return_type=STR_TYPE,
        ))
        self._env.define("int", FunctionType(
            params=[TypeVar(name="T")], return_type=INT_TYPE,
        ))
        self._env.define("float", FunctionType(
            params=[TypeVar(name="T")], return_type=FLOAT_TYPE,
        ))
        # Misc builtins.
        self._env.define("abs", FunctionType(
            params=[INT_TYPE], return_type=INT_TYPE,
        ))
        self._env.define("min", FunctionType(
            params=[INT_TYPE, INT_TYPE], return_type=INT_TYPE,
        ))
        self._env.define("max", FunctionType(
            params=[INT_TYPE, INT_TYPE], return_type=INT_TYPE,
        ))
        # None is an identifier, give it OptionType with unknown inner.
        self._env.define("None", OptionType(inner=TypeVar(name="T")))
        # Some, Ok, Err are constructor functions; handled specially.

    # ── Module ────────────────────────────────────────────────────

    def _check_module(self, module: Module) -> None:
        """Type-check a module: register declarations, then check bodies."""
        # Pass 1: register all type definitions and function signatures.
        for stmt in module.statements:
            self._register_declaration(stmt)

        # Pass 2: check function/const bodies.
        for stmt in module.statements:
            self._check_statement(stmt)

    def _register_declaration(self, stmt: Union[Statement, Expression]) -> None:
        """Register a top-level declaration's type without checking its body."""
        if isinstance(stmt, StructDef):
            st = self._build_struct_type(stmt)
            self._structs[stmt.name] = st
            self._env.define(stmt.name, st)

        elif isinstance(stmt, EnumDef):
            et = self._build_enum_type(stmt)
            self._enums[stmt.name] = et
            self._env.define(stmt.name, et)
            # Register variant constructors.
            for vname, vfields in et.variants.items():
                if vfields:
                    # Variant with data -> constructor function.
                    self._env.define(vname, FunctionType(
                        params=[f[1] for f in vfields],
                        return_type=et,
                    ))
                else:
                    # Unit variant -> enum value.
                    self._env.define(vname, et)

        elif isinstance(stmt, FunctionDef):
            ft = self._build_function_type(stmt)
            self._env.define(stmt.name, ft)

        elif isinstance(stmt, TraitDef):
            tt = self._build_trait_type(stmt)
            self._traits[stmt.name] = tt
            self._env.define(stmt.name, tt)

        elif isinstance(stmt, ImplBlock):
            self._register_impl_block(stmt)

        elif isinstance(stmt, TypeAlias):
            if stmt.type_expr is not None:
                resolved = self._resolve_type_expr(stmt.type_expr)
                self._aliases[stmt.name] = resolved
                self._env.define(stmt.name, resolved)

        elif isinstance(stmt, ConstDef):
            if stmt.type_annotation is not None:
                ct = self._resolve_type_expr(stmt.type_annotation)
                self._env.define(stmt.name, ct)

        elif isinstance(stmt, UseImport):
            # Imports are handled by the semantic analyzer; we trust the names are valid.
            # Register imported module names with a generic type.
            if stmt.names is None:
                # Whole module import.
                mod_name = stmt.alias if stmt.alias else stmt.module_path[-1]
                self._env.define(mod_name, UNIT_TYPE)
            else:
                for imp in stmt.names:
                    local = imp.alias if imp.alias else imp.name
                    # We don't know the exact type; use a permissive TypeVar.
                    existing = self._env.lookup(local)
                    if existing is None:
                        self._env.define(local, TypeVar(name=local))

    # ── Type builders ─────────────────────────────────────────────

    def _build_struct_type(self, node: StructDef) -> StructType:
        """Build a StructType from a StructDef AST node."""
        fields: dict[str, ZyraType] = {}
        for f in node.fields:
            if f.type_annotation is not None:
                fields[f.name] = self._resolve_type_expr(f.type_annotation)
            else:
                fields[f.name] = TypeVar(name="?")
        type_params = [TypeVar(name=tp.name, bounds=tp.bounds) for tp in node.type_params]
        return StructType(name=node.name, fields=fields, type_params=type_params)

    def _build_enum_type(self, node: EnumDef) -> EnumType:
        """Build an EnumType from an EnumDef AST node."""
        variants: dict[str, list[tuple[str, ZyraType]]] = {}
        for v in node.variants:
            vfields: list[tuple[str, ZyraType]] = []
            for f in v.fields:
                ft = self._resolve_type_expr(f.type_annotation) if f.type_annotation else TypeVar(name="?")
                vfields.append((f.name, ft))
            variants[v.name] = vfields
        type_params = [TypeVar(name=tp.name, bounds=tp.bounds) for tp in node.type_params]
        return EnumType(name=node.name, variants=variants, type_params=type_params)

    def _build_function_type(self, node: FunctionDef) -> FunctionType:
        """Build a FunctionType from a FunctionDef AST node."""
        params: list[ZyraType] = []
        for p in node.params:
            if p.name == "self":
                continue  # self is not a regular parameter type.
            if p.type_annotation is not None:
                params.append(self._resolve_type_expr(p.type_annotation))
            else:
                params.append(TypeVar(name="?"))

        ret: ZyraType = UNIT_TYPE
        if node.return_type is not None:
            ret = self._resolve_type_expr(node.return_type)

        return FunctionType(params=params, return_type=ret, is_pure=node.is_pure)

    def _build_trait_type(self, node: TraitDef) -> TraitType:
        """Build a TraitType from a TraitDef AST node."""
        methods: dict[str, FunctionType] = {}
        for m in node.methods:
            methods[m.name] = self._build_function_type(m)
        return TraitType(name=node.name, methods=methods)

    def _register_impl_block(self, node: ImplBlock) -> None:
        """Register methods from an impl block."""
        # Determine the target type name.
        type_name = ""
        if node.target_type is not None:
            if isinstance(node.target_type, TypeName):
                type_name = node.target_type.name
            elif isinstance(node.target_type, TypeGeneric):
                type_name = node.target_type.name

        for method in node.methods:
            ft = self._build_function_type(method)
            self._methods[(type_name, method.name)] = ft

    # ── Type expression resolution ────────────────────────────────

    def _resolve_type_expr(self, texpr: TypeExpr) -> ZyraType:
        """Resolve a source-level type expression to an internal ZyraType."""
        if isinstance(texpr, TypeName):
            return self._resolve_type_name(texpr.name)

        if isinstance(texpr, TypeGeneric):
            base = texpr.name
            args = [self._resolve_type_expr(a) for a in texpr.args]

            if base == "Option" and len(args) == 1:
                return OptionType(inner=args[0])
            if base == "Result" and len(args) == 2:
                return ResultType(ok=args[0], err=args[1])

            # Look up in registered structs/enums.
            st = self._structs.get(base)
            if st is not None:
                # Return a copy with type params substituted.
                return StructType(name=base, fields=st.fields, type_params=st.type_params)

            et = self._enums.get(base)
            if et is not None:
                return EnumType(name=base, variants=et.variants, type_params=et.type_params)

            return TypeVar(name=base)

        if isinstance(texpr, TypeList):
            if texpr.element is not None:
                return ListType(element=self._resolve_type_expr(texpr.element))
            return ListType(element=TypeVar(name="?"))

        if isinstance(texpr, TypeMap):
            k = self._resolve_type_expr(texpr.key) if texpr.key else TypeVar(name="?")
            v = self._resolve_type_expr(texpr.value) if texpr.value else TypeVar(name="?")
            return MapType(key=k, value=v)

        if isinstance(texpr, TypeTuple):
            return TupleType(elements=[self._resolve_type_expr(e) for e in texpr.elements])

        if isinstance(texpr, TypeSet):
            if texpr.element is not None:
                return SetType(element=self._resolve_type_expr(texpr.element))
            return SetType(element=TypeVar(name="?"))

        if isinstance(texpr, TypeFunction):
            params = [self._resolve_type_expr(p) for p in texpr.params]
            ret = self._resolve_type_expr(texpr.return_type) if texpr.return_type else UNIT_TYPE
            return FunctionType(params=params, return_type=ret)

        return TypeVar(name="?")

    def _resolve_type_name(self, name: str) -> ZyraType:
        """Resolve a simple type name to a ZyraType."""
        primitives: dict[str, ZyraType] = {
            "int": INT_TYPE,
            "float": FLOAT_TYPE,
            "bool": BOOL_TYPE,
            "str": STR_TYPE,
            "char": CHAR_TYPE,
            "unit": UNIT_TYPE,
            "never": NEVER_TYPE,
        }
        p = primitives.get(name)
        if p is not None:
            return p

        if name == "Option":
            return OptionType(inner=TypeVar(name="T"))
        if name == "Result":
            return ResultType(ok=TypeVar(name="T"), err=TypeVar(name="E"))

        # Check registered types.
        st = self._structs.get(name)
        if st is not None:
            return st
        et = self._enums.get(name)
        if et is not None:
            return et
        tt = self._traits.get(name)
        if tt is not None:
            return tt
        al = self._aliases.get(name)
        if al is not None:
            return al

        # Unknown type — might be a type parameter.
        return TypeVar(name=name)

    # ── Statement checking ────────────────────────────────────────

    def _check_statement(self, stmt: Union[Statement, Expression]) -> None:
        """Type-check a statement."""
        if isinstance(stmt, FunctionDef):
            self._check_function_def(stmt)
        elif isinstance(stmt, LetBinding):
            self._check_let_binding(stmt)
        elif isinstance(stmt, Assignment):
            self._check_assignment(stmt)
        elif isinstance(stmt, ExpressionStmt):
            if stmt.expr is not None:
                self._synthesize(stmt.expr)
        elif isinstance(stmt, ReturnStmt):
            self._check_return_stmt(stmt)
        elif isinstance(stmt, ForLoop):
            self._check_for_loop(stmt)
        elif isinstance(stmt, WhileLoop):
            self._check_while_loop(stmt)
        elif isinstance(stmt, Loop):
            if stmt.body is not None:
                self._check_block(stmt.body)
        elif isinstance(stmt, GuardStmt):
            self._check_guard_stmt(stmt)
        elif isinstance(stmt, ImplBlock):
            self._check_impl_block(stmt)
        elif isinstance(stmt, ConstDef):
            self._check_const_def(stmt)
        elif isinstance(stmt, (StructDef, EnumDef, TraitDef, TypeAlias, UseImport)):
            pass  # Already registered.
        elif isinstance(stmt, (BreakStmt, ContinueStmt)):
            pass
        elif isinstance(stmt, Expression):
            self._synthesize(stmt)

    def _check_function_def(self, node: FunctionDef) -> None:
        """Type-check a function definition body."""
        if node.body is None:
            return  # Trait method signature, no body.

        prev_env = self._env
        self._env = TypeEnv(parent=prev_env)
        prev_ret = self._current_return_type

        # Bind type parameters.
        for tp in node.type_params:
            self._env.define(tp.name, TypeVar(name=tp.name, bounds=tp.bounds))

        # Bind parameters.
        for p in node.params:
            if p.name == "self":
                self._env.define("self", TypeVar(name="Self"))
            elif p.type_annotation is not None:
                pt = self._resolve_type_expr(p.type_annotation)
                self._env.define(p.name, pt)
            else:
                self._env.define(p.name, TypeVar(name="?"))

        # Set expected return type.
        ret_type: ZyraType = UNIT_TYPE
        if node.return_type is not None:
            ret_type = self._resolve_type_expr(node.return_type)
        self._current_return_type = ret_type

        # Check body.
        body_type = self._check_block(node.body)

        # Verify body type matches declared return type.
        if node.return_type is not None and not self._types_compatible(body_type, ret_type):
            # Only report if body_type is not unit (implicit return).
            if not type_equals(body_type, UNIT_TYPE) and not type_equals(body_type, NEVER_TYPE):
                self._type_error(
                    "E301",
                    f"function '{node.name}' should return '{type_to_string(ret_type)}' "
                    f"but body evaluates to '{type_to_string(body_type)}'",
                    node.location,
                    "change the return type annotation or fix the function body",
                )

        self._current_return_type = prev_ret
        self._env = prev_env

    def _check_let_binding(self, node: LetBinding) -> None:
        """Type-check a let binding."""
        if node.value is None:
            return

        val_type = self._synthesize(node.value)

        if node.type_annotation is not None:
            expected = self._resolve_type_expr(node.type_annotation)
            if not self._types_compatible(val_type, expected):
                self._type_error(
                    "E300",
                    f"expected '{type_to_string(expected)}' but found '{type_to_string(val_type)}'",
                    node.location,
                    "change the type annotation or the initializer",
                )
            val_type = expected

        if node.name is not None:
            self._env.define(node.name, val_type)
        elif node.pattern is not None:
            self._bind_pattern_types(node.pattern, val_type)

    def _check_assignment(self, node: Assignment) -> None:
        """Type-check an assignment."""
        if node.target is not None:
            self._synthesize(node.target)
        if node.value is not None:
            self._synthesize(node.value)

    def _check_return_stmt(self, node: ReturnStmt) -> None:
        """Type-check a return statement."""
        if node.value is not None:
            val_type = self._synthesize(node.value)
            if self._current_return_type is not None:
                if not self._types_compatible(val_type, self._current_return_type):
                    self._type_error(
                        "E301",
                        f"return type '{type_to_string(val_type)}' does not match "
                        f"declared '{type_to_string(self._current_return_type)}'",
                        node.location,
                        "change the return type or the returned value",
                    )

    def _check_for_loop(self, node: ForLoop) -> None:
        """Type-check a for loop."""
        prev_env = self._env
        self._env = TypeEnv(parent=prev_env)

        if node.iterable is not None:
            iter_type = self._synthesize(node.iterable)
            # Deduce element type.
            elem_type: ZyraType = TypeVar(name="?")
            if isinstance(iter_type, ListType):
                elem_type = iter_type.element
            elif isinstance(iter_type, SetType):
                elem_type = iter_type.element
            elif isinstance(iter_type, MapType):
                elem_type = TupleType(elements=[iter_type.key, iter_type.value])

            if node.binding is not None:
                self._bind_pattern_types(node.binding, elem_type)

        if node.body is not None:
            self._check_block(node.body)

        self._env = prev_env

    def _check_while_loop(self, node: WhileLoop) -> None:
        """Type-check a while loop."""
        if node.condition is not None:
            cond_type = self._synthesize(node.condition)
            if not type_equals(cond_type, BOOL_TYPE) and not isinstance(cond_type, TypeVar):
                self._type_error(
                    "E314",
                    f"condition must be 'bool' but found '{type_to_string(cond_type)}'",
                    node.condition.location,
                    "use a comparison operator or convert to bool",
                )
        if node.body is not None:
            self._check_block(node.body)

    def _check_guard_stmt(self, node: GuardStmt) -> None:
        """Type-check a guard statement."""
        if node.condition is not None:
            self._synthesize(node.condition)
        if node.else_body is not None:
            self._check_block(node.else_body)

    def _check_impl_block(self, node: ImplBlock) -> None:
        """Type-check methods in an impl block."""
        prev_env = self._env
        self._env = TypeEnv(parent=prev_env)

        # Bind type params.
        for tp in node.type_params:
            self._env.define(tp.name, TypeVar(name=tp.name, bounds=tp.bounds))

        for method in node.methods:
            self._check_function_def(method)

        self._env = prev_env

    def _check_const_def(self, node: ConstDef) -> None:
        """Type-check a const definition."""
        if node.value is not None:
            val_type = self._synthesize(node.value)
            if node.type_annotation is not None:
                expected = self._resolve_type_expr(node.type_annotation)
                if not self._types_compatible(val_type, expected):
                    self._type_error(
                        "E300",
                        f"expected '{type_to_string(expected)}' but found '{type_to_string(val_type)}'",
                        node.location,
                        "fix the constant value or type annotation",
                    )

    # ── Block checking ────────────────────────────────────────────

    def _check_block(self, block: Block) -> ZyraType:
        """Type-check a block, returning the type of the last expression."""
        prev_env = self._env
        self._env = TypeEnv(parent=prev_env)

        result: ZyraType = UNIT_TYPE
        for i, stmt in enumerate(block.statements):
            is_last = i == len(block.statements) - 1
            if is_last and isinstance(stmt, Expression):
                result = self._synthesize(stmt)
            elif is_last and isinstance(stmt, ExpressionStmt) and stmt.expr is not None:
                result = self._synthesize(stmt.expr)
            else:
                self._check_statement(stmt)

        self._env = prev_env
        return result

    # ── Expression synthesis ──────────────────────────────────────

    def _synthesize(self, expr: Optional[Expression]) -> ZyraType:
        """Synthesize the type of an expression (bottom-up inference)."""
        if expr is None:
            return UNIT_TYPE

        t = self._synth_impl(expr)
        expr.resolved_type = t
        return t

    def _synth_impl(self, expr: Expression) -> ZyraType:
        """Core synthesis dispatch."""
        if isinstance(expr, IntLiteral):
            return INT_TYPE

        if isinstance(expr, FloatLiteral):
            return FLOAT_TYPE

        if isinstance(expr, BoolLiteral):
            return BOOL_TYPE

        if isinstance(expr, StringLiteral):
            return STR_TYPE

        if isinstance(expr, CharLiteral):
            return CHAR_TYPE

        if isinstance(expr, StringInterp):
            # All parts are valid; result is str.
            for part in expr.parts:
                self._synthesize(part)
            return STR_TYPE

        if isinstance(expr, Identifier):
            return self._synth_identifier(expr)

        if isinstance(expr, BinaryOp):
            return self._synth_binary_op(expr)

        if isinstance(expr, UnaryOp):
            return self._synth_unary_op(expr)

        if isinstance(expr, Call):
            return self._synth_call(expr)

        if isinstance(expr, MethodCall):
            return self._synth_method_call(expr)

        if isinstance(expr, FieldAccess):
            return self._synth_field_access(expr)

        if isinstance(expr, IndexAccess):
            return self._synth_index_access(expr)

        if isinstance(expr, ListLiteral):
            return self._synth_list_literal(expr)

        if isinstance(expr, MapLiteral):
            return self._synth_map_literal(expr)

        if isinstance(expr, TupleLiteral):
            return self._synth_tuple_literal(expr)

        if isinstance(expr, SetLiteral):
            return self._synth_set_literal(expr)

        if isinstance(expr, IfExpr):
            return self._synth_if_expr(expr)

        if isinstance(expr, MatchExpr):
            return self._synth_match_expr(expr)

        if isinstance(expr, Lambda):
            return self._synth_lambda(expr)

        if isinstance(expr, PipeExpr):
            return self._synth_pipe_expr(expr)

        if isinstance(expr, ComposeExpr):
            return self._synth_compose_expr(expr)

        if isinstance(expr, OptionalChain):
            return self._synth_optional_chain(expr)

        if isinstance(expr, NullCoalesce):
            return self._synth_null_coalesce(expr)

        if isinstance(expr, ErrorPropagate):
            return self._synth_error_propagate(expr)

        if isinstance(expr, StructInit):
            return self._synth_struct_init(expr)

        if isinstance(expr, EnumVariantInit):
            return self._synth_enum_variant_init(expr)

        if isinstance(expr, Spread):
            if expr.expr is not None:
                return self._synthesize(expr.expr)
            return TypeVar(name="?")

        if isinstance(expr, RangeExpr):
            if expr.start is not None:
                self._synthesize(expr.start)
            if expr.end is not None:
                self._synthesize(expr.end)
            return ListType(element=INT_TYPE)

        if isinstance(expr, Block):
            return self._check_block(expr)

        return TypeVar(name="?")

    # ── Specific synthesis methods ────────────────────────────────

    def _synth_identifier(self, expr: Identifier) -> ZyraType:
        """Synthesize type of an identifier by looking up the environment."""
        t = self._env.lookup(expr.name)
        if t is not None:
            return t
        # Check if it's a known type name used as a value.
        st = self._structs.get(expr.name)
        if st is not None:
            return st
        et = self._enums.get(expr.name)
        if et is not None:
            return et
        return TypeVar(name=expr.name)

    def _synth_binary_op(self, expr: BinaryOp) -> ZyraType:
        """Synthesize type of a binary operation."""
        left = self._synthesize(expr.left)
        right = self._synthesize(expr.right)
        op = expr.operator

        # Arithmetic: int op int -> int, float op float -> float.
        if op in ("+", "-", "*", "//", "%", "**"):
            if type_equals(left, INT_TYPE) and type_equals(right, INT_TYPE):
                return INT_TYPE
            if type_equals(left, FLOAT_TYPE) and type_equals(right, FLOAT_TYPE):
                return FLOAT_TYPE
            # String concatenation.
            if op == "+" and type_equals(left, STR_TYPE) and type_equals(right, STR_TYPE):
                return STR_TYPE
            # List concatenation.
            if op == "+" and isinstance(left, ListType) and isinstance(right, ListType):
                return left
            # Permissive for TypeVar (generic code).
            if isinstance(left, TypeVar) or isinstance(right, TypeVar):
                return left if not isinstance(left, TypeVar) else right
            if not type_equals(left, right):
                self._type_error(
                    "E306",
                    f"operator '{op}' cannot be applied to "
                    f"'{type_to_string(left)}' and '{type_to_string(right)}'",
                    expr.location,
                    f"'{op}' works with matching numeric types or strings",
                )
            return left

        if op == "/":
            # Division always returns float.
            if type_equals(left, INT_TYPE) and type_equals(right, INT_TYPE):
                return FLOAT_TYPE
            if type_equals(left, FLOAT_TYPE) and type_equals(right, FLOAT_TYPE):
                return FLOAT_TYPE
            if isinstance(left, TypeVar) or isinstance(right, TypeVar):
                return FLOAT_TYPE
            return FLOAT_TYPE

        # Comparison: returns bool.
        if op in ("==", "!=", "<", ">", "<=", ">="):
            return BOOL_TYPE

        # Logical: requires bool, returns bool.
        if op in ("and", "or"):
            return BOOL_TYPE

        # Bitwise operators: int -> int.
        if op in ("&", "|", "^", "<<", ">>"):
            return INT_TYPE

        return TypeVar(name="?")

    def _synth_unary_op(self, expr: UnaryOp) -> ZyraType:
        """Synthesize type of a unary operation."""
        operand = self._synthesize(expr.operand)
        if expr.operator == "-":
            return operand
        if expr.operator == "not":
            return BOOL_TYPE
        if expr.operator == "~":
            return INT_TYPE
        return operand

    def _synth_call(self, expr: Call) -> ZyraType:
        """Synthesize type of a function call."""
        callee_type = self._synthesize(expr.callee)

        # Synthesize argument types.
        arg_types: list[ZyraType] = []
        for arg in expr.arguments:
            if arg.value is not None:
                arg_types.append(self._synthesize(arg.value))

        if isinstance(callee_type, FunctionType):
            # Check argument types against parameter types.
            for i, (arg_t, param_t) in enumerate(
                zip(arg_types, callee_type.params),
            ):
                if not self._types_compatible(arg_t, param_t):
                    callee_name = ""
                    if isinstance(expr.callee, Identifier):
                        callee_name = expr.callee.name
                    self._type_error(
                        "E304",
                        f"argument {i + 1} of '{callee_name}' expected "
                        f"'{type_to_string(param_t)}' but got '{type_to_string(arg_t)}'",
                        expr.location,
                        "check the argument type",
                    )
            return callee_type.return_type

        # If callee is a struct type, it might be a constructor-like call.
        if isinstance(callee_type, StructType):
            return callee_type

        # If callee is an enum type, it might be a variant constructor.
        if isinstance(callee_type, EnumType):
            return callee_type

        # TypeVar — we can't infer, just pass through.
        if isinstance(callee_type, TypeVar):
            return TypeVar(name="?")

        return TypeVar(name="?")

    def _synth_method_call(self, expr: MethodCall) -> ZyraType:
        """Synthesize type of a method call."""
        obj_type = self._synthesize(expr.object)

        # Synthesize argument types.
        for arg in expr.arguments:
            if arg.value is not None:
                self._synthesize(arg.value)

        # Look up method on the object's type.
        type_name = self._type_name(obj_type)
        if type_name:
            ft = self._methods.get((type_name, expr.method))
            if ft is not None:
                return ft.return_type

        # Built-in methods on collections.
        if isinstance(obj_type, ListType):
            if expr.method == "len":
                return INT_TYPE
            if expr.method in ("push", "append"):
                return obj_type
            if expr.method in ("pop", "remove"):
                return obj_type.element
            if expr.method == "contains":
                return BOOL_TYPE
            if expr.method == "is_empty":
                return BOOL_TYPE

        if isinstance(obj_type, (OptionType, ResultType)):
            if expr.method == "is_some" or expr.method == "is_ok":
                return BOOL_TYPE
            if expr.method == "is_none" or expr.method == "is_err":
                return BOOL_TYPE
            if expr.method == "unwrap":
                if isinstance(obj_type, OptionType):
                    return obj_type.inner
                if isinstance(obj_type, ResultType):
                    return obj_type.ok

        if isinstance(obj_type, StructType):
            # Check field access as method (auto-getter).
            if expr.method in obj_type.fields:
                return obj_type.fields[expr.method]

        # TypeVar — permissive in generic code.
        if isinstance(obj_type, TypeVar):
            return TypeVar(name="?")

        return TypeVar(name="?")

    def _synth_field_access(self, expr: FieldAccess) -> ZyraType:
        """Synthesize type of field access."""
        obj_type = self._synthesize(expr.object)

        if isinstance(obj_type, StructType):
            ft = obj_type.fields.get(expr.field)
            if ft is not None:
                return ft
            self._type_error(
                "E310",
                f"type '{obj_type.name}' has no field '{expr.field}'",
                expr.location,
                f"available fields: {', '.join(obj_type.fields.keys())}",
            )
            return TypeVar(name="?")

        if isinstance(obj_type, TupleType):
            # Tuple field access by index: tuple.0, tuple.1, etc.
            try:
                idx = int(expr.field)
                if 0 <= idx < len(obj_type.elements):
                    return obj_type.elements[idx]
            except ValueError:
                pass

        # Module-qualified access: module.name.
        if isinstance(obj_type, TypeVar) or type_equals(obj_type, UNIT_TYPE):
            return TypeVar(name="?")

        return TypeVar(name="?")

    def _synth_index_access(self, expr: IndexAccess) -> ZyraType:
        """Synthesize type of index access."""
        obj_type = self._synthesize(expr.object)
        if expr.index is not None:
            self._synthesize(expr.index)

        if isinstance(obj_type, ListType):
            return obj_type.element
        if isinstance(obj_type, MapType):
            return obj_type.value
        if isinstance(obj_type, TupleType):
            return TypeVar(name="?")  # Dynamic index.
        if type_equals(obj_type, STR_TYPE):
            return CHAR_TYPE
        if isinstance(obj_type, TypeVar):
            return TypeVar(name="?")

        return TypeVar(name="?")

    def _synth_list_literal(self, expr: ListLiteral) -> ZyraType:
        """Synthesize type of a list literal."""
        if not expr.elements:
            return ListType(element=TypeVar(name="?"))
        elem_types = [self._synthesize(e) for e in expr.elements]
        # Use the first concrete element type.
        first = elem_types[0]
        return ListType(element=first)

    def _synth_map_literal(self, expr: MapLiteral) -> ZyraType:
        """Synthesize type of a map literal."""
        if not expr.entries:
            return MapType(key=TypeVar(name="?"), value=TypeVar(name="?"))
        key_type = self._synthesize(expr.entries[0][0])
        val_type = self._synthesize(expr.entries[0][1])
        for k, v in expr.entries[1:]:
            self._synthesize(k)
            self._synthesize(v)
        return MapType(key=key_type, value=val_type)

    def _synth_tuple_literal(self, expr: TupleLiteral) -> ZyraType:
        """Synthesize type of a tuple literal."""
        elem_types = [self._synthesize(e) for e in expr.elements]
        return TupleType(elements=elem_types)

    def _synth_set_literal(self, expr: SetLiteral) -> ZyraType:
        """Synthesize type of a set literal."""
        if not expr.elements:
            return SetType(element=TypeVar(name="?"))
        elem_types = [self._synthesize(e) for e in expr.elements]
        return SetType(element=elem_types[0])

    def _synth_if_expr(self, expr: IfExpr) -> ZyraType:
        """Synthesize type of an if expression."""
        if expr.condition is not None:
            cond_type = self._synthesize(expr.condition)
            if not type_equals(cond_type, BOOL_TYPE) and not isinstance(cond_type, TypeVar):
                self._type_error(
                    "E314",
                    f"condition must be 'bool' but found '{type_to_string(cond_type)}'",
                    expr.condition.location,
                    "use a comparison operator or convert to bool",
                )

        then_type: ZyraType = UNIT_TYPE
        if expr.then_body is not None:
            then_type = self._check_block(expr.then_body)

        for cond, body in expr.else_if_clauses:
            self._synthesize(cond)
            self._check_block(body)

        if expr.else_body is not None:
            self._check_block(expr.else_body)

        return then_type

    def _synth_match_expr(self, expr: MatchExpr) -> ZyraType:
        """Synthesize type of a match expression."""
        if expr.subject is not None:
            self._synthesize(expr.subject)

        result_type: ZyraType = UNIT_TYPE
        for i, arm in enumerate(expr.arms):
            prev_env = self._env
            self._env = TypeEnv(parent=prev_env)

            # Bind pattern variables.
            if arm.pattern is not None:
                self._bind_match_pattern(arm.pattern)

            if arm.guard is not None:
                self._synthesize(arm.guard)

            if arm.body is not None:
                arm_type = self._synthesize(arm.body)
                if i == 0:
                    result_type = arm_type

            self._env = prev_env

        return result_type

    def _synth_lambda(self, expr: Lambda) -> ZyraType:
        """Synthesize type of a lambda expression."""
        prev_env = self._env
        self._env = TypeEnv(parent=prev_env)

        param_types: list[ZyraType] = []
        for p in expr.params:
            if p.type_annotation is not None:
                pt = self._resolve_type_expr(p.type_annotation)
                self._env.define(p.name, pt)
                param_types.append(pt)
            else:
                tv = TypeVar(name=p.name)
                self._env.define(p.name, tv)
                param_types.append(tv)

        ret_type: ZyraType = UNIT_TYPE
        if expr.body is not None:
            ret_type = self._synthesize(expr.body)

        self._env = prev_env
        return FunctionType(params=param_types, return_type=ret_type)

    def _synth_pipe_expr(self, expr: PipeExpr) -> ZyraType:
        """Synthesize type of a pipe expression: value |> func."""
        left_type = self._synthesize(expr.left)
        right_type = self._synthesize(expr.right)

        if isinstance(right_type, FunctionType) and right_type.params:
            return right_type.return_type

        # If right is a call expression, the pipe inserts left as first arg.
        return TypeVar(name="?")

    def _synth_compose_expr(self, expr: ComposeExpr) -> ZyraType:
        """Synthesize type of function composition: f >> g."""
        self._synthesize(expr.left)
        right_type = self._synthesize(expr.right)

        if isinstance(right_type, FunctionType):
            return right_type
        return TypeVar(name="?")

    def _synth_optional_chain(self, expr: OptionalChain) -> ZyraType:
        """Synthesize type of optional chain: x?.field."""
        obj_type = self._synthesize(expr.object)

        if isinstance(obj_type, OptionType):
            inner = obj_type.inner
            if isinstance(inner, StructType):
                ft = inner.fields.get(expr.field)
                if ft is not None:
                    return OptionType(inner=ft)
            return OptionType(inner=TypeVar(name="?"))

        return OptionType(inner=TypeVar(name="?"))

    def _synth_null_coalesce(self, expr: NullCoalesce) -> ZyraType:
        """Synthesize type of null coalescing: x ?? default."""
        left_type = self._synthesize(expr.left)
        right_type = self._synthesize(expr.right)

        if isinstance(left_type, OptionType):
            return right_type  # Unwraps to the default type.

        return right_type

    def _synth_error_propagate(self, expr: ErrorPropagate) -> ZyraType:
        """Synthesize type of error propagation: expr!"""
        inner_type = self._synthesize(expr.expr)

        if isinstance(inner_type, ResultType):
            # On Ok, evaluates to the ok type.
            # On Err, returns from the enclosing function.
            if self._current_return_type is not None:
                if not isinstance(self._current_return_type, ResultType):
                    self._type_error(
                        "E308",
                        "`!` can only be used inside a function that returns Result[T, E]",
                        expr.location,
                        "wrap the function's return type in Result",
                    )
            return inner_type.ok

        return TypeVar(name="?")

    def _synth_struct_init(self, expr: StructInit) -> ZyraType:
        """Synthesize type of struct initialization."""
        st = self._structs.get(expr.struct_name)

        for fi in expr.fields:
            if fi.value is not None:
                self._synthesize(fi.value)

        if expr.spread is not None:
            self._synthesize(expr.spread)

        if st is not None:
            return st

        return TypeVar(name=expr.struct_name)

    def _synth_enum_variant_init(self, expr: EnumVariantInit) -> ZyraType:
        """Synthesize type of enum variant initialization."""
        for f in expr.fields:
            self._synthesize(f)

        # Look up enum type.
        if expr.enum_name is not None:
            et = self._enums.get(expr.enum_name)
            if et is not None:
                return et

        return TypeVar(name=expr.variant)

    # ── Pattern type binding ──────────────────────────────────────

    def _bind_pattern_types(self, pattern: Any, value_type: ZyraType) -> None:
        """Bind types for variables introduced by a pattern."""
        from zyra.src.ast_nodes import (
            EnumPattern,
            OrPattern,
            RestPattern,
            StructPattern,
            TuplePattern,
            VariablePattern,
            WildcardPattern,
        )

        if isinstance(pattern, VariablePattern):
            self._env.define(pattern.name, value_type)
        elif isinstance(pattern, TuplePattern):
            if isinstance(value_type, TupleType):
                for i, elem in enumerate(pattern.elements):
                    et = value_type.elements[i] if i < len(value_type.elements) else TypeVar(name="?")
                    self._bind_pattern_types(elem, et)
            else:
                for elem in pattern.elements:
                    self._bind_pattern_types(elem, TypeVar(name="?"))
        elif isinstance(pattern, EnumPattern):
            # Extract variant field types.
            for sub in pattern.fields:
                self._bind_pattern_types(sub, TypeVar(name="?"))
        elif isinstance(pattern, StructPattern):
            for fp in pattern.fields:
                if fp.pattern is not None:
                    self._bind_pattern_types(fp.pattern, TypeVar(name="?"))
                else:
                    self._env.define(fp.name, TypeVar(name="?"))
        elif isinstance(pattern, OrPattern):
            if pattern.patterns:
                self._bind_pattern_types(pattern.patterns[0], value_type)
        elif isinstance(pattern, RestPattern):
            if pattern.name:
                self._env.define(pattern.name, value_type)
        elif isinstance(pattern, WildcardPattern):
            pass

    def _bind_match_pattern(self, pattern: Any) -> None:
        """Bind names from a match arm pattern with TypeVar types."""
        from zyra.src.ast_nodes import (
            EnumPattern,
            OrPattern,
            StructPattern,
            TuplePattern,
            VariablePattern,
            WildcardPattern,
        )

        if isinstance(pattern, VariablePattern):
            self._env.define(pattern.name, TypeVar(name=pattern.name))
        elif isinstance(pattern, TuplePattern):
            for elem in pattern.elements:
                self._bind_match_pattern(elem)
        elif isinstance(pattern, EnumPattern):
            for sub in pattern.fields:
                self._bind_match_pattern(sub)
        elif isinstance(pattern, StructPattern):
            for fp in pattern.fields:
                if fp.pattern is not None:
                    self._bind_match_pattern(fp.pattern)
                else:
                    self._env.define(fp.name, TypeVar(name=fp.name))
        elif isinstance(pattern, OrPattern):
            if pattern.patterns:
                self._bind_match_pattern(pattern.patterns[0])
        elif isinstance(pattern, WildcardPattern):
            pass

    # ── Type compatibility ────────────────────────────────────────

    def _types_compatible(self, actual: ZyraType, expected: ZyraType) -> bool:
        """Check if actual type is compatible with expected type.

        More permissive than type_equals — allows TypeVar to match anything
        and treats ``never`` as the bottom type (assignable to everything).
        """
        # Never (bottom type) is assignable to any type.
        if isinstance(actual, PrimitiveType) and actual.kind == PrimitiveKind.NEVER:
            return True

        # TypeVar matches anything (unresolved generics).
        if isinstance(actual, TypeVar) or isinstance(expected, TypeVar):
            return True

        return type_equals(actual, expected)

    def _type_name(self, t: ZyraType) -> str:
        """Get the type name for method lookup."""
        if isinstance(t, StructType):
            return t.name
        if isinstance(t, EnumType):
            return t.name
        return ""

    # ── Error helper ──────────────────────────────────────────────

    def _type_error(
        self, code: str, message: str, location: SourceLocation, hint: str,
    ) -> None:
        """Add a TYPE category error."""
        self._errors.add(ZyraError(
            code=code,
            category=ErrorCategory.TYPE,
            message=message,
            location=ErrSourceLocation(
                file=location.file,
                line=location.line,
                column=location.column,
                end_line=location.end_line,
                end_column=location.end_column,
            ),
            source_line="(source unavailable)",
            hint=hint,
        ))
