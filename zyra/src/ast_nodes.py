"""AST node definitions for the Zyra programming language.

Every AST node is a dataclass with slots=True carrying:
- location: precise source position (file, line, col, end_line, end_col)
- resolved_type: filled by the type checker (None until then)
- metadata: extensible dict for compiler passes

Node hierarchy:
- ASTNode (base)
  - Module, declarations, statements, expressions, patterns, type expressions
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Optional, Union


# ── Source Location ────────────────────────────────────────────────

@dataclass(slots=True, frozen=True)
class SourceLocation:
    """Precise source position for AST nodes and error reporting.

    Attributes:
        file: Source file path.
        line: 1-based starting line.
        column: 1-based starting column.
        end_line: 1-based ending line.
        end_column: 1-based ending column (exclusive).
    """

    file: str
    line: int
    column: int
    end_line: int
    end_column: int


# Sentinel for unresolved types
_NO_LOC = SourceLocation(file="<unknown>", line=0, column=0, end_line=0, end_column=0)


# ── Forward type references ────────────────────────────────────────

# ZyraType will be defined in types.py; here we use Any to avoid circular imports.
# The type checker will populate resolved_type with actual ZyraType instances.
ZyraTypeRef = Any


# ── Type Expressions (annotations in source) ──────────────────────

@dataclass(slots=True)
class TypeExpr:
    """Base class for type expressions in source annotations."""

    location: SourceLocation = field(default=_NO_LOC)


@dataclass(slots=True)
class TypeName(TypeExpr):
    """Simple type name: int, str, bool, MyStruct, etc.

    Attributes:
        name: The type identifier.
    """

    name: str = ""


@dataclass(slots=True)
class TypeGeneric(TypeExpr):
    """Generic type application: Stack[int], Result[T, E], etc.

    Attributes:
        name: The base type name.
        args: Type arguments.
    """

    name: str = ""
    args: list[TypeExpr] = field(default_factory=list)


@dataclass(slots=True)
class TypeTuple(TypeExpr):
    """Tuple type: (int, str, bool).

    Attributes:
        elements: Element types.
    """

    elements: list[TypeExpr] = field(default_factory=list)


@dataclass(slots=True)
class TypeList(TypeExpr):
    """List type: [int].

    Attributes:
        element: The element type.
    """

    element: Optional[TypeExpr] = None


@dataclass(slots=True)
class TypeMap(TypeExpr):
    """Map type: {str: int}.

    Attributes:
        key: Key type.
        value: Value type.
    """

    key: Optional[TypeExpr] = None
    value: Optional[TypeExpr] = None


@dataclass(slots=True)
class TypeSet(TypeExpr):
    """Set type: {int}.

    Attributes:
        element: Element type.
    """

    element: Optional[TypeExpr] = None


@dataclass(slots=True)
class TypeFunction(TypeExpr):
    """Function type: (int, str) -> bool.

    Attributes:
        params: Parameter types.
        return_type: Return type.
    """

    params: list[TypeExpr] = field(default_factory=list)
    return_type: Optional[TypeExpr] = None


# ── Type Parameters (in generic definitions) ──────────────────────

@dataclass(slots=True)
class TypeParam:
    """Generic type parameter with optional bounds: T, T: Printable, T: A + B.

    Attributes:
        name: Parameter name.
        bounds: Trait bound names.
        location: Source location.
    """

    name: str = ""
    bounds: list[str] = field(default_factory=list)
    location: SourceLocation = field(default=_NO_LOC)


# ── Patterns (for match arms and destructuring) ──────────────────

@dataclass(slots=True)
class Pattern:
    """Base class for all pattern types."""

    location: SourceLocation = field(default=_NO_LOC)


@dataclass(slots=True)
class LiteralPattern(Pattern):
    """Literal value pattern: 42, "hello", true.

    Attributes:
        value: The literal AST node.
    """

    value: Optional[Expression] = None


@dataclass(slots=True)
class VariablePattern(Pattern):
    """Variable binding pattern: x, name.

    Attributes:
        name: The variable name to bind.
    """

    name: str = ""


@dataclass(slots=True)
class WildcardPattern(Pattern):
    """Wildcard pattern: _ (matches anything, binds nothing)."""

    pass


@dataclass(slots=True)
class TuplePattern(Pattern):
    """Tuple destructuring pattern: (a, b, c).

    Attributes:
        elements: Sub-patterns for each element.
    """

    elements: list[Pattern] = field(default_factory=list)


@dataclass(slots=True)
class StructPattern(Pattern):
    """Struct destructuring pattern: {name, age} or {name, age: years}.

    Attributes:
        struct_name: Optional qualifying struct name.
        fields: Field patterns.
    """

    struct_name: Optional[str] = None
    fields: list[FieldPattern] = field(default_factory=list)


@dataclass(slots=True)
class FieldPattern:
    """A field within a struct pattern.

    Attributes:
        name: Field name.
        pattern: Optional sub-pattern (None = bind to same name).
        location: Source location.
    """

    name: str = ""
    pattern: Optional[Pattern] = None
    location: SourceLocation = field(default=_NO_LOC)


@dataclass(slots=True)
class EnumPattern(Pattern):
    """Enum variant pattern: Some(x), Err(e), Shape.Circle(radius).

    Attributes:
        enum_name: Optional qualifying enum name (e.g. "Shape").
        variant: Variant name (e.g. "Circle").
        fields: Sub-patterns for variant data.
    """

    enum_name: Optional[str] = None
    variant: str = ""
    fields: list[Pattern] = field(default_factory=list)


@dataclass(slots=True)
class OrPattern(Pattern):
    """Or-pattern: 1 | 2 | 3.

    Attributes:
        patterns: Alternative patterns.
    """

    patterns: list[Pattern] = field(default_factory=list)


@dataclass(slots=True)
class RangePattern(Pattern):
    """Range pattern: 1..10 or 1..=10.

    Attributes:
        start: Range start expression.
        end: Range end expression.
        inclusive: True for ..=, False for ..
    """

    start: Optional[Expression] = None
    end: Optional[Expression] = None
    inclusive: bool = False


@dataclass(slots=True)
class RestPattern(Pattern):
    """Rest pattern for list destructuring: ..rest or just ..

    Attributes:
        name: Optional name to bind the rest to.
    """

    name: Optional[str] = None


# ── Expressions ───────────────────────────────────────────────────

@dataclass(slots=True)
class Expression:
    """Base class for all expression nodes."""

    location: SourceLocation = field(default=_NO_LOC)
    resolved_type: ZyraTypeRef = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IntLiteral(Expression):
    """Integer literal: 42, 1_000.

    Attributes:
        value: The integer value.
    """

    value: int = 0


@dataclass(slots=True)
class FloatLiteral(Expression):
    """Float literal: 3.14.

    Attributes:
        value: The float value.
    """

    value: float = 0.0


@dataclass(slots=True)
class BoolLiteral(Expression):
    """Boolean literal: true or false.

    Attributes:
        value: The boolean value.
    """

    value: bool = False


@dataclass(slots=True)
class StringLiteral(Expression):
    """Plain string literal: "hello".

    Attributes:
        value: The string content (escapes resolved).
    """

    value: str = ""


@dataclass(slots=True)
class CharLiteral(Expression):
    """Character literal: 'a'.

    Attributes:
        value: The single character.
    """

    value: str = ""


@dataclass(slots=True)
class StringInterp(Expression):
    """Interpolated string: "hello {name}, you are {age}".

    Attributes:
        parts: Alternating StringLiteral and expression nodes.
    """

    parts: list[Expression] = field(default_factory=list)


@dataclass(slots=True)
class ListLiteral(Expression):
    """List literal: [1, 2, 3].

    Attributes:
        elements: List element expressions.
    """

    elements: list[Expression] = field(default_factory=list)


@dataclass(slots=True)
class MapLiteral(Expression):
    """Map literal: {"a": 1, "b": 2}.

    Attributes:
        entries: Key-value pairs.
    """

    entries: list[tuple[Expression, Expression]] = field(default_factory=list)


@dataclass(slots=True)
class TupleLiteral(Expression):
    """Tuple literal: (1, "hello", true).

    Attributes:
        elements: Tuple element expressions.
    """

    elements: list[Expression] = field(default_factory=list)


@dataclass(slots=True)
class SetLiteral(Expression):
    """Set literal: {"a", "b", "c"}.

    Attributes:
        elements: Set element expressions.
    """

    elements: list[Expression] = field(default_factory=list)


@dataclass(slots=True)
class Identifier(Expression):
    """Variable or name reference: x, my_func, Point.

    Attributes:
        name: The identifier string.
    """

    name: str = ""


@dataclass(slots=True)
class BinaryOp(Expression):
    """Binary operator expression: a + b, x == y.

    Attributes:
        left: Left operand.
        operator: Operator string (+, -, *, /, etc.).
        right: Right operand.
    """

    left: Optional[Expression] = None
    operator: str = ""
    right: Optional[Expression] = None


@dataclass(slots=True)
class UnaryOp(Expression):
    """Unary operator expression: -x, not flag.

    Attributes:
        operator: Operator string (-, not, ~).
        operand: The operand expression.
    """

    operator: str = ""
    operand: Optional[Expression] = None


@dataclass(slots=True)
class Argument:
    """Function call argument, optionally named.

    Attributes:
        name: Optional keyword argument name.
        value: The argument expression.
        location: Source location.
    """

    name: Optional[str] = None
    value: Optional[Expression] = None
    location: SourceLocation = field(default=_NO_LOC)


@dataclass(slots=True)
class Call(Expression):
    """Function or constructor call: f(x), Point.new().

    Attributes:
        callee: The function expression being called.
        arguments: Positional and named arguments.
    """

    callee: Optional[Expression] = None
    arguments: list[Argument] = field(default_factory=list)


@dataclass(slots=True)
class MethodCall(Expression):
    """Method call: obj.method(args).

    Attributes:
        object: The receiver expression.
        method: Method name.
        arguments: Method arguments.
    """

    object: Optional[Expression] = None
    method: str = ""
    arguments: list[Argument] = field(default_factory=list)


@dataclass(slots=True)
class FieldAccess(Expression):
    """Field access: point.x, user.name.

    Attributes:
        object: The object expression.
        field: Field name.
    """

    object: Optional[Expression] = None
    field: str = ""


@dataclass(slots=True)
class IndexAccess(Expression):
    """Index access: list[0], map["key"].

    Attributes:
        object: The collection expression.
        index: The index expression.
    """

    object: Optional[Expression] = None
    index: Optional[Expression] = None


@dataclass(slots=True)
class IfExpr(Expression):
    """If expression (also statement): if cond { } else if { } else { }.

    Attributes:
        condition: The boolean condition.
        then_body: The then-branch block.
        else_if_clauses: List of (condition, block) for else-if chains.
        else_body: Optional else block.
    """

    condition: Optional[Expression] = None
    then_body: Optional[Block] = None
    else_if_clauses: list[tuple[Expression, Block]] = field(default_factory=list)
    else_body: Optional[Block] = None


@dataclass(slots=True)
class MatchArm:
    """A single arm in a match expression.

    Attributes:
        pattern: The pattern to match.
        guard: Optional guard condition (if expr after pattern).
        body: The body expression or block.
        location: Source location.
    """

    pattern: Optional[Pattern] = None
    guard: Optional[Expression] = None
    body: Optional[Expression] = None
    location: SourceLocation = field(default=_NO_LOC)


@dataclass(slots=True)
class MatchExpr(Expression):
    """Match expression: match value { arms }.

    Attributes:
        subject: The expression being matched.
        arms: List of match arms.
    """

    subject: Optional[Expression] = None
    arms: list[MatchArm] = field(default_factory=list)


@dataclass(slots=True)
class Lambda(Expression):
    """Lambda / anonymous function: |x: int| x * 2.

    Attributes:
        params: Lambda parameters.
        return_type: Optional return type annotation.
        body: Body expression or block.
    """

    params: list[Parameter] = field(default_factory=list)
    return_type: Optional[TypeExpr] = None
    body: Optional[Expression] = None


@dataclass(slots=True)
class PipeExpr(Expression):
    """Pipe expression: value |> function.

    Attributes:
        left: Left operand (value being piped).
        right: Right operand (function receiving the value).
    """

    left: Optional[Expression] = None
    right: Optional[Expression] = None


@dataclass(slots=True)
class ComposeExpr(Expression):
    """Function composition: f >> g.

    Attributes:
        left: First function.
        right: Second function.
    """

    left: Optional[Expression] = None
    right: Optional[Expression] = None


@dataclass(slots=True)
class OptionalChain(Expression):
    """Optional chaining: value?.field.

    Attributes:
        object: The optional expression.
        field: Field name to access.
    """

    object: Optional[Expression] = None
    field: str = ""


@dataclass(slots=True)
class NullCoalesce(Expression):
    """Null coalescing: value ?? default.

    Attributes:
        left: The optional expression.
        right: The default value.
    """

    left: Optional[Expression] = None
    right: Optional[Expression] = None


@dataclass(slots=True)
class ErrorPropagate(Expression):
    """Error propagation: expr!

    Attributes:
        expr: The Result expression to propagate.
    """

    expr: Optional[Expression] = None


@dataclass(slots=True)
class FieldInit:
    """Field initialization in struct/enum instantiation.

    Attributes:
        name: Field name.
        value: Field value expression.
        location: Source location.
    """

    name: str = ""
    value: Optional[Expression] = None
    location: SourceLocation = field(default=_NO_LOC)


@dataclass(slots=True)
class StructInit(Expression):
    """Struct instantiation: Point { x: 1.0, y: 2.0 }.

    Attributes:
        struct_name: The struct type name.
        fields: Field initializations.
        spread: Optional spread expression (..other).
    """

    struct_name: str = ""
    fields: list[FieldInit] = field(default_factory=list)
    spread: Optional[Expression] = None


@dataclass(slots=True)
class EnumVariantInit(Expression):
    """Enum variant construction: Shape.Circle(radius: 5.0), Some(42).

    Attributes:
        enum_name: Optional qualifying enum name.
        variant: Variant name.
        fields: Variant data fields.
    """

    enum_name: Optional[str] = None
    variant: str = ""
    fields: list[Expression] = field(default_factory=list)


@dataclass(slots=True)
class Spread(Expression):
    """Spread operator: ..expr in list or struct context.

    Attributes:
        expr: The expression being spread.
    """

    expr: Optional[Expression] = None


@dataclass(slots=True)
class RangeExpr(Expression):
    """Range expression: 0..10 or 0..=10.

    Attributes:
        start: Start expression.
        end: End expression.
        inclusive: True for ..=, False for ..
    """

    start: Optional[Expression] = None
    end: Optional[Expression] = None
    inclusive: bool = False


# ── Statements ────────────────────────────────────────────────────

@dataclass(slots=True)
class Statement:
    """Base class for all statement nodes."""

    location: SourceLocation = field(default=_NO_LOC)
    resolved_type: ZyraTypeRef = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Block(Expression):
    """Block of statements: { stmt1; stmt2; expr }.

    The last element, if an expression, is the block's value.

    Attributes:
        statements: Ordered list of statements/expressions in the block.
    """

    statements: list[Union[Statement, Expression]] = field(default_factory=list)


@dataclass(slots=True)
class LetBinding(Statement):
    """Let binding: let [mut] name [: Type] = expr.

    Attributes:
        name: Variable name (simple binding).
        pattern: Destructuring pattern (alternative to name).
        type_annotation: Optional type annotation.
        value: Initializer expression.
        is_mutable: True if declared with mut.
    """

    name: Optional[str] = None
    pattern: Optional[Pattern] = None
    type_annotation: Optional[TypeExpr] = None
    value: Optional[Expression] = None
    is_mutable: bool = False


@dataclass(slots=True)
class Assignment(Statement):
    """Assignment: target = value, target += value, etc.

    Attributes:
        target: Assignment target expression.
        operator: Optional compound operator (+=, -=, etc.) or None for plain =.
        value: The value expression.
    """

    target: Optional[Expression] = None
    operator: Optional[str] = None
    value: Optional[Expression] = None


@dataclass(slots=True)
class ExpressionStmt(Statement):
    """Expression used as a statement (value discarded).

    Attributes:
        expr: The expression.
    """

    expr: Optional[Expression] = None


@dataclass(slots=True)
class ReturnStmt(Statement):
    """Return statement: return expr.

    Attributes:
        value: Optional return value.
    """

    value: Optional[Expression] = None


@dataclass(slots=True)
class BreakStmt(Statement):
    """Break statement: break or break:label.

    Attributes:
        label: Optional loop label to break from.
    """

    label: Optional[str] = None


@dataclass(slots=True)
class ContinueStmt(Statement):
    """Continue statement: continue or continue:label.

    Attributes:
        label: Optional loop label.
    """

    label: Optional[str] = None


@dataclass(slots=True)
class ForLoop(Statement):
    """For loop: for [: label] binding in iterable { body }.

    Attributes:
        label: Optional loop label.
        binding: Loop variable pattern.
        iterable: The collection/range expression.
        body: Loop body block.
    """

    label: Optional[str] = None
    binding: Optional[Pattern] = None
    iterable: Optional[Expression] = None
    body: Optional[Block] = None


@dataclass(slots=True)
class WhileLoop(Statement):
    """While loop: while condition { body }.

    Attributes:
        condition: Loop condition.
        body: Loop body block.
    """

    condition: Optional[Expression] = None
    body: Optional[Block] = None


@dataclass(slots=True)
class Loop(Statement):
    """Infinite loop: loop { body }.

    Attributes:
        label: Optional loop label.
        body: Loop body block.
    """

    label: Optional[str] = None
    body: Optional[Block] = None


@dataclass(slots=True)
class GuardStmt(Statement):
    """Guard statement: guard condition else { early_exit }.

    Attributes:
        condition: The guard condition.
        else_body: Block executed when condition is false (must diverge).
    """

    condition: Optional[Expression] = None
    else_body: Optional[Block] = None


# ── Declarations ──────────────────────────────────────────────────

@dataclass(slots=True)
class Parameter:
    """Function parameter definition.

    Attributes:
        name: Parameter name.
        type_annotation: Type annotation.
        default: Optional default value expression.
        is_variadic: True if this is a ..T variadic parameter.
        location: Source location.
    """

    name: str = ""
    type_annotation: Optional[TypeExpr] = None
    default: Optional[Expression] = None
    is_variadic: bool = False
    location: SourceLocation = field(default=_NO_LOC)


@dataclass(slots=True)
class Field:
    """Struct field definition.

    Attributes:
        name: Field name.
        type_annotation: Field type.
        location: Source location.
    """

    name: str = ""
    type_annotation: Optional[TypeExpr] = None
    location: SourceLocation = field(default=_NO_LOC)


@dataclass(slots=True)
class EnumVariant:
    """Enum variant definition.

    Attributes:
        name: Variant name.
        fields: Variant data fields (empty if no data).
        location: Source location.
    """

    name: str = ""
    fields: list[Field] = field(default_factory=list)
    location: SourceLocation = field(default=_NO_LOC)


@dataclass(slots=True)
class FunctionDef(Statement):
    """Function definition: [pub] [pure] fn name[T](params) -> Type { body }.

    Attributes:
        name: Function name.
        type_params: Generic type parameters.
        params: Function parameters.
        return_type: Optional return type annotation.
        body: Function body block.
        is_pure: True if declared with pure keyword.
        is_pub: True if declared with pub keyword.
    """

    name: str = ""
    type_params: list[TypeParam] = field(default_factory=list)
    params: list[Parameter] = field(default_factory=list)
    return_type: Optional[TypeExpr] = None
    body: Optional[Block] = None
    is_pure: bool = False
    is_pub: bool = False


@dataclass(slots=True)
class StructDef(Statement):
    """Struct definition: [pub] struct Name[T] { fields }.

    Attributes:
        name: Struct name.
        type_params: Generic type parameters.
        fields: Struct fields.
        is_pub: True if declared with pub.
    """

    name: str = ""
    type_params: list[TypeParam] = field(default_factory=list)
    fields: list[Field] = field(default_factory=list)
    is_pub: bool = False


@dataclass(slots=True)
class EnumDef(Statement):
    """Enum definition: [pub] enum Name[T] { variants }.

    Attributes:
        name: Enum name.
        type_params: Generic type parameters.
        variants: Enum variants.
        is_pub: True if declared with pub.
    """

    name: str = ""
    type_params: list[TypeParam] = field(default_factory=list)
    variants: list[EnumVariant] = field(default_factory=list)
    is_pub: bool = False


@dataclass(slots=True)
class TraitDef(Statement):
    """Trait definition: [pub] trait Name[T] { method signatures }.

    Attributes:
        name: Trait name.
        type_params: Generic type parameters.
        methods: Trait method signatures (FunctionDef with no body or with body).
        is_pub: True if declared with pub.
    """

    name: str = ""
    type_params: list[TypeParam] = field(default_factory=list)
    methods: list[FunctionDef] = field(default_factory=list)
    is_pub: bool = False


@dataclass(slots=True)
class ImplBlock(Statement):
    """Implementation block: impl [Trait for] Type { methods }.

    Attributes:
        type_params: Generic type parameters.
        trait_name: Optional trait being implemented.
        target_type: The type being implemented on.
        methods: Method implementations.
    """

    type_params: list[TypeParam] = field(default_factory=list)
    trait_name: Optional[str] = None
    target_type: Optional[TypeExpr] = None
    methods: list[FunctionDef] = field(default_factory=list)


@dataclass(slots=True)
class TypeAlias(Statement):
    """Type alias: [pub] type Name = TypeExpr.

    Attributes:
        name: Alias name.
        type_expr: The aliased type.
        is_pub: True if declared with pub.
    """

    name: str = ""
    type_expr: Optional[TypeExpr] = None
    is_pub: bool = False


@dataclass(slots=True)
class ConstDef(Statement):
    """Constant definition: [pub] const NAME: Type = value.

    Attributes:
        name: Constant name.
        type_annotation: Required type annotation.
        value: Constant value expression.
        is_pub: True if declared with pub.
    """

    name: str = ""
    type_annotation: Optional[TypeExpr] = None
    value: Optional[Expression] = None
    is_pub: bool = False


@dataclass(slots=True)
class ImportName:
    """A single name in a use import, optionally aliased.

    Attributes:
        name: The imported name.
        alias: Optional alias (as clause).
        location: Source location.
    """

    name: str = ""
    alias: Optional[str] = None
    location: SourceLocation = field(default=_NO_LOC)


@dataclass(slots=True)
class UseImport(Statement):
    """Use import statement: use path.{names} [as alias].

    Attributes:
        module_path: Dotted module path segments.
        names: Optional specific named imports.
        alias: Optional alias for the whole module.
    """

    module_path: list[str] = field(default_factory=list)
    names: Optional[list[ImportName]] = None
    alias: Optional[str] = None


# ── Module (top-level) ────────────────────────────────────────────

@dataclass(slots=True)
class Module:
    """Top-level module node representing a single .zy file.

    Attributes:
        name: Module name (derived from filename).
        statements: Top-level declarations and statements.
        location: Source location spanning the whole file.
        metadata: Extensible metadata dict.
    """

    name: str = ""
    statements: list[Union[Statement, Expression]] = field(default_factory=list)
    location: SourceLocation = field(default=_NO_LOC)
    metadata: dict[str, Any] = field(default_factory=dict)


# Union type for all AST nodes that can appear in various contexts
ASTNode = Union[
    Expression, Statement, Module, Pattern, TypeExpr,
    MatchArm, Parameter, Field, EnumVariant, FieldInit,
    ImportName, Argument, FieldPattern, TypeParam,
]
