"""Internal type representations for the Zyra type system.

Every Zyra value has a ZyraType at compile time. These types are used by
the type checker for bidirectional inference and are stored in AST nodes'
resolved_type fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ── Primitive kinds ───────────────────────────────────────────────


class PrimitiveKind(Enum):
    """Kinds of primitive types."""

    INT = auto()
    FLOAT = auto()
    BOOL = auto()
    STR = auto()
    CHAR = auto()
    UNIT = auto()
    NEVER = auto()


# ── Type hierarchy ────────────────────────────────────────────────


@dataclass(slots=True)
class ZyraType:
    """Base class for all Zyra types."""

    pass


@dataclass(slots=True)
class PrimitiveType(ZyraType):
    """Primitive type: int, float, bool, str, char, unit, never.

    Attributes:
        kind: Which primitive.
    """

    kind: PrimitiveKind = PrimitiveKind.UNIT


@dataclass(slots=True)
class ListType(ZyraType):
    """List type: [T].

    Attributes:
        element: Element type.
    """

    element: ZyraType = field(default_factory=ZyraType)


@dataclass(slots=True)
class MapType(ZyraType):
    """Map type: {K: V}.

    Attributes:
        key: Key type.
        value: Value type.
    """

    key: ZyraType = field(default_factory=ZyraType)
    value: ZyraType = field(default_factory=ZyraType)


@dataclass(slots=True)
class TupleType(ZyraType):
    """Tuple type: (T1, T2, ...).

    Attributes:
        elements: Element types.
    """

    elements: list[ZyraType] = field(default_factory=list)


@dataclass(slots=True)
class SetType(ZyraType):
    """Set type: {T}.

    Attributes:
        element: Element type.
    """

    element: ZyraType = field(default_factory=ZyraType)


@dataclass(slots=True)
class OptionType(ZyraType):
    """Option type: Option[T].

    Attributes:
        inner: The wrapped type.
    """

    inner: ZyraType = field(default_factory=ZyraType)


@dataclass(slots=True)
class ResultType(ZyraType):
    """Result type: Result[T, E].

    Attributes:
        ok: The success type.
        err: The error type.
    """

    ok: ZyraType = field(default_factory=ZyraType)
    err: ZyraType = field(default_factory=ZyraType)


@dataclass(slots=True)
class FunctionType(ZyraType):
    """Function type: (T1, T2) -> R.

    Attributes:
        params: Parameter types.
        return_type: Return type.
        is_pure: Whether the function is marked pure.
    """

    params: list[ZyraType] = field(default_factory=list)
    return_type: ZyraType = field(default_factory=ZyraType)
    is_pure: bool = False


@dataclass(slots=True)
class StructType(ZyraType):
    """Struct type.

    Attributes:
        name: Struct name.
        fields: Mapping from field name to field type.
        type_params: Generic type parameters.
    """

    name: str = ""
    fields: dict[str, ZyraType] = field(default_factory=dict)
    type_params: list[TypeVar] = field(default_factory=list)


@dataclass(slots=True)
class EnumType(ZyraType):
    """Enum type.

    Attributes:
        name: Enum name.
        variants: Mapping from variant name to list of (field_name, field_type).
        type_params: Generic type parameters.
    """

    name: str = ""
    variants: dict[str, list[tuple[str, ZyraType]]] = field(default_factory=dict)
    type_params: list[TypeVar] = field(default_factory=list)


@dataclass(slots=True)
class TraitType(ZyraType):
    """Trait type.

    Attributes:
        name: Trait name.
        methods: Mapping from method name to function type.
    """

    name: str = ""
    methods: dict[str, FunctionType] = field(default_factory=dict)


@dataclass(slots=True)
class TypeVar(ZyraType):
    """Type variable for generics: T, T: Comparable, etc.

    Attributes:
        name: Variable name.
        bounds: Trait bounds the variable must satisfy.
    """

    name: str = ""
    bounds: list[str] = field(default_factory=list)


# ── Singleton constants ──────────────────────────────────────────

INT_TYPE = PrimitiveType(PrimitiveKind.INT)
FLOAT_TYPE = PrimitiveType(PrimitiveKind.FLOAT)
BOOL_TYPE = PrimitiveType(PrimitiveKind.BOOL)
STR_TYPE = PrimitiveType(PrimitiveKind.STR)
CHAR_TYPE = PrimitiveType(PrimitiveKind.CHAR)
UNIT_TYPE = PrimitiveType(PrimitiveKind.UNIT)
NEVER_TYPE = PrimitiveType(PrimitiveKind.NEVER)


# ── Type equality ────────────────────────────────────────────────


def type_equals(a: ZyraType, b: ZyraType) -> bool:
    """Check structural equality of two types.

    Args:
        a: First type.
        b: Second type.

    Returns:
        True if the types are structurally equal.
    """
    if type(a) != type(b):
        return False

    if isinstance(a, PrimitiveType) and isinstance(b, PrimitiveType):
        return a.kind == b.kind

    if isinstance(a, ListType) and isinstance(b, ListType):
        return type_equals(a.element, b.element)

    if isinstance(a, MapType) and isinstance(b, MapType):
        return type_equals(a.key, b.key) and type_equals(a.value, b.value)

    if isinstance(a, TupleType) and isinstance(b, TupleType):
        if len(a.elements) != len(b.elements):
            return False
        return all(type_equals(x, y) for x, y in zip(a.elements, b.elements))

    if isinstance(a, SetType) and isinstance(b, SetType):
        return type_equals(a.element, b.element)

    if isinstance(a, OptionType) and isinstance(b, OptionType):
        return type_equals(a.inner, b.inner)

    if isinstance(a, ResultType) and isinstance(b, ResultType):
        return type_equals(a.ok, b.ok) and type_equals(a.err, b.err)

    if isinstance(a, FunctionType) and isinstance(b, FunctionType):
        if len(a.params) != len(b.params):
            return False
        return (all(type_equals(x, y) for x, y in zip(a.params, b.params))
                and type_equals(a.return_type, b.return_type))

    if isinstance(a, StructType) and isinstance(b, StructType):
        return a.name == b.name  # Nominal typing.

    if isinstance(a, EnumType) and isinstance(b, EnumType):
        return a.name == b.name  # Nominal typing.

    if isinstance(a, TraitType) and isinstance(b, TraitType):
        return a.name == b.name

    if isinstance(a, TypeVar) and isinstance(b, TypeVar):
        return a.name == b.name

    return False


# ── Type display ─────────────────────────────────────────────────


def type_to_string(t: ZyraType) -> str:
    """Pretty-print a type for error messages.

    Args:
        t: The type to display.

    Returns:
        A human-readable string.
    """
    if isinstance(t, PrimitiveType):
        names = {
            PrimitiveKind.INT: "int",
            PrimitiveKind.FLOAT: "float",
            PrimitiveKind.BOOL: "bool",
            PrimitiveKind.STR: "str",
            PrimitiveKind.CHAR: "char",
            PrimitiveKind.UNIT: "unit",
            PrimitiveKind.NEVER: "never",
        }
        return names[t.kind]

    if isinstance(t, ListType):
        return f"[{type_to_string(t.element)}]"

    if isinstance(t, MapType):
        return f"{{{type_to_string(t.key)}: {type_to_string(t.value)}}}"

    if isinstance(t, TupleType):
        elems = ", ".join(type_to_string(e) for e in t.elements)
        return f"({elems})"

    if isinstance(t, SetType):
        return f"{{{type_to_string(t.element)}}}"

    if isinstance(t, OptionType):
        return f"Option[{type_to_string(t.inner)}]"

    if isinstance(t, ResultType):
        return f"Result[{type_to_string(t.ok)}, {type_to_string(t.err)}]"

    if isinstance(t, FunctionType):
        params = ", ".join(type_to_string(p) for p in t.params)
        return f"({params}) -> {type_to_string(t.return_type)}"

    if isinstance(t, StructType):
        if t.type_params:
            args = ", ".join(tv.name for tv in t.type_params)
            return f"{t.name}[{args}]"
        return t.name

    if isinstance(t, EnumType):
        if t.type_params:
            args = ", ".join(tv.name for tv in t.type_params)
            return f"{t.name}[{args}]"
        return t.name

    if isinstance(t, TraitType):
        return t.name

    if isinstance(t, TypeVar):
        return t.name

    return "<unknown>"
