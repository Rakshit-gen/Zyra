"""JSON serialization and deserialization of the Zyra AST.

Provides round-trip fidelity: to_json(ast) -> from_json(json) -> to_json(json)
produces identical output. Used for AST inspection, debugging, and test fixtures.
"""

from __future__ import annotations

import json
from dataclasses import fields as dc_fields, is_dataclass
from typing import Any, Union

from zyra.src.ast_nodes import (
    Argument,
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
    Field,
    FieldAccess,
    FieldInit,
    FieldPattern,
    FloatLiteral,
    ForLoop,
    FunctionDef,
    GuardStmt,
    Identifier,
    IfExpr,
    ImplBlock,
    ImportName,
    IndexAccess,
    IntLiteral,
    Lambda,
    LetBinding,
    ListLiteral,
    LiteralPattern,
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
    TraitDef,
    TuplePattern,
    TupleLiteral,
    TypeAlias,
    TypeExpr,
    TypeFunction,
    TypeGeneric,
    TypeList,
    TypeMap,
    TypeName,
    TypeParam,
    TypeSet,
    TypeTuple,
    UnaryOp,
    UseImport,
    VariablePattern,
    WhileLoop,
    WildcardPattern,
)


# Map of class name -> class for deserialization
_NODE_REGISTRY: dict[str, type[Any]] = {
    "Module": Module,
    "FunctionDef": FunctionDef,
    "StructDef": StructDef,
    "EnumDef": EnumDef,
    "TraitDef": TraitDef,
    "ImplBlock": ImplBlock,
    "TypeAlias": TypeAlias,
    "ConstDef": ConstDef,
    "UseImport": UseImport,
    "ImportName": ImportName,
    "LetBinding": LetBinding,
    "Assignment": Assignment,
    "ExpressionStmt": ExpressionStmt,
    "ReturnStmt": ReturnStmt,
    "BreakStmt": BreakStmt,
    "ContinueStmt": ContinueStmt,
    "ForLoop": ForLoop,
    "WhileLoop": WhileLoop,
    "Loop": Loop,
    "GuardStmt": GuardStmt,
    "Block": Block,
    "IntLiteral": IntLiteral,
    "FloatLiteral": FloatLiteral,
    "BoolLiteral": BoolLiteral,
    "StringLiteral": StringLiteral,
    "CharLiteral": CharLiteral,
    "StringInterp": StringInterp,
    "ListLiteral": ListLiteral,
    "MapLiteral": MapLiteral,
    "TupleLiteral": TupleLiteral,
    "SetLiteral": SetLiteral,
    "Identifier": Identifier,
    "BinaryOp": BinaryOp,
    "UnaryOp": UnaryOp,
    "Call": Call,
    "MethodCall": MethodCall,
    "FieldAccess": FieldAccess,
    "IndexAccess": IndexAccess,
    "IfExpr": IfExpr,
    "MatchExpr": MatchExpr,
    "MatchArm": MatchArm,
    "Lambda": Lambda,
    "PipeExpr": PipeExpr,
    "ComposeExpr": ComposeExpr,
    "OptionalChain": OptionalChain,
    "NullCoalesce": NullCoalesce,
    "ErrorPropagate": ErrorPropagate,
    "StructInit": StructInit,
    "EnumVariantInit": EnumVariantInit,
    "Spread": Spread,
    "RangeExpr": RangeExpr,
    "FieldInit": FieldInit,
    "Argument": Argument,
    "Parameter": Parameter,
    "Field": Field,
    "EnumVariant": EnumVariant,
    "TypeParam": TypeParam,
    "LiteralPattern": LiteralPattern,
    "VariablePattern": VariablePattern,
    "WildcardPattern": WildcardPattern,
    "TuplePattern": TuplePattern,
    "StructPattern": StructPattern,
    "FieldPattern": FieldPattern,
    "EnumPattern": EnumPattern,
    "OrPattern": OrPattern,
    "RangePattern": RangePattern,
    "RestPattern": RestPattern,
    "TypeName": TypeName,
    "TypeGeneric": TypeGeneric,
    "TypeTuple": TypeTuple,
    "TypeList": TypeList,
    "TypeMap": TypeMap,
    "TypeSet": TypeSet,
    "TypeFunction": TypeFunction,
    "SourceLocation": SourceLocation,
}


def to_json(node: Any, indent: int = 2) -> str:
    """Serialize an AST node to a JSON string.

    Args:
        node: The AST node (Module, Expression, etc.) to serialize.
        indent: JSON indentation level.

    Returns:
        A JSON string representation.
    """
    return json.dumps(_encode(node), indent=indent, ensure_ascii=False)


def from_json(json_str: str) -> Any:
    """Deserialize a JSON string back into an AST node.

    Args:
        json_str: The JSON string.

    Returns:
        The reconstructed AST node.
    """
    data = json.loads(json_str)
    return _decode(data)


def _encode(obj: Any) -> Any:
    """Recursively encode an AST node to a JSON-serializable dict.

    Args:
        obj: The value to encode.

    Returns:
        A JSON-serializable representation.
    """
    if obj is None:
        return None

    if isinstance(obj, (int, float, str, bool)):
        return obj

    if isinstance(obj, list):
        return [_encode(item) for item in obj]

    if isinstance(obj, tuple):
        return {"_tuple": [_encode(item) for item in obj]}

    if isinstance(obj, dict):
        return {"_dict": {str(k): _encode(v) for k, v in obj.items()}}

    if isinstance(obj, SourceLocation):
        return {
            "_type": "SourceLocation",
            "file": obj.file,
            "line": obj.line,
            "column": obj.column,
            "end_line": obj.end_line,
            "end_column": obj.end_column,
        }

    if is_dataclass(obj) and not isinstance(obj, type):
        result: dict[str, Any] = {"_type": type(obj).__name__}
        for f in dc_fields(obj):
            val = getattr(obj, f.name)
            # Skip resolved_type (None before type checker) and metadata (transient)
            if f.name == "resolved_type":
                continue
            if f.name == "metadata":
                continue
            result[f.name] = _encode(val)
        return result

    return str(obj)


def _decode(data: Any) -> Any:
    """Recursively decode a JSON-parsed dict back into AST nodes.

    Args:
        data: The JSON-parsed value.

    Returns:
        The reconstructed AST node or primitive value.
    """
    if data is None:
        return None

    if isinstance(data, (int, float, str, bool)):
        return data

    if isinstance(data, list):
        return [_decode(item) for item in data]

    if isinstance(data, dict):
        # Tuple reconstruction
        if "_tuple" in data:
            items = [_decode(item) for item in data["_tuple"]]
            return tuple(items)

        # Dict reconstruction
        if "_dict" in data:
            return {k: _decode(v) for k, v in data["_dict"].items()}

        # AST node reconstruction
        if "_type" in data:
            type_name = data["_type"]
            cls = _NODE_REGISTRY.get(type_name)
            if cls is None:
                raise ValueError(f"Unknown AST node type: {type_name}")

            kwargs: dict[str, Any] = {}
            for f in dc_fields(cls):
                if f.name in ("resolved_type", "metadata"):
                    continue
                if f.name in data:
                    kwargs[f.name] = _decode(data[f.name])

            return cls(**kwargs)

        return {k: _decode(v) for k, v in data.items()}

    return data
