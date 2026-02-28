"""Base visitor class for AST traversal using Python match statements.

Provides a generic visitor pattern where each AST node type has a
dedicated visit method. Subclasses override specific methods to
implement semantic analysis, type checking, interpretation, etc.
"""

from __future__ import annotations

from typing import Generic, TypeVar

from zyra.src.ast_nodes import (
    ASTNode,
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
    MatchExpr,
    MethodCall,
    Module,
    NullCoalesce,
    OptionalChain,
    PipeExpr,
    RangeExpr,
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
    TypeAlias,
    UnaryOp,
    UseImport,
    WhileLoop,
)

T = TypeVar("T")


class Visitor(Generic[T]):
    """Base visitor for AST traversal.

    Dispatches to type-specific visit methods using Python match statements.
    Default implementations return None (for Optional[T] returns) or raise
    NotImplementedError. Subclasses override the methods they care about.
    """

    def visit(self, node: ASTNode) -> T:
        """Dispatch to the appropriate visit method based on node type.

        Args:
            node: The AST node to visit.

        Returns:
            The result of visiting the node.

        Raises:
            NotImplementedError: If no visit method handles this node type.
        """
        match node:
            # Declarations
            case Module():
                return self.visit_module(node)
            case FunctionDef():
                return self.visit_function_def(node)
            case StructDef():
                return self.visit_struct_def(node)
            case EnumDef():
                return self.visit_enum_def(node)
            case TraitDef():
                return self.visit_trait_def(node)
            case ImplBlock():
                return self.visit_impl_block(node)
            case TypeAlias():
                return self.visit_type_alias(node)
            case ConstDef():
                return self.visit_const_def(node)
            case UseImport():
                return self.visit_use_import(node)
            # Statements
            case LetBinding():
                return self.visit_let_binding(node)
            case Assignment():
                return self.visit_assignment(node)
            case ExpressionStmt():
                return self.visit_expression_stmt(node)
            case ReturnStmt():
                return self.visit_return_stmt(node)
            case BreakStmt():
                return self.visit_break_stmt(node)
            case ContinueStmt():
                return self.visit_continue_stmt(node)
            case ForLoop():
                return self.visit_for_loop(node)
            case WhileLoop():
                return self.visit_while_loop(node)
            case Loop():
                return self.visit_loop(node)
            case GuardStmt():
                return self.visit_guard_stmt(node)
            # Expressions
            case Block():
                return self.visit_block(node)
            case IntLiteral():
                return self.visit_int_literal(node)
            case FloatLiteral():
                return self.visit_float_literal(node)
            case BoolLiteral():
                return self.visit_bool_literal(node)
            case StringLiteral():
                return self.visit_string_literal(node)
            case CharLiteral():
                return self.visit_char_literal(node)
            case StringInterp():
                return self.visit_string_interp(node)
            case ListLiteral():
                return self.visit_list_literal(node)
            case MapLiteral():
                return self.visit_map_literal(node)
            case TupleLiteral():
                return self.visit_tuple_literal(node)
            case SetLiteral():
                return self.visit_set_literal(node)
            case Identifier():
                return self.visit_identifier(node)
            case BinaryOp():
                return self.visit_binary_op(node)
            case UnaryOp():
                return self.visit_unary_op(node)
            case Call():
                return self.visit_call(node)
            case MethodCall():
                return self.visit_method_call(node)
            case FieldAccess():
                return self.visit_field_access(node)
            case IndexAccess():
                return self.visit_index_access(node)
            case IfExpr():
                return self.visit_if_expr(node)
            case MatchExpr():
                return self.visit_match_expr(node)
            case Lambda():
                return self.visit_lambda(node)
            case PipeExpr():
                return self.visit_pipe_expr(node)
            case ComposeExpr():
                return self.visit_compose_expr(node)
            case OptionalChain():
                return self.visit_optional_chain(node)
            case NullCoalesce():
                return self.visit_null_coalesce(node)
            case ErrorPropagate():
                return self.visit_error_propagate(node)
            case StructInit():
                return self.visit_struct_init(node)
            case EnumVariantInit():
                return self.visit_enum_variant_init(node)
            case Spread():
                return self.visit_spread(node)
            case RangeExpr():
                return self.visit_range_expr(node)
            case _:
                raise NotImplementedError(
                    f"No visit method for node type: {type(node).__name__}"
                )

    # ── Declaration visitors ──────────────────────────────────────

    def visit_module(self, node: Module) -> T:
        """Visit a Module node."""
        raise NotImplementedError

    def visit_function_def(self, node: FunctionDef) -> T:
        """Visit a FunctionDef node."""
        raise NotImplementedError

    def visit_struct_def(self, node: StructDef) -> T:
        """Visit a StructDef node."""
        raise NotImplementedError

    def visit_enum_def(self, node: EnumDef) -> T:
        """Visit an EnumDef node."""
        raise NotImplementedError

    def visit_trait_def(self, node: TraitDef) -> T:
        """Visit a TraitDef node."""
        raise NotImplementedError

    def visit_impl_block(self, node: ImplBlock) -> T:
        """Visit an ImplBlock node."""
        raise NotImplementedError

    def visit_type_alias(self, node: TypeAlias) -> T:
        """Visit a TypeAlias node."""
        raise NotImplementedError

    def visit_const_def(self, node: ConstDef) -> T:
        """Visit a ConstDef node."""
        raise NotImplementedError

    def visit_use_import(self, node: UseImport) -> T:
        """Visit a UseImport node."""
        raise NotImplementedError

    # ── Statement visitors ────────────────────────────────────────

    def visit_let_binding(self, node: LetBinding) -> T:
        """Visit a LetBinding node."""
        raise NotImplementedError

    def visit_assignment(self, node: Assignment) -> T:
        """Visit an Assignment node."""
        raise NotImplementedError

    def visit_expression_stmt(self, node: ExpressionStmt) -> T:
        """Visit an ExpressionStmt node."""
        raise NotImplementedError

    def visit_return_stmt(self, node: ReturnStmt) -> T:
        """Visit a ReturnStmt node."""
        raise NotImplementedError

    def visit_break_stmt(self, node: BreakStmt) -> T:
        """Visit a BreakStmt node."""
        raise NotImplementedError

    def visit_continue_stmt(self, node: ContinueStmt) -> T:
        """Visit a ContinueStmt node."""
        raise NotImplementedError

    def visit_for_loop(self, node: ForLoop) -> T:
        """Visit a ForLoop node."""
        raise NotImplementedError

    def visit_while_loop(self, node: WhileLoop) -> T:
        """Visit a WhileLoop node."""
        raise NotImplementedError

    def visit_loop(self, node: Loop) -> T:
        """Visit a Loop node."""
        raise NotImplementedError

    def visit_guard_stmt(self, node: GuardStmt) -> T:
        """Visit a GuardStmt node."""
        raise NotImplementedError

    # ── Expression visitors ───────────────────────────────────────

    def visit_block(self, node: Block) -> T:
        """Visit a Block node."""
        raise NotImplementedError

    def visit_int_literal(self, node: IntLiteral) -> T:
        """Visit an IntLiteral node."""
        raise NotImplementedError

    def visit_float_literal(self, node: FloatLiteral) -> T:
        """Visit a FloatLiteral node."""
        raise NotImplementedError

    def visit_bool_literal(self, node: BoolLiteral) -> T:
        """Visit a BoolLiteral node."""
        raise NotImplementedError

    def visit_string_literal(self, node: StringLiteral) -> T:
        """Visit a StringLiteral node."""
        raise NotImplementedError

    def visit_char_literal(self, node: CharLiteral) -> T:
        """Visit a CharLiteral node."""
        raise NotImplementedError

    def visit_string_interp(self, node: StringInterp) -> T:
        """Visit a StringInterp node."""
        raise NotImplementedError

    def visit_list_literal(self, node: ListLiteral) -> T:
        """Visit a ListLiteral node."""
        raise NotImplementedError

    def visit_map_literal(self, node: MapLiteral) -> T:
        """Visit a MapLiteral node."""
        raise NotImplementedError

    def visit_tuple_literal(self, node: TupleLiteral) -> T:
        """Visit a TupleLiteral node."""
        raise NotImplementedError

    def visit_set_literal(self, node: SetLiteral) -> T:
        """Visit a SetLiteral node."""
        raise NotImplementedError

    def visit_identifier(self, node: Identifier) -> T:
        """Visit an Identifier node."""
        raise NotImplementedError

    def visit_binary_op(self, node: BinaryOp) -> T:
        """Visit a BinaryOp node."""
        raise NotImplementedError

    def visit_unary_op(self, node: UnaryOp) -> T:
        """Visit a UnaryOp node."""
        raise NotImplementedError

    def visit_call(self, node: Call) -> T:
        """Visit a Call node."""
        raise NotImplementedError

    def visit_method_call(self, node: MethodCall) -> T:
        """Visit a MethodCall node."""
        raise NotImplementedError

    def visit_field_access(self, node: FieldAccess) -> T:
        """Visit a FieldAccess node."""
        raise NotImplementedError

    def visit_index_access(self, node: IndexAccess) -> T:
        """Visit an IndexAccess node."""
        raise NotImplementedError

    def visit_if_expr(self, node: IfExpr) -> T:
        """Visit an IfExpr node."""
        raise NotImplementedError

    def visit_match_expr(self, node: MatchExpr) -> T:
        """Visit a MatchExpr node."""
        raise NotImplementedError

    def visit_lambda(self, node: Lambda) -> T:
        """Visit a Lambda node."""
        raise NotImplementedError

    def visit_pipe_expr(self, node: PipeExpr) -> T:
        """Visit a PipeExpr node."""
        raise NotImplementedError

    def visit_compose_expr(self, node: ComposeExpr) -> T:
        """Visit a ComposeExpr node."""
        raise NotImplementedError

    def visit_optional_chain(self, node: OptionalChain) -> T:
        """Visit an OptionalChain node."""
        raise NotImplementedError

    def visit_null_coalesce(self, node: NullCoalesce) -> T:
        """Visit a NullCoalesce node."""
        raise NotImplementedError

    def visit_error_propagate(self, node: ErrorPropagate) -> T:
        """Visit an ErrorPropagate node."""
        raise NotImplementedError

    def visit_struct_init(self, node: StructInit) -> T:
        """Visit a StructInit node."""
        raise NotImplementedError

    def visit_enum_variant_init(self, node: EnumVariantInit) -> T:
        """Visit an EnumVariantInit node."""
        raise NotImplementedError

    def visit_spread(self, node: Spread) -> T:
        """Visit a Spread node."""
        raise NotImplementedError

    def visit_range_expr(self, node: RangeExpr) -> T:
        """Visit a RangeExpr node."""
        raise NotImplementedError
