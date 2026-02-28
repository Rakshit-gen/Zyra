"""Recursive descent parser for the Zyra programming language.

Converts a token stream into a fully structured AST. Uses recursive descent
for statements and declarations, and Pratt parsing (precedence climbing)
for expressions. Supports error recovery via synchronization.
"""

from __future__ import annotations

from typing import Optional, Union

from zyra.src.token_types import Token, TokenType, KEYWORDS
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
from zyra.src.error_handler import (
    ErrorCategory,
    ErrorCollector,
    ParseError,
    SourceLocation as ErrSourceLocation,
    ZyraError,
)


# ── Precedence levels (lowest to highest) ────────────────────────

class _Prec:
    """Operator precedence levels for Pratt parsing."""

    NONE = 0
    PIPE = 1         # |>
    COMPOSE = 2      # >>
    COALESCE = 3     # ??
    OR = 4           # or
    AND = 5          # and
    EQUALITY = 6     # == !=
    COMPARISON = 7   # < > <= >=
    BIT_OR = 8       # |
    BIT_XOR = 9      # ^
    BIT_AND = 10     # &
    SHIFT = 11       # << >>
    RANGE = 12       # .. ..=
    ADD = 13         # + -
    MUL = 14         # * / // %
    POWER = 15       # ** (right-assoc)
    UNARY = 16       # - not ~
    POSTFIX = 17     # ! ?. . () []


# Map token types to their infix precedence
_INFIX_PRECEDENCE: dict[TokenType, int] = {
    TokenType.PIPE_ARROW: _Prec.PIPE,
    TokenType.SHR: _Prec.COMPOSE,        # >> is both compose and shift; context resolves
    TokenType.DOUBLE_QUESTION: _Prec.COALESCE,
    TokenType.OR: _Prec.OR,
    TokenType.AND: _Prec.AND,
    TokenType.EQ: _Prec.EQUALITY,
    TokenType.NEQ: _Prec.EQUALITY,
    TokenType.LT: _Prec.COMPARISON,
    TokenType.GT: _Prec.COMPARISON,
    TokenType.LTE: _Prec.COMPARISON,
    TokenType.GTE: _Prec.COMPARISON,
    TokenType.PIPE_SINGLE: _Prec.BIT_OR,
    TokenType.CARET: _Prec.BIT_XOR,
    TokenType.AMP: _Prec.BIT_AND,
    TokenType.SHL: _Prec.SHIFT,
    TokenType.DOUBLE_DOT: _Prec.RANGE,
    TokenType.DOUBLE_DOT_EQ: _Prec.RANGE,
    TokenType.PLUS: _Prec.ADD,
    TokenType.MINUS: _Prec.ADD,
    TokenType.STAR: _Prec.MUL,
    TokenType.SLASH: _Prec.MUL,
    TokenType.DOUBLE_SLASH: _Prec.MUL,
    TokenType.PERCENT: _Prec.MUL,
    TokenType.DOUBLE_STAR: _Prec.POWER,
}

# Assignment operators
_ASSIGN_OPS: dict[TokenType, Optional[str]] = {
    TokenType.ASSIGN: None,
    TokenType.PLUS_EQ: "+=",
    TokenType.MINUS_EQ: "-=",
    TokenType.STAR_EQ: "*=",
    TokenType.SLASH_EQ: "/=",
    TokenType.DOUBLE_SLASH_EQ: "//=",
    TokenType.PERCENT_EQ: "%=",
    TokenType.DOUBLE_STAR_EQ: "**=",
}

# Tokens that can start a statement (for error recovery sync)
_SYNC_TOKENS = {
    TokenType.FN, TokenType.LET, TokenType.IF, TokenType.MATCH,
    TokenType.FOR, TokenType.WHILE, TokenType.LOOP, TokenType.RETURN,
    TokenType.BREAK, TokenType.CONTINUE, TokenType.GUARD,
    TokenType.STRUCT, TokenType.ENUM, TokenType.TRAIT, TokenType.IMPL,
    TokenType.USE, TokenType.PUB, TokenType.PURE, TokenType.TYPE,
    TokenType.CONST, TokenType.RBRACE, TokenType.EOF,
}


class Parser:
    """Recursive descent parser for Zyra source code.

    Converts a list of tokens into an AST. Uses recursive descent for
    declarations and statements, Pratt parsing for expressions.

    Usage:
        parser = Parser(tokens, "file.zy")
        module = parser.parse()
    """

    def __init__(self, tokens: list[Token], file_path: str = "<stdin>") -> None:
        """Initialize the parser with a token list.

        Args:
            tokens: Token list from the lexer (must end with EOF).
            file_path: Source file path for error messages.
        """
        self._tokens = tokens
        self._file = file_path
        self._pos = 0
        self._errors = ErrorCollector()

    @property
    def errors(self) -> list[ZyraError]:
        """Return collected parse errors."""
        return self._errors.errors

    @property
    def has_errors(self) -> bool:
        """Return True if any parse errors occurred."""
        return self._errors.has_errors

    def parse(self) -> Module:
        """Parse the token stream into a Module AST.

        Returns:
            The top-level Module node.

        Raises:
            ParseError: If any parse errors occurred.
        """
        statements: list[Union[Statement, Expression]] = []
        start = self._current()

        while not self._check(TokenType.EOF):
            try:
                stmt = self._parse_top_level_statement()
                if stmt is not None:
                    statements.append(stmt)
            except ParseError as e:
                self._errors.add(e.error)
                self._synchronize()
                if self._errors.is_full():
                    break

        module = Module(
            name=self._file.replace(".zy", "").split("/")[-1],
            statements=statements,
            location=self._loc_from(start),
        )

        if self._errors.has_errors:
            raise ParseError(self._errors.errors[0])

        return module

    # ── Top-level dispatch ────────────────────────────────────────

    def _parse_top_level_statement(self) -> Optional[Union[Statement, Expression]]:
        """Parse a top-level declaration or statement."""
        tok = self._current()

        if self._check(TokenType.PUB):
            return self._parse_pub_declaration()
        if self._check(TokenType.PURE):
            return self._parse_pure_function()
        if self._check(TokenType.FN):
            return self._parse_function_def(is_pub=False, is_pure=False)
        if self._check(TokenType.STRUCT):
            return self._parse_struct_def(is_pub=False)
        if self._check(TokenType.ENUM):
            return self._parse_enum_def(is_pub=False)
        if self._check(TokenType.TRAIT):
            return self._parse_trait_def(is_pub=False)
        if self._check(TokenType.IMPL):
            return self._parse_impl_block()
        if self._check(TokenType.USE):
            return self._parse_use_import()
        if self._check(TokenType.TYPE):
            return self._parse_type_alias(is_pub=False)
        if self._check(TokenType.CONST):
            return self._parse_const_def(is_pub=False)

        return self._parse_statement()

    def _parse_pub_declaration(self) -> Statement:
        """Parse a pub-prefixed declaration."""
        start = self._current()
        self._advance()  # consume pub

        if self._check(TokenType.PURE):
            return self._parse_pure_function(is_pub=True)
        if self._check(TokenType.FN):
            return self._parse_function_def(is_pub=True, is_pure=False)
        if self._check(TokenType.STRUCT):
            return self._parse_struct_def(is_pub=True)
        if self._check(TokenType.ENUM):
            return self._parse_enum_def(is_pub=True)
        if self._check(TokenType.TRAIT):
            return self._parse_trait_def(is_pub=True)
        if self._check(TokenType.TYPE):
            return self._parse_type_alias(is_pub=True)
        if self._check(TokenType.CONST):
            return self._parse_const_def(is_pub=True)

        self._error_at_current(
            "E100", "expected declaration after 'pub'",
            "pub can precede: fn, struct, enum, trait, type, const",
        )
        # unreachable
        raise AssertionError  # pragma: no cover

    def _parse_pure_function(self, is_pub: bool = False) -> FunctionDef:
        """Parse a pure fn declaration."""
        self._advance()  # consume pure
        self._expect(TokenType.FN, "expected 'fn' after 'pure'")
        return self._parse_function_def_body(is_pub=is_pub, is_pure=True)

    # ── Function definition ───────────────────────────────────────

    def _parse_function_def(self, is_pub: bool, is_pure: bool) -> FunctionDef:
        """Parse fn name[T](params) -> Type { body }."""
        self._advance()  # consume fn
        return self._parse_function_def_body(is_pub=is_pub, is_pure=is_pure)

    def _parse_function_def_body(self, is_pub: bool, is_pure: bool) -> FunctionDef:
        """Parse the body of a function definition after 'fn'."""
        start = self._previous()

        name_tok = self._expect(TokenType.IDENTIFIER, "expected function name")
        name = name_tok.value

        # Optional type params
        type_params = self._parse_optional_type_params()

        # Parameters
        self._expect(TokenType.LPAREN, "expected '(' after function name")
        params = self._parse_param_list()
        self._expect(TokenType.RPAREN, "expected ')' after parameters")

        # Optional return type
        return_type: Optional[TypeExpr] = None
        if self._match(TokenType.ARROW):
            return_type = self._parse_type_expr()

        # Body (optional for trait method signatures)
        body: Optional[Block] = None
        if self._check(TokenType.LBRACE):
            body = self._parse_block()

        return FunctionDef(
            name=name,
            type_params=type_params,
            params=params,
            return_type=return_type,
            body=body,
            is_pure=is_pure,
            is_pub=is_pub,
            location=self._loc_from(start),
        )

    def _parse_param_list(self) -> list[Parameter]:
        """Parse a comma-separated parameter list."""
        params: list[Parameter] = []
        if self._check(TokenType.RPAREN):
            return params

        params.append(self._parse_parameter())
        while self._match(TokenType.COMMA):
            if self._check(TokenType.RPAREN):
                break
            params.append(self._parse_parameter())

        return params

    def _parse_parameter(self) -> Parameter:
        """Parse a single parameter: [..]name: Type [= default]."""
        start = self._current()
        is_variadic = False

        if self._match(TokenType.DOUBLE_DOT):
            is_variadic = True

        # self parameter has no type annotation
        if self._check(TokenType.SELF):
            name_tok = self._advance()
            return Parameter(
                name=name_tok.value,
                type_annotation=None,
                is_variadic=False,
                location=self._loc_from(start),
            )

        # mut self
        if self._check(TokenType.MUT) and self._peek_type(1) == TokenType.SELF:
            self._advance()  # consume mut
            name_tok = self._advance()  # consume self
            return Parameter(
                name="mut self",
                type_annotation=None,
                is_variadic=False,
                location=self._loc_from(start),
            )

        name_tok = self._expect(TokenType.IDENTIFIER, "expected parameter name")
        self._expect(TokenType.COLON, "expected ':' after parameter name")
        type_ann = self._parse_type_expr()

        default: Optional[Expression] = None
        if self._match(TokenType.ASSIGN):
            default = self._parse_expression()

        return Parameter(
            name=name_tok.value,
            type_annotation=type_ann,
            default=default,
            is_variadic=is_variadic,
            location=self._loc_from(start),
        )

    # ── Struct definition ─────────────────────────────────────────

    def _parse_struct_def(self, is_pub: bool) -> StructDef:
        """Parse struct Name[T] { fields }."""
        start = self._current()
        self._advance()  # consume struct

        name_tok = self._expect(TokenType.IDENTIFIER, "expected struct name")
        type_params = self._parse_optional_type_params()

        self._expect(TokenType.LBRACE, "expected '{' after struct name")
        fields: list[Field] = []
        while not self._check(TokenType.RBRACE) and not self._check(TokenType.EOF):
            fields.append(self._parse_field())
            self._match(TokenType.COMMA)  # optional comma
        self._expect(TokenType.RBRACE, "expected '}'")

        return StructDef(
            name=name_tok.value,
            type_params=type_params,
            fields=fields,
            is_pub=is_pub,
            location=self._loc_from(start),
        )

    def _parse_field(self) -> Field:
        """Parse a struct field: name: Type."""
        start = self._current()
        name_tok = self._expect(TokenType.IDENTIFIER, "expected field name")
        self._expect(TokenType.COLON, "expected ':' after field name")
        type_ann = self._parse_type_expr()
        return Field(
            name=name_tok.value,
            type_annotation=type_ann,
            location=self._loc_from(start),
        )

    # ── Enum definition ───────────────────────────────────────────

    def _parse_enum_def(self, is_pub: bool) -> EnumDef:
        """Parse enum Name[T] { variants }."""
        start = self._current()
        self._advance()  # consume enum

        name_tok = self._expect(TokenType.IDENTIFIER, "expected enum name")
        type_params = self._parse_optional_type_params()

        self._expect(TokenType.LBRACE, "expected '{' after enum name")
        variants: list[EnumVariant] = []
        while not self._check(TokenType.RBRACE) and not self._check(TokenType.EOF):
            variants.append(self._parse_enum_variant())
            self._match(TokenType.COMMA)  # optional comma
        self._expect(TokenType.RBRACE, "expected '}'")

        return EnumDef(
            name=name_tok.value,
            type_params=type_params,
            variants=variants,
            is_pub=is_pub,
            location=self._loc_from(start),
        )

    def _parse_enum_variant(self) -> EnumVariant:
        """Parse an enum variant: Name or Name(field: Type, ...)."""
        start = self._current()
        name_tok = self._expect(TokenType.IDENTIFIER, "expected variant name")
        fields: list[Field] = []

        if self._match(TokenType.LPAREN):
            while not self._check(TokenType.RPAREN) and not self._check(TokenType.EOF):
                fields.append(self._parse_field())
                if not self._match(TokenType.COMMA):
                    break
            self._expect(TokenType.RPAREN, "expected ')'")

        return EnumVariant(
            name=name_tok.value,
            fields=fields,
            location=self._loc_from(start),
        )

    # ── Trait definition ──────────────────────────────────────────

    def _parse_trait_def(self, is_pub: bool) -> TraitDef:
        """Parse trait Name[T] { methods }."""
        start = self._current()
        self._advance()  # consume trait

        name_tok = self._expect(TokenType.IDENTIFIER, "expected trait name")
        type_params = self._parse_optional_type_params()

        self._expect(TokenType.LBRACE, "expected '{' after trait name")
        methods: list[FunctionDef] = []
        while not self._check(TokenType.RBRACE) and not self._check(TokenType.EOF):
            self._expect(TokenType.FN, "expected 'fn' in trait body")
            methods.append(self._parse_function_def_body(is_pub=False, is_pure=False))
        self._expect(TokenType.RBRACE, "expected '}'")

        return TraitDef(
            name=name_tok.value,
            type_params=type_params,
            methods=methods,
            is_pub=is_pub,
            location=self._loc_from(start),
        )

    # ── Impl block ────────────────────────────────────────────────

    def _parse_impl_block(self) -> ImplBlock:
        """Parse impl [T] [Trait for] Type { methods }."""
        start = self._current()
        self._advance()  # consume impl

        type_params = self._parse_optional_type_params()

        # Parse type name — could be "Trait for Type" or just "Type"
        first_type = self._parse_type_expr()
        trait_name: Optional[str] = None

        if self._match(TokenType.FOR):
            # "Trait for Type" form
            if isinstance(first_type, TypeName):
                trait_name = first_type.name
            target_type = self._parse_type_expr()
        else:
            target_type = first_type

        self._expect(TokenType.LBRACE, "expected '{' after impl type")
        methods: list[FunctionDef] = []
        while not self._check(TokenType.RBRACE) and not self._check(TokenType.EOF):
            self._expect(TokenType.FN, "expected 'fn' in impl body")
            methods.append(self._parse_function_def_body(is_pub=False, is_pure=False))
        self._expect(TokenType.RBRACE, "expected '}'")

        return ImplBlock(
            type_params=type_params,
            trait_name=trait_name,
            target_type=target_type,
            methods=methods,
            location=self._loc_from(start),
        )

    # ── Use import ────────────────────────────────────────────────

    def _parse_use_import(self) -> UseImport:
        """Parse use path.{names} [as alias]."""
        start = self._current()
        self._advance()  # consume use

        module_path: list[str] = []
        path_tok = self._expect(TokenType.IDENTIFIER, "expected module name after 'use'")
        module_path.append(path_tok.value)

        names: Optional[list[ImportName]] = None
        alias: Optional[str] = None

        while self._match(TokenType.DOT):
            if self._check(TokenType.LBRACE):
                # Named imports: use mod.{a, b as c}
                names = self._parse_import_names()
                break
            path_tok = self._expect(TokenType.IDENTIFIER, "expected name after '.'")
            module_path.append(path_tok.value)

        if names is None and self._match(TokenType.AS):
            alias_tok = self._expect(TokenType.IDENTIFIER, "expected alias name after 'as'")
            alias = alias_tok.value

        return UseImport(
            module_path=module_path,
            names=names,
            alias=alias,
            location=self._loc_from(start),
        )

    def _parse_import_names(self) -> list[ImportName]:
        """Parse {name1, name2 as alias2}."""
        self._advance()  # consume {
        names: list[ImportName] = []

        while not self._check(TokenType.RBRACE) and not self._check(TokenType.EOF):
            start = self._current()
            name_tok = self._expect(TokenType.IDENTIFIER, "expected import name")
            alias: Optional[str] = None
            if self._match(TokenType.AS):
                alias_tok = self._expect(TokenType.IDENTIFIER, "expected alias")
                alias = alias_tok.value
            names.append(ImportName(
                name=name_tok.value, alias=alias, location=self._loc_from(start),
            ))
            if not self._match(TokenType.COMMA):
                break

        self._expect(TokenType.RBRACE, "expected '}'")
        return names

    # ── Type alias ────────────────────────────────────────────────

    def _parse_type_alias(self, is_pub: bool) -> TypeAlias:
        """Parse type Name = TypeExpr."""
        start = self._current()
        self._advance()  # consume type

        name_tok = self._expect(TokenType.IDENTIFIER, "expected type alias name")
        self._expect(TokenType.ASSIGN, "expected '=' after type alias name")
        type_expr = self._parse_type_expr()

        return TypeAlias(
            name=name_tok.value,
            type_expr=type_expr,
            is_pub=is_pub,
            location=self._loc_from(start),
        )

    # ── Const definition ──────────────────────────────────────────

    def _parse_const_def(self, is_pub: bool) -> ConstDef:
        """Parse const NAME: Type = value."""
        start = self._current()
        self._advance()  # consume const

        name_tok = self._expect(TokenType.IDENTIFIER, "expected constant name")
        self._expect(TokenType.COLON, "expected ':' after constant name")
        type_ann = self._parse_type_expr()
        self._expect(TokenType.ASSIGN, "expected '=' after type annotation")
        value = self._parse_expression()

        return ConstDef(
            name=name_tok.value,
            type_annotation=type_ann,
            value=value,
            is_pub=is_pub,
            location=self._loc_from(start),
        )

    # ── Statement parsing ─────────────────────────────────────────

    def _parse_statement(self) -> Union[Statement, Expression]:
        """Parse a statement or expression-statement."""
        tok = self._current()

        if self._check(TokenType.LET):
            return self._parse_let_binding()
        if self._check(TokenType.RETURN):
            return self._parse_return_stmt()
        if self._check(TokenType.BREAK):
            return self._parse_break_stmt()
        if self._check(TokenType.CONTINUE):
            return self._parse_continue_stmt()
        if self._check(TokenType.FOR):
            return self._parse_for_loop()
        if self._check(TokenType.WHILE):
            return self._parse_while_loop()
        if self._check(TokenType.LOOP):
            return self._parse_loop()
        if self._check(TokenType.GUARD):
            return self._parse_guard_stmt()
        if self._check(TokenType.IF):
            return self._parse_if_expr()
        if self._check(TokenType.MATCH):
            return self._parse_match_expr()

        # Expression or assignment
        expr = self._parse_expression()

        # Check if this is an assignment
        if self._current().type in _ASSIGN_OPS:
            op_tok = self._advance()
            op = _ASSIGN_OPS[op_tok.type]
            value = self._parse_expression()
            return Assignment(
                target=expr,
                operator=op,
                value=value,
                location=self._loc_from_tok(tok),
            )

        return ExpressionStmt(expr=expr, location=expr.location)

    # ── Let binding ───────────────────────────────────────────────

    def _parse_let_binding(self) -> LetBinding:
        """Parse let [mut] name|pattern [: Type] = expr."""
        start = self._current()
        self._advance()  # consume let

        is_mutable = self._match(TokenType.MUT)

        # Parse binding target: name or pattern
        name: Optional[str] = None
        pattern: Optional[Pattern] = None

        if self._check(TokenType.LPAREN):
            pattern = self._parse_pattern()
        elif self._check(TokenType.LBRACE):
            pattern = self._parse_pattern()
        elif self._check(TokenType.LBRACKET):
            pattern = self._parse_pattern()
        else:
            name_tok = self._expect(TokenType.IDENTIFIER, "expected variable name")
            name = name_tok.value

        # Optional type annotation
        type_ann: Optional[TypeExpr] = None
        if self._match(TokenType.COLON):
            type_ann = self._parse_type_expr()

        # Initializer
        self._expect(TokenType.ASSIGN, "expected '=' in let binding")
        value = self._parse_expression()

        return LetBinding(
            name=name,
            pattern=pattern,
            type_annotation=type_ann,
            value=value,
            is_mutable=is_mutable,
            location=self._loc_from(start),
        )

    # ── Control flow statements ───────────────────────────────────

    def _parse_return_stmt(self) -> ReturnStmt:
        """Parse return [expr]."""
        start = self._current()
        self._advance()  # consume return

        value: Optional[Expression] = None
        if not self._check(TokenType.RBRACE) and not self._check(TokenType.EOF):
            if not self._is_at_statement_start():
                value = self._parse_expression()

        return ReturnStmt(value=value, location=self._loc_from(start))

    def _parse_break_stmt(self) -> BreakStmt:
        """Parse break[:label]."""
        start = self._current()
        self._advance()  # consume break

        label: Optional[str] = None
        if self._match(TokenType.COLON):
            label_tok = self._expect(TokenType.IDENTIFIER, "expected label name after ':'")
            label = label_tok.value

        return BreakStmt(label=label, location=self._loc_from(start))

    def _parse_continue_stmt(self) -> ContinueStmt:
        """Parse continue[:label]."""
        start = self._current()
        self._advance()  # consume continue

        label: Optional[str] = None
        if self._match(TokenType.COLON):
            label_tok = self._expect(TokenType.IDENTIFIER, "expected label name after ':'")
            label = label_tok.value

        return ContinueStmt(label=label, location=self._loc_from(start))

    def _parse_for_loop(self) -> ForLoop:
        """Parse for[:label] binding in expr { body }."""
        start = self._current()
        self._advance()  # consume for

        label: Optional[str] = None
        if self._match(TokenType.COLON):
            label_tok = self._expect(TokenType.IDENTIFIER, "expected label")
            label = label_tok.value

        binding = self._parse_pattern()

        self._expect(TokenType.IN, "expected 'in' after for binding")
        iterable = self._parse_expression()
        body = self._parse_block()

        return ForLoop(
            label=label,
            binding=binding,
            iterable=iterable,
            body=body,
            location=self._loc_from(start),
        )

    def _parse_while_loop(self) -> WhileLoop:
        """Parse while condition { body }."""
        start = self._current()
        self._advance()  # consume while

        condition = self._parse_expression()
        body = self._parse_block()

        return WhileLoop(
            condition=condition,
            body=body,
            location=self._loc_from(start),
        )

    def _parse_loop(self) -> Loop:
        """Parse loop[:label] { body }."""
        start = self._current()
        self._advance()  # consume loop

        label: Optional[str] = None
        if self._match(TokenType.COLON):
            label_tok = self._expect(TokenType.IDENTIFIER, "expected label")
            label = label_tok.value

        body = self._parse_block()

        return Loop(label=label, body=body, location=self._loc_from(start))

    def _parse_guard_stmt(self) -> GuardStmt:
        """Parse guard condition else { early_exit }."""
        start = self._current()
        self._advance()  # consume guard

        condition = self._parse_expression()
        self._expect(TokenType.ELSE, "expected 'else' after guard condition")
        else_body = self._parse_block()

        return GuardStmt(
            condition=condition,
            else_body=else_body,
            location=self._loc_from(start),
        )

    # ── If expression ─────────────────────────────────────────────

    def _parse_if_expr(self) -> IfExpr:
        """Parse if cond { } [else if cond { }]* [else { }]."""
        start = self._current()
        self._advance()  # consume if

        condition = self._parse_expression()
        then_body = self._parse_block()

        else_if_clauses: list[tuple[Expression, Block]] = []
        else_body: Optional[Block] = None

        while self._match(TokenType.ELSE):
            if self._match(TokenType.IF):
                ei_cond = self._parse_expression()
                ei_body = self._parse_block()
                else_if_clauses.append((ei_cond, ei_body))
            else:
                else_body = self._parse_block()
                break

        return IfExpr(
            condition=condition,
            then_body=then_body,
            else_if_clauses=else_if_clauses,
            else_body=else_body,
            location=self._loc_from(start),
        )

    # ── Match expression ──────────────────────────────────────────

    def _parse_match_expr(self) -> MatchExpr:
        """Parse match subject { arms }."""
        start = self._current()
        self._advance()  # consume match

        subject = self._parse_expression()
        self._expect(TokenType.LBRACE, "expected '{' after match subject")

        arms: list[MatchArm] = []
        while not self._check(TokenType.RBRACE) and not self._check(TokenType.EOF):
            arms.append(self._parse_match_arm())
        self._expect(TokenType.RBRACE, "expected '}'")

        return MatchExpr(
            subject=subject,
            arms=arms,
            location=self._loc_from(start),
        )

    def _parse_match_arm(self) -> MatchArm:
        """Parse pattern [if guard] => body."""
        start = self._current()
        pattern = self._parse_pattern()

        guard: Optional[Expression] = None
        if self._match(TokenType.IF):
            guard = self._parse_expression()

        self._expect(TokenType.FAT_ARROW, "expected '=>' after match pattern")

        if self._check(TokenType.LBRACE):
            body: Expression = self._parse_block()
        else:
            body = self._parse_expression()

        return MatchArm(
            pattern=pattern,
            guard=guard,
            body=body,
            location=self._loc_from(start),
        )

    # ── Block ─────────────────────────────────────────────────────

    def _parse_block(self) -> Block:
        """Parse { statements }."""
        start = self._current()
        self._expect(TokenType.LBRACE, "expected '{'")

        stmts: list[Union[Statement, Expression]] = []
        while not self._check(TokenType.RBRACE) and not self._check(TokenType.EOF):
            try:
                stmt = self._parse_top_level_statement()
                if stmt is not None:
                    stmts.append(stmt)
            except ParseError as e:
                self._errors.add(e.error)
                self._synchronize()
                if self._errors.is_full():
                    break

        self._expect(TokenType.RBRACE, "expected '}'")

        return Block(statements=stmts, location=self._loc_from(start))

    # ── Expression parsing (Pratt) ────────────────────────────────

    def _parse_expression(self, min_prec: int = _Prec.NONE + 1) -> Expression:
        """Parse an expression using Pratt precedence climbing.

        Args:
            min_prec: Minimum precedence level to parse.

        Returns:
            The parsed expression.
        """
        left = self._parse_prefix()
        left = self._parse_postfix(left)

        while True:
            tok = self._current()
            prec = _INFIX_PRECEDENCE.get(tok.type, _Prec.NONE)
            if prec < min_prec:
                break

            # Right-associative operators use same precedence, left-assoc use prec+1
            if tok.type == TokenType.DOUBLE_STAR:
                next_prec = prec  # right-associative
            else:
                next_prec = prec + 1

            self._advance()  # consume operator

            # Special handling for range operators
            if tok.type in (TokenType.DOUBLE_DOT, TokenType.DOUBLE_DOT_EQ):
                right = self._parse_expression(next_prec)
                left = RangeExpr(
                    start=left,
                    end=right,
                    inclusive=(tok.type == TokenType.DOUBLE_DOT_EQ),
                    location=self._loc_from_tok(tok),
                )
                left = self._parse_postfix(left)
                continue

            # Special handling for pipe
            if tok.type == TokenType.PIPE_ARROW:
                right = self._parse_expression(next_prec)
                left = PipeExpr(left=left, right=right, location=self._loc_from_tok(tok))
                left = self._parse_postfix(left)
                continue

            # Special handling for ??
            if tok.type == TokenType.DOUBLE_QUESTION:
                right = self._parse_expression(next_prec)
                left = NullCoalesce(left=left, right=right, location=self._loc_from_tok(tok))
                left = self._parse_postfix(left)
                continue

            # >> as compose (at COMPOSE precedence)
            if tok.type == TokenType.SHR and prec == _Prec.COMPOSE:
                right = self._parse_expression(next_prec)
                left = ComposeExpr(left=left, right=right, location=self._loc_from_tok(tok))
                left = self._parse_postfix(left)
                continue

            right = self._parse_expression(next_prec)

            # Map token to operator string
            op_str = self._token_to_op_str(tok)
            left = BinaryOp(
                left=left, operator=op_str, right=right,
                location=self._loc_from_tok(tok),
            )
            left = self._parse_postfix(left)

        return left

    def _parse_prefix(self) -> Expression:
        """Parse a prefix expression: literal, identifier, unary op, grouping, etc."""
        tok = self._current()

        # Unary operators
        if tok.type == TokenType.MINUS:
            self._advance()
            operand = self._parse_expression(_Prec.UNARY)
            return UnaryOp(
                operator="-", operand=operand, location=self._loc_from_tok(tok),
            )
        if tok.type == TokenType.NOT:
            self._advance()
            operand = self._parse_expression(_Prec.UNARY)
            return UnaryOp(
                operator="not", operand=operand, location=self._loc_from_tok(tok),
            )
        if tok.type == TokenType.TILDE:
            self._advance()
            operand = self._parse_expression(_Prec.UNARY)
            return UnaryOp(
                operator="~", operand=operand, location=self._loc_from_tok(tok),
            )

        # Literals
        if tok.type == TokenType.INT_LIT:
            self._advance()
            return IntLiteral(value=int(tok.value), location=self._loc_from_tok(tok))
        if tok.type == TokenType.FLOAT_LIT:
            self._advance()
            return FloatLiteral(value=float(tok.value), location=self._loc_from_tok(tok))
        if tok.type == TokenType.TRUE:
            self._advance()
            return BoolLiteral(value=True, location=self._loc_from_tok(tok))
        if tok.type == TokenType.FALSE:
            self._advance()
            return BoolLiteral(value=False, location=self._loc_from_tok(tok))
        if tok.type == TokenType.STRING_LIT:
            self._advance()
            return StringLiteral(value=tok.value, location=self._loc_from_tok(tok))
        if tok.type == TokenType.CHAR_LIT:
            self._advance()
            return CharLiteral(value=tok.value, location=self._loc_from_tok(tok))

        # Interpolated string
        if tok.type == TokenType.STRING_START:
            return self._parse_string_interp()

        # None/Some/Ok/Err — enum-like constructors
        if tok.type == TokenType.NONE:
            self._advance()
            return Identifier(name="None", location=self._loc_from_tok(tok))
        if tok.type == TokenType.SOME:
            self._advance()
            return self._parse_variant_call("Some", tok)
        if tok.type == TokenType.OK:
            self._advance()
            return self._parse_variant_call("Ok", tok)
        if tok.type == TokenType.ERR:
            self._advance()
            return self._parse_variant_call("Err", tok)

        # Panic
        if tok.type == TokenType.PANIC:
            self._advance()
            return self._parse_simple_call("panic", tok)

        # Self keyword used as an expression
        if tok.type == TokenType.SELF:
            self._advance()
            return Identifier(name="self", location=self._loc_from_tok(tok))

        # Identifier (variable, function name, type name)
        if tok.type == TokenType.IDENTIFIER:
            self._advance()
            ident = Identifier(name=tok.value, location=self._loc_from_tok(tok))

            # Check for struct initialization: Name { fields }
            if (self._check(TokenType.LBRACE)
                    and tok.value[0:1].isupper()
                    and not self._is_in_expression_context()):
                return self._parse_struct_init(tok.value, tok)

            return ident

        # If expression
        if tok.type == TokenType.IF:
            return self._parse_if_expr()

        # Match expression
        if tok.type == TokenType.MATCH:
            return self._parse_match_expr()

        # Parenthesized expression or tuple
        if tok.type == TokenType.LPAREN:
            return self._parse_paren_or_tuple()

        # List literal
        if tok.type == TokenType.LBRACKET:
            return self._parse_list_literal()

        # Map or set literal
        if tok.type == TokenType.LBRACE:
            return self._parse_map_or_set_literal()

        # Lambda: |params| body
        if tok.type == TokenType.PIPE_SINGLE:
            return self._parse_lambda()

        # Spread
        if tok.type == TokenType.DOUBLE_DOT:
            self._advance()
            expr = self._parse_expression(_Prec.UNARY)
            return Spread(expr=expr, location=self._loc_from_tok(tok))

        self._error_at_current(
            "E101",
            f"expected an expression but found '{tok.value}'",
            "an expression is a value, variable, function call, or operator expression",
        )
        raise AssertionError  # pragma: no cover

    def _parse_postfix(self, left: Expression) -> Expression:
        """Parse postfix operators: !, ?., ., (), []."""
        while True:
            tok = self._current()

            # Error propagation: expr!
            if tok.type == TokenType.BANG:
                self._advance()
                left = ErrorPropagate(
                    expr=left, location=self._loc_from_tok(tok),
                )
                continue

            # Optional chaining: expr?.field
            if tok.type == TokenType.QUESTION_DOT:
                self._advance()
                field_tok = self._expect(TokenType.IDENTIFIER, "expected field name after '?.'")
                left = OptionalChain(
                    object=left, field=field_tok.value,
                    location=self._loc_from_tok(tok),
                )
                continue

            # Field access or method call: expr.field or expr.method(args)
            if tok.type == TokenType.DOT:
                self._advance()
                field_tok = self._expect(TokenType.IDENTIFIER, "expected field or method name")

                if self._check(TokenType.LPAREN):
                    # Method call
                    self._advance()  # consume (
                    args = self._parse_argument_list()
                    self._expect(TokenType.RPAREN, "expected ')'")
                    left = MethodCall(
                        object=left, method=field_tok.value, arguments=args,
                        location=self._loc_from_tok(tok),
                    )
                else:
                    left = FieldAccess(
                        object=left, field=field_tok.value,
                        location=self._loc_from_tok(tok),
                    )
                continue

            # Function call: expr(args)
            if tok.type == TokenType.LPAREN:
                self._advance()
                args = self._parse_argument_list()
                self._expect(TokenType.RPAREN, "expected ')'")
                left = Call(
                    callee=left, arguments=args,
                    location=self._loc_from_tok(tok),
                )
                continue

            # Index access: expr[index]
            if tok.type == TokenType.LBRACKET:
                self._advance()
                index = self._parse_expression()
                self._expect(TokenType.RBRACKET, "expected ']'")
                left = IndexAccess(
                    object=left, index=index,
                    location=self._loc_from_tok(tok),
                )
                continue

            break

        return left

    # ── Compound expression parsers ───────────────────────────────

    def _parse_string_interp(self) -> StringInterp:
        """Parse an interpolated string: "text {expr} text"."""
        start = self._current()
        parts: list[Expression] = []

        # STRING_START
        tok = self._advance()
        if tok.value:
            parts.append(StringLiteral(value=tok.value, location=self._loc_from_tok(tok)))

        while True:
            if self._check(TokenType.INTERP_START):
                self._advance()  # consume {
                expr = self._parse_expression()
                parts.append(expr)
                self._expect(TokenType.INTERP_END, "expected '}' closing interpolation")

                # Next should be STRING_PART or STRING_END
                if self._check(TokenType.STRING_PART):
                    part_tok = self._advance()
                    if part_tok.value:
                        parts.append(StringLiteral(
                            value=part_tok.value, location=self._loc_from_tok(part_tok),
                        ))
                elif self._check(TokenType.STRING_END):
                    end_tok = self._advance()
                    if end_tok.value:
                        parts.append(StringLiteral(
                            value=end_tok.value, location=self._loc_from_tok(end_tok),
                        ))
                    break
                else:
                    break
            elif self._check(TokenType.STRING_END):
                end_tok = self._advance()
                if end_tok.value:
                    parts.append(StringLiteral(
                        value=end_tok.value, location=self._loc_from_tok(end_tok),
                    ))
                break
            else:
                break

        return StringInterp(parts=parts, location=self._loc_from(start))

    def _parse_variant_call(self, name: str, start_tok: Token) -> Expression:
        """Parse Some(expr), Ok(expr), Err(expr)."""
        if self._match(TokenType.LPAREN):
            args = self._parse_argument_list()
            self._expect(TokenType.RPAREN, "expected ')'")
            return Call(
                callee=Identifier(name=name, location=self._loc_from_tok(start_tok)),
                arguments=args,
                location=self._loc_from_tok(start_tok),
            )
        return Identifier(name=name, location=self._loc_from_tok(start_tok))

    def _parse_simple_call(self, name: str, start_tok: Token) -> Expression:
        """Parse a simple call like panic(msg)."""
        self._expect(TokenType.LPAREN, f"expected '(' after '{name}'")
        args = self._parse_argument_list()
        self._expect(TokenType.RPAREN, "expected ')'")
        return Call(
            callee=Identifier(name=name, location=self._loc_from_tok(start_tok)),
            arguments=args,
            location=self._loc_from_tok(start_tok),
        )

    def _parse_struct_init(self, name: str, start_tok: Token) -> StructInit:
        """Parse StructName { field: value, ..spread }."""
        self._advance()  # consume {
        fields: list[FieldInit] = []
        spread: Optional[Expression] = None

        while not self._check(TokenType.RBRACE) and not self._check(TokenType.EOF):
            if self._check(TokenType.DOUBLE_DOT):
                dot_tok = self._advance()
                spread = self._parse_expression()
                if not self._match(TokenType.COMMA):
                    break
                continue

            f_start = self._current()
            f_name_tok = self._expect(TokenType.IDENTIFIER, "expected field name")
            self._expect(TokenType.COLON, "expected ':' after field name")
            f_value = self._parse_expression()
            fields.append(FieldInit(
                name=f_name_tok.value,
                value=f_value,
                location=self._loc_from(f_start),
            ))
            if not self._match(TokenType.COMMA):
                break

        self._expect(TokenType.RBRACE, "expected '}'")

        return StructInit(
            struct_name=name,
            fields=fields,
            spread=spread,
            location=self._loc_from_tok(start_tok),
        )

    def _parse_paren_or_tuple(self) -> Expression:
        """Parse (expr) or (expr1, expr2, ...)."""
        start = self._current()
        self._advance()  # consume (

        if self._check(TokenType.RPAREN):
            # Empty tuple ()
            self._advance()
            return TupleLiteral(elements=[], location=self._loc_from(start))

        first = self._parse_expression()

        if self._match(TokenType.COMMA):
            # Tuple
            elements: list[Expression] = [first]
            if not self._check(TokenType.RPAREN):
                elements.append(self._parse_expression())
                while self._match(TokenType.COMMA):
                    if self._check(TokenType.RPAREN):
                        break
                    elements.append(self._parse_expression())
            self._expect(TokenType.RPAREN, "expected ')'")
            return TupleLiteral(elements=elements, location=self._loc_from(start))

        # Parenthesized expression
        self._expect(TokenType.RPAREN, "expected ')'")
        return first

    def _parse_list_literal(self) -> Expression:
        """Parse [elem1, elem2, ...]."""
        start = self._current()
        self._advance()  # consume [

        elements: list[Expression] = []
        while not self._check(TokenType.RBRACKET) and not self._check(TokenType.EOF):
            elements.append(self._parse_expression())
            if not self._match(TokenType.COMMA):
                break

        self._expect(TokenType.RBRACKET, "expected ']'")
        return ListLiteral(elements=elements, location=self._loc_from(start))

    def _parse_map_or_set_literal(self) -> Expression:
        """Parse {k: v, ...} or {elem, ...} or {}."""
        start = self._current()
        self._advance()  # consume {

        if self._check(TokenType.RBRACE):
            # Empty map {}
            self._advance()
            return MapLiteral(entries=[], location=self._loc_from(start))

        first = self._parse_expression()

        if self._match(TokenType.COLON):
            # Map literal
            first_val = self._parse_expression()
            entries: list[tuple[Expression, Expression]] = [(first, first_val)]
            while self._match(TokenType.COMMA):
                if self._check(TokenType.RBRACE):
                    break
                key = self._parse_expression()
                self._expect(TokenType.COLON, "expected ':' in map literal")
                val = self._parse_expression()
                entries.append((key, val))
            self._expect(TokenType.RBRACE, "expected '}'")
            return MapLiteral(entries=entries, location=self._loc_from(start))

        # Set literal
        elements: list[Expression] = [first]
        while self._match(TokenType.COMMA):
            if self._check(TokenType.RBRACE):
                break
            elements.append(self._parse_expression())
        self._expect(TokenType.RBRACE, "expected '}'")
        return SetLiteral(elements=elements, location=self._loc_from(start))

    def _parse_lambda(self) -> Lambda:
        """Parse |params| body or |params| { block }."""
        start = self._current()
        self._advance()  # consume |

        params: list[Parameter] = []
        if not self._check(TokenType.PIPE_SINGLE):
            params = self._parse_lambda_params()
        self._expect(TokenType.PIPE_SINGLE, "expected '|' to close lambda parameters")

        # Optional return type
        return_type: Optional[TypeExpr] = None
        if self._match(TokenType.ARROW):
            return_type = self._parse_type_expr()

        if self._check(TokenType.LBRACE):
            body: Expression = self._parse_block()
        else:
            body = self._parse_expression()

        return Lambda(
            params=params,
            return_type=return_type,
            body=body,
            location=self._loc_from(start),
        )

    def _parse_lambda_params(self) -> list[Parameter]:
        """Parse lambda parameter list (without outer ||)."""
        params: list[Parameter] = []
        params.append(self._parse_lambda_param())
        while self._match(TokenType.COMMA):
            params.append(self._parse_lambda_param())
        return params

    def _parse_lambda_param(self) -> Parameter:
        """Parse a lambda parameter: name[: Type]."""
        start = self._current()
        name_tok = self._expect(TokenType.IDENTIFIER, "expected parameter name")

        type_ann: Optional[TypeExpr] = None
        if self._match(TokenType.COLON):
            type_ann = self._parse_type_expr()

        return Parameter(
            name=name_tok.value,
            type_annotation=type_ann,
            location=self._loc_from(start),
        )

    def _parse_argument_list(self) -> list[Argument]:
        """Parse a comma-separated argument list for function calls."""
        args: list[Argument] = []
        if self._check(TokenType.RPAREN):
            return args

        args.append(self._parse_argument())
        while self._match(TokenType.COMMA):
            if self._check(TokenType.RPAREN):
                break
            args.append(self._parse_argument())

        return args

    def _parse_argument(self) -> Argument:
        """Parse a single argument: [name:] expr."""
        start = self._current()

        # Check for named argument: name: expr
        if (self._check(TokenType.IDENTIFIER)
                and self._peek_type(1) == TokenType.COLON
                and self._peek_type(2) != TokenType.COLON):
            name_tok = self._advance()
            self._advance()  # consume :
            value = self._parse_expression()
            return Argument(
                name=name_tok.value, value=value, location=self._loc_from(start),
            )

        value = self._parse_expression()
        return Argument(name=None, value=value, location=self._loc_from(start))

    # ── Pattern parsing ───────────────────────────────────────────

    def _parse_pattern(self) -> Pattern:
        """Parse a pattern for match arms or destructuring."""
        left = self._parse_single_pattern()

        # Or-pattern: pat1 | pat2
        if self._check(TokenType.PIPE_SINGLE):
            patterns: list[Pattern] = [left]
            while self._match(TokenType.PIPE_SINGLE):
                patterns.append(self._parse_single_pattern())
            return OrPattern(patterns=patterns, location=left.location)

        return left

    def _parse_single_pattern(self) -> Pattern:
        """Parse a single pattern (no or-pattern)."""
        tok = self._current()

        # Wildcard: _
        if tok.type == TokenType.IDENTIFIER and tok.value == "_":
            self._advance()
            return WildcardPattern(location=self._loc_from_tok(tok))

        # Rest pattern: ..rest or ..
        if tok.type == TokenType.DOUBLE_DOT:
            self._advance()
            name: Optional[str] = None
            if self._check(TokenType.IDENTIFIER):
                name_tok = self._advance()
                name = name_tok.value
            return RestPattern(name=name, location=self._loc_from_tok(tok))

        # Tuple pattern: (a, b, c)
        if tok.type == TokenType.LPAREN:
            return self._parse_tuple_pattern()

        # Struct pattern: {name, age}
        if tok.type == TokenType.LBRACE:
            return self._parse_struct_pattern()

        # List pattern: [first, ..rest]
        if tok.type == TokenType.LBRACKET:
            return self._parse_list_pattern()

        # None keyword
        if tok.type == TokenType.NONE:
            self._advance()
            return EnumPattern(
                enum_name=None, variant="None", fields=[],
                location=self._loc_from_tok(tok),
            )

        # Some(x), Ok(x), Err(x) — variant patterns
        if tok.type in (TokenType.SOME, TokenType.OK, TokenType.ERR):
            self._advance()
            variant = tok.value
            if self._match(TokenType.LPAREN):
                fields: list[Pattern] = []
                if not self._check(TokenType.RPAREN):
                    fields.append(self._parse_pattern())
                    while self._match(TokenType.COMMA):
                        fields.append(self._parse_pattern())
                self._expect(TokenType.RPAREN, "expected ')'")
                return EnumPattern(
                    enum_name=None, variant=variant, fields=fields,
                    location=self._loc_from_tok(tok),
                )
            return EnumPattern(
                enum_name=None, variant=variant, fields=[],
                location=self._loc_from_tok(tok),
            )

        # Literal patterns: int, float, string, bool
        if tok.type == TokenType.INT_LIT:
            self._advance()
            lit = IntLiteral(value=int(tok.value), location=self._loc_from_tok(tok))
            # Check for range pattern
            if self._check(TokenType.DOUBLE_DOT) or self._check(TokenType.DOUBLE_DOT_EQ):
                range_tok = self._advance()
                end_tok = self._expect(TokenType.INT_LIT, "expected end of range")
                end_lit = IntLiteral(value=int(end_tok.value), location=self._loc_from_tok(end_tok))
                return RangePattern(
                    start=lit, end=end_lit,
                    inclusive=(range_tok.type == TokenType.DOUBLE_DOT_EQ),
                    location=self._loc_from_tok(tok),
                )
            return LiteralPattern(value=lit, location=self._loc_from_tok(tok))

        if tok.type == TokenType.FLOAT_LIT:
            self._advance()
            lit_f = FloatLiteral(value=float(tok.value), location=self._loc_from_tok(tok))
            return LiteralPattern(value=lit_f, location=self._loc_from_tok(tok))

        if tok.type == TokenType.STRING_LIT:
            self._advance()
            lit_s = StringLiteral(value=tok.value, location=self._loc_from_tok(tok))
            return LiteralPattern(value=lit_s, location=self._loc_from_tok(tok))

        if tok.type in (TokenType.TRUE, TokenType.FALSE):
            self._advance()
            lit_b = BoolLiteral(value=(tok.type == TokenType.TRUE), location=self._loc_from_tok(tok))
            return LiteralPattern(value=lit_b, location=self._loc_from_tok(tok))

        # Identifier — could be variable pattern or enum variant
        if tok.type == TokenType.IDENTIFIER:
            self._advance()

            # Check for Enum.Variant(fields) or Variant(fields)
            if self._match(TokenType.DOT):
                variant_tok = self._expect(TokenType.IDENTIFIER, "expected variant name")
                if self._match(TokenType.LPAREN):
                    fields_p: list[Pattern] = []
                    if not self._check(TokenType.RPAREN):
                        fields_p.append(self._parse_pattern())
                        while self._match(TokenType.COMMA):
                            fields_p.append(self._parse_pattern())
                    self._expect(TokenType.RPAREN, "expected ')'")
                    return EnumPattern(
                        enum_name=tok.value, variant=variant_tok.value,
                        fields=fields_p, location=self._loc_from_tok(tok),
                    )
                return EnumPattern(
                    enum_name=tok.value, variant=variant_tok.value,
                    fields=[], location=self._loc_from_tok(tok),
                )

            # Check for Variant(fields) — uppercase identifier
            if self._match(TokenType.LPAREN):
                fields_q: list[Pattern] = []
                if not self._check(TokenType.RPAREN):
                    fields_q.append(self._parse_pattern())
                    while self._match(TokenType.COMMA):
                        fields_q.append(self._parse_pattern())
                self._expect(TokenType.RPAREN, "expected ')'")
                return EnumPattern(
                    enum_name=None, variant=tok.value,
                    fields=fields_q, location=self._loc_from_tok(tok),
                )

            # Plain variable pattern
            return VariablePattern(name=tok.value, location=self._loc_from_tok(tok))

        # Negative integer literal pattern
        if tok.type == TokenType.MINUS:
            self._advance()
            num_tok = self._expect(TokenType.INT_LIT, "expected number after '-' in pattern")
            lit_neg = IntLiteral(value=-int(num_tok.value), location=self._loc_from_tok(tok))
            return LiteralPattern(value=lit_neg, location=self._loc_from_tok(tok))

        self._error_at_current(
            "E109", "invalid pattern in match arm",
            "valid patterns: literal, variable, _, (a, b), {field}, Variant(x), a | b, 1..10",
        )
        raise AssertionError  # pragma: no cover

    def _parse_tuple_pattern(self) -> TuplePattern:
        """Parse (a, b, c) tuple pattern."""
        start = self._current()
        self._advance()  # consume (

        elements: list[Pattern] = []
        if not self._check(TokenType.RPAREN):
            elements.append(self._parse_pattern())
            while self._match(TokenType.COMMA):
                if self._check(TokenType.RPAREN):
                    break
                elements.append(self._parse_pattern())
        self._expect(TokenType.RPAREN, "expected ')'")

        return TuplePattern(elements=elements, location=self._loc_from(start))

    def _parse_struct_pattern(self) -> StructPattern:
        """Parse {name, age: years} struct pattern."""
        start = self._current()
        self._advance()  # consume {

        fields: list[FieldPattern] = []
        while not self._check(TokenType.RBRACE) and not self._check(TokenType.EOF):
            f_start = self._current()
            f_name_tok = self._expect(TokenType.IDENTIFIER, "expected field name")
            f_pattern: Optional[Pattern] = None
            if self._match(TokenType.COLON):
                f_pattern = self._parse_pattern()
            fields.append(FieldPattern(
                name=f_name_tok.value, pattern=f_pattern,
                location=self._loc_from(f_start),
            ))
            if not self._match(TokenType.COMMA):
                break
        self._expect(TokenType.RBRACE, "expected '}'")

        return StructPattern(
            struct_name=None, fields=fields, location=self._loc_from(start),
        )

    def _parse_list_pattern(self) -> TuplePattern:
        """Parse [first, ..rest] list destructuring pattern (using TuplePattern)."""
        start = self._current()
        self._advance()  # consume [

        elements: list[Pattern] = []
        if not self._check(TokenType.RBRACKET):
            elements.append(self._parse_pattern())
            while self._match(TokenType.COMMA):
                if self._check(TokenType.RBRACKET):
                    break
                elements.append(self._parse_pattern())
        self._expect(TokenType.RBRACKET, "expected ']'")

        return TuplePattern(elements=elements, location=self._loc_from(start))

    # ── Type expression parsing ───────────────────────────────────

    def _parse_type_expr(self) -> TypeExpr:
        """Parse a type expression: int, [T], {K: V}, (T, U), Option[T], etc."""
        tok = self._current()

        # List type: [T]
        if tok.type == TokenType.LBRACKET:
            self._advance()
            element = self._parse_type_expr()
            self._expect(TokenType.RBRACKET, "expected ']'")
            return TypeList(element=element, location=self._loc_from_tok(tok))

        # Tuple type or function type: (T, U)
        if tok.type == TokenType.LPAREN:
            return self._parse_tuple_type()

        # Map or set type: {K: V} or {T}
        if tok.type == TokenType.LBRACE:
            return self._parse_map_or_set_type()

        # Named type: int, MyStruct, Result[T, E]
        if tok.type == TokenType.IDENTIFIER or tok.type in (
            TokenType.SOME, TokenType.NONE, TokenType.OK, TokenType.ERR,
        ):
            name_tok = self._advance()
            name = name_tok.value

            # Check for generic: Name[T, U]
            if self._check(TokenType.LBRACKET):
                self._advance()
                args: list[TypeExpr] = [self._parse_type_expr()]
                while self._match(TokenType.COMMA):
                    args.append(self._parse_type_expr())
                self._expect(TokenType.RBRACKET, "expected ']'")
                return TypeGeneric(name=name, args=args, location=self._loc_from_tok(tok))

            return TypeName(name=name, location=self._loc_from_tok(tok))

        self._error_at_current(
            "E102",
            f"expected a type annotation but found '{tok.value}'",
            "types include: int, float, bool, str, [T], {{K: V}}, Option[T], Result[T, E]",
        )
        raise AssertionError  # pragma: no cover

    def _parse_tuple_type(self) -> TypeExpr:
        """Parse (T, U) tuple type or (T) -> R function type."""
        start = self._current()
        self._advance()  # consume (

        if self._check(TokenType.RPAREN):
            self._advance()
            if self._match(TokenType.ARROW):
                ret = self._parse_type_expr()
                return TypeFunction(params=[], return_type=ret, location=self._loc_from(start))
            return TypeTuple(elements=[], location=self._loc_from(start))

        first = self._parse_type_expr()
        elements: list[TypeExpr] = [first]

        while self._match(TokenType.COMMA):
            if self._check(TokenType.RPAREN):
                break
            elements.append(self._parse_type_expr())

        self._expect(TokenType.RPAREN, "expected ')'")

        # Check for function type: (T, U) -> R
        if self._match(TokenType.ARROW):
            ret = self._parse_type_expr()
            return TypeFunction(params=elements, return_type=ret, location=self._loc_from(start))

        if len(elements) == 1:
            return first  # just a parenthesized type

        return TypeTuple(elements=elements, location=self._loc_from(start))

    def _parse_map_or_set_type(self) -> TypeExpr:
        """Parse {K: V} map type or {T} set type."""
        start = self._current()
        self._advance()  # consume {

        first = self._parse_type_expr()

        if self._match(TokenType.COLON):
            value = self._parse_type_expr()
            self._expect(TokenType.RBRACE, "expected '}'")
            return TypeMap(key=first, value=value, location=self._loc_from(start))

        self._expect(TokenType.RBRACE, "expected '}'")
        return TypeSet(element=first, location=self._loc_from(start))

    def _parse_optional_type_params(self) -> list[TypeParam]:
        """Parse optional [T, U: Bound] type parameters."""
        if not self._check(TokenType.LBRACKET):
            return []

        self._advance()  # consume [
        params: list[TypeParam] = []

        params.append(self._parse_type_param())
        while self._match(TokenType.COMMA):
            params.append(self._parse_type_param())

        self._expect(TokenType.RBRACKET, "expected ']'")
        return params

    def _parse_type_param(self) -> TypeParam:
        """Parse a type parameter: T or T: Bound + Bound2."""
        start = self._current()
        name_tok = self._expect(TokenType.IDENTIFIER, "expected type parameter name")
        bounds: list[str] = []

        if self._match(TokenType.COLON):
            bound_tok = self._expect(TokenType.IDENTIFIER, "expected trait bound")
            bounds.append(bound_tok.value)
            while self._match(TokenType.PLUS):
                bound_tok = self._expect(TokenType.IDENTIFIER, "expected trait bound")
                bounds.append(bound_tok.value)

        return TypeParam(
            name=name_tok.value, bounds=bounds, location=self._loc_from(start),
        )

    # ── Token navigation helpers ──────────────────────────────────

    def _current(self) -> Token:
        """Return the current token without consuming."""
        return self._tokens[self._pos]

    def _previous(self) -> Token:
        """Return the previously consumed token."""
        return self._tokens[max(0, self._pos - 1)]

    def _advance(self) -> Token:
        """Consume and return the current token."""
        tok = self._tokens[self._pos]
        if tok.type != TokenType.EOF:
            self._pos += 1
        return tok

    def _check(self, tt: TokenType) -> bool:
        """Return True if current token matches the given type."""
        return self._current().type == tt

    def _match(self, tt: TokenType) -> bool:
        """Consume current token if it matches, return whether it matched."""
        if self._check(tt):
            self._advance()
            return True
        return False

    def _expect(self, tt: TokenType, message: str) -> Token:
        """Consume current token if it matches, else raise ParseError.

        Args:
            tt: Expected token type.
            message: Error message if not matched.

        Returns:
            The consumed token.

        Raises:
            ParseError: If current token doesn't match.
        """
        if self._check(tt):
            return self._advance()
        self._error_at_current("E100", message, f"expected {tt.name}")
        raise AssertionError  # pragma: no cover

    def _peek_type(self, offset: int) -> TokenType:
        """Peek at a token type at a given offset from current.

        Args:
            offset: How many tokens ahead to look.

        Returns:
            The token type at that offset.
        """
        idx = self._pos + offset
        if idx >= len(self._tokens):
            return TokenType.EOF
        return self._tokens[idx].type

    # ── Location helpers ──────────────────────────────────────────

    def _loc_from(self, start: Token) -> SourceLocation:
        """Create a SourceLocation spanning from start to current position.

        Args:
            start: The start token.

        Returns:
            A SourceLocation.
        """
        prev = self._previous()
        return SourceLocation(
            file=self._file,
            line=start.line,
            column=start.column,
            end_line=prev.end_line,
            end_column=prev.end_column,
        )

    def _loc_from_tok(self, tok: Token) -> SourceLocation:
        """Create a SourceLocation from a single token.

        Args:
            tok: The token.

        Returns:
            A SourceLocation.
        """
        return SourceLocation(
            file=self._file,
            line=tok.line,
            column=tok.column,
            end_line=tok.end_line,
            end_column=tok.end_column,
        )

    # ── Operator helpers ──────────────────────────────────────────

    @staticmethod
    def _token_to_op_str(tok: Token) -> str:
        """Convert an operator token to its string representation.

        Args:
            tok: The operator token.

        Returns:
            The operator as a string.
        """
        mapping: dict[TokenType, str] = {
            TokenType.PLUS: "+",
            TokenType.MINUS: "-",
            TokenType.STAR: "*",
            TokenType.SLASH: "/",
            TokenType.DOUBLE_SLASH: "//",
            TokenType.PERCENT: "%",
            TokenType.DOUBLE_STAR: "**",
            TokenType.EQ: "==",
            TokenType.NEQ: "!=",
            TokenType.LT: "<",
            TokenType.GT: ">",
            TokenType.LTE: "<=",
            TokenType.GTE: ">=",
            TokenType.AND: "and",
            TokenType.OR: "or",
            TokenType.AMP: "&",
            TokenType.PIPE_SINGLE: "|",
            TokenType.CARET: "^",
            TokenType.SHL: "<<",
            TokenType.SHR: ">>",
        }
        return mapping.get(tok.type, tok.value)

    # ── Error handling ────────────────────────────────────────────

    def _error_at_current(self, code: str, message: str, hint: str) -> None:
        """Raise a ParseError at the current token position.

        Args:
            code: Error code.
            message: Error message.
            hint: Actionable hint.

        Raises:
            ParseError: Always.
        """
        tok = self._current()
        raise ParseError(ZyraError(
            code=code,
            category=ErrorCategory.PARSE,
            message=message,
            location=ErrSourceLocation(
                file=self._file,
                line=tok.line,
                column=tok.column,
                end_line=tok.end_line,
                end_column=tok.end_column,
            ),
            source_line=f"(near token '{tok.value}')",
            hint=hint,
        ))

    def _synchronize(self) -> None:
        """Advance to the next synchronization point after an error."""
        while not self._check(TokenType.EOF):
            if self._current().type in _SYNC_TOKENS:
                return
            self._advance()

    def _is_at_statement_start(self) -> bool:
        """Check if the current token could start a new statement."""
        return self._current().type in _SYNC_TOKENS

    def _is_in_expression_context(self) -> bool:
        """Heuristic: are we in a context where { would be a block not struct init?

        Returns False (allowing struct init) when we just saw an identifier that
        looks like a type name (starts uppercase). This avoids ambiguity between
        struct init and block expressions.
        """
        # If the previous token was inside certain contexts, { means block
        prev = self._previous()
        if prev.type in (TokenType.ASSIGN, TokenType.FAT_ARROW, TokenType.LPAREN,
                         TokenType.COMMA, TokenType.RETURN, TokenType.PIPE_ARROW):
            return True
        return False
