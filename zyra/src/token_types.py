"""Token type definitions and Token dataclass for the Zyra lexer.

Defines all token kinds (keywords, operators, delimiters, literals, interpolation
markers, special tokens) and the immutable Token dataclass carrying position info.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class TokenType(Enum):
    """All token types in the Zyra language."""

    # --- Keywords ---
    FN = auto()
    LET = auto()
    MUT = auto()
    IF = auto()
    ELSE = auto()
    MATCH = auto()
    FOR = auto()
    WHILE = auto()
    LOOP = auto()
    RETURN = auto()
    BREAK = auto()
    CONTINUE = auto()
    GUARD = auto()
    STRUCT = auto()
    ENUM = auto()
    TRAIT = auto()
    IMPL = auto()
    USE = auto()
    PUB = auto()
    PURE = auto()
    TYPE = auto()
    CONST = auto()
    AND = auto()
    OR = auto()
    NOT = auto()
    TRUE = auto()
    FALSE = auto()
    NONE = auto()
    SOME = auto()
    OK = auto()
    ERR = auto()
    AS = auto()
    IN = auto()
    SELF = auto()
    SPAWN = auto()
    SCOPE = auto()
    PANIC = auto()

    # --- Literals ---
    INT_LIT = auto()
    FLOAT_LIT = auto()
    STRING_LIT = auto()
    CHAR_LIT = auto()

    # --- String interpolation ---
    STRING_START = auto()    # opening " before first interpolation
    STRING_PART = auto()     # string segment between interpolations
    STRING_END = auto()      # closing segment after last interpolation
    INTERP_START = auto()    # { inside interpolated string
    INTERP_END = auto()      # } closing interpolation

    # --- Identifiers ---
    IDENTIFIER = auto()

    # --- Arithmetic operators ---
    PLUS = auto()            # +
    MINUS = auto()           # -
    STAR = auto()            # *
    SLASH = auto()           # /
    DOUBLE_SLASH = auto()    # //
    PERCENT = auto()         # %
    DOUBLE_STAR = auto()     # **

    # --- Comparison operators ---
    EQ = auto()              # ==
    NEQ = auto()             # !=
    LT = auto()              # <
    GT = auto()              # >
    LTE = auto()             # <=
    GTE = auto()             # >=

    # --- Bitwise operators ---
    AMP = auto()             # &
    PIPE_SINGLE = auto()     # | (single pipe, bitwise or)
    CARET = auto()           # ^
    TILDE = auto()           # ~
    SHL = auto()             # <<
    SHR = auto()             # >> (also function compose, resolved by parser)

    # --- Pipe and compose ---
    PIPE_ARROW = auto()      # |>

    # --- Optional/error operators ---
    QUESTION_DOT = auto()    # ?.
    DOUBLE_QUESTION = auto() # ??
    BANG = auto()             # !

    # --- Dot and range ---
    DOT = auto()             # .
    DOUBLE_DOT = auto()      # ..
    DOUBLE_DOT_EQ = auto()   # ..=

    # --- Arrows ---
    ARROW = auto()           # ->
    FAT_ARROW = auto()       # =>

    # --- Assignment operators ---
    ASSIGN = auto()          # =
    PLUS_EQ = auto()         # +=
    MINUS_EQ = auto()        # -=
    STAR_EQ = auto()         # *=
    SLASH_EQ = auto()        # /=
    DOUBLE_SLASH_EQ = auto() # //=
    PERCENT_EQ = auto()      # %=
    DOUBLE_STAR_EQ = auto()  # **=

    # --- Delimiters ---
    LPAREN = auto()          # (
    RPAREN = auto()          # )
    LBRACE = auto()          # {
    RBRACE = auto()          # }
    LBRACKET = auto()        # [
    RBRACKET = auto()        # ]
    COMMA = auto()           # ,
    COLON = auto()           # :

    # --- Special ---
    EOF = auto()
    NEWLINE = auto()         # currently unused but reserved


@dataclass(slots=True, frozen=True)
class Token:
    """An immutable token with its type, value, and precise source location.

    Attributes:
        type: The token kind.
        value: The raw string value from source.
        file: Source file path.
        line: 1-based starting line number.
        column: 1-based starting column number.
        end_line: 1-based ending line number.
        end_column: 1-based ending column (exclusive, one past last char).
    """

    type: TokenType
    value: str
    file: str
    line: int
    column: int
    end_line: int
    end_column: int

    def __repr__(self) -> str:
        """Return a compact representation for debugging."""
        return (
            f"Token({self.type.name}, {self.value!r}, "
            f"{self.line}:{self.column}-{self.end_line}:{self.end_column})"
        )


# Mapping from keyword strings to their token types.
KEYWORDS: dict[str, TokenType] = {
    "fn": TokenType.FN,
    "let": TokenType.LET,
    "mut": TokenType.MUT,
    "if": TokenType.IF,
    "else": TokenType.ELSE,
    "match": TokenType.MATCH,
    "for": TokenType.FOR,
    "while": TokenType.WHILE,
    "loop": TokenType.LOOP,
    "return": TokenType.RETURN,
    "break": TokenType.BREAK,
    "continue": TokenType.CONTINUE,
    "guard": TokenType.GUARD,
    "struct": TokenType.STRUCT,
    "enum": TokenType.ENUM,
    "trait": TokenType.TRAIT,
    "impl": TokenType.IMPL,
    "use": TokenType.USE,
    "pub": TokenType.PUB,
    "pure": TokenType.PURE,
    "type": TokenType.TYPE,
    "const": TokenType.CONST,
    "and": TokenType.AND,
    "or": TokenType.OR,
    "not": TokenType.NOT,
    "true": TokenType.TRUE,
    "false": TokenType.FALSE,
    "None": TokenType.NONE,
    "Some": TokenType.SOME,
    "Ok": TokenType.OK,
    "Err": TokenType.ERR,
    "as": TokenType.AS,
    "in": TokenType.IN,
    "self": TokenType.SELF,
    "spawn": TokenType.SPAWN,
    "scope": TokenType.SCOPE,
    "panic": TokenType.PANIC,
}
