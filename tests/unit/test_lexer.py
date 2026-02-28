"""Comprehensive test suite for the Zyra lexer.

Covers: all token types, keywords, identifiers, literals, operators,
delimiters, comments, string interpolation, raw strings, character literals,
error cases, position tracking, and integration with example programs.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from zyra.src.lexer import Lexer
from zyra.src.error_handler import LexError
from zyra.src.token_types import Token, TokenType


# ── Helpers ────────────────────────────────────────────────────────

def lex(source: str) -> list[Token]:
    """Lex source and return tokens (including EOF)."""
    return Lexer(source, "<test>").tokenize()


def lex_types(source: str) -> list[TokenType]:
    """Lex source and return just the token types (excluding EOF)."""
    tokens = lex(source)
    return [t.type for t in tokens if t.type != TokenType.EOF]


def lex_values(source: str) -> list[str]:
    """Lex source and return just the token values (excluding EOF)."""
    tokens = lex(source)
    return [t.value for t in tokens if t.type != TokenType.EOF]


def lex_errors(source: str) -> list[str]:
    """Lex source collecting errors and return their codes."""
    _, errors = Lexer(source, "<test>").tokenize_collecting_errors()
    return [e.code for e in errors]


# ══════════════════════════════════════════════════════════════════
# KEYWORDS
# ══════════════════════════════════════════════════════════════════

class TestKeywords:
    """Test that all keywords tokenize to correct types."""

    @pytest.mark.parametrize("keyword,expected", [
        ("fn", TokenType.FN),
        ("let", TokenType.LET),
        ("mut", TokenType.MUT),
        ("if", TokenType.IF),
        ("else", TokenType.ELSE),
        ("match", TokenType.MATCH),
        ("for", TokenType.FOR),
        ("while", TokenType.WHILE),
        ("loop", TokenType.LOOP),
        ("return", TokenType.RETURN),
        ("break", TokenType.BREAK),
        ("continue", TokenType.CONTINUE),
        ("guard", TokenType.GUARD),
        ("struct", TokenType.STRUCT),
        ("enum", TokenType.ENUM),
        ("trait", TokenType.TRAIT),
        ("impl", TokenType.IMPL),
        ("use", TokenType.USE),
        ("pub", TokenType.PUB),
        ("pure", TokenType.PURE),
        ("type", TokenType.TYPE),
        ("const", TokenType.CONST),
        ("and", TokenType.AND),
        ("or", TokenType.OR),
        ("not", TokenType.NOT),
        ("true", TokenType.TRUE),
        ("false", TokenType.FALSE),
        ("None", TokenType.NONE),
        ("Some", TokenType.SOME),
        ("Ok", TokenType.OK),
        ("Err", TokenType.ERR),
        ("as", TokenType.AS),
        ("in", TokenType.IN),
        ("self", TokenType.SELF),
        ("spawn", TokenType.SPAWN),
        ("scope", TokenType.SCOPE),
        ("panic", TokenType.PANIC),
    ])
    def test_keyword(self, keyword: str, expected: TokenType) -> None:
        """Each keyword produces its specific token type."""
        assert lex_types(keyword) == [expected]


# ══════════════════════════════════════════════════════════════════
# IDENTIFIERS
# ══════════════════════════════════════════════════════════════════

class TestIdentifiers:
    """Test identifier tokenization."""

    @pytest.mark.parametrize("ident", [
        "x", "my_var", "_temp", "item2", "camelCase", "PascalCase",
        "x1y2z3", "_", "__double", "a_b_c",
    ])
    def test_identifier(self, ident: str) -> None:
        """Various identifiers produce IDENTIFIER tokens."""
        assert lex_types(ident) == [TokenType.IDENTIFIER]
        assert lex_values(ident) == [ident]

    def test_keyword_prefix_is_identifier(self) -> None:
        """An identifier that starts with a keyword but is longer is IDENTIFIER."""
        assert lex_types("format") == [TokenType.IDENTIFIER]
        assert lex_types("letter") == [TokenType.IDENTIFIER]
        assert lex_types("matching") == [TokenType.IDENTIFIER]


# ══════════════════════════════════════════════════════════════════
# INT LITERALS
# ══════════════════════════════════════════════════════════════════

class TestIntLiterals:
    """Test integer literal tokenization."""

    @pytest.mark.parametrize("source,expected_value", [
        ("0", "0"),
        ("42", "42"),
        ("1000000", "1000000"),
        ("1_000_000", "1000000"),
        ("1_2_3", "123"),
    ])
    def test_int_literal(self, source: str, expected_value: str) -> None:
        """Integer literals tokenize with underscores stripped."""
        tokens = lex(source)
        assert tokens[0].type == TokenType.INT_LIT
        assert tokens[0].value == expected_value


# ══════════════════════════════════════════════════════════════════
# FLOAT LITERALS
# ══════════════════════════════════════════════════════════════════

class TestFloatLiterals:
    """Test float literal tokenization."""

    @pytest.mark.parametrize("source,expected_value", [
        ("3.14", "3.14"),
        ("0.5", "0.5"),
        ("1_000.0", "1000.0"),
        ("1.000_001", "1.000001"),
    ])
    def test_float_literal(self, source: str, expected_value: str) -> None:
        """Float literals tokenize correctly."""
        tokens = lex(source)
        assert tokens[0].type == TokenType.FLOAT_LIT
        assert tokens[0].value == expected_value

    def test_dot_not_float_when_range(self) -> None:
        """5.. should be INT_LIT then DOUBLE_DOT, not a float."""
        types = lex_types("5..10")
        assert types == [TokenType.INT_LIT, TokenType.DOUBLE_DOT, TokenType.INT_LIT]

    def test_dot_not_float_when_method(self) -> None:
        """5.method should be INT_LIT DOT IDENTIFIER."""
        types = lex_types("5.method")
        assert types == [TokenType.INT_LIT, TokenType.DOT, TokenType.IDENTIFIER]


# ══════════════════════════════════════════════════════════════════
# STRING LITERALS
# ══════════════════════════════════════════════════════════════════

class TestStringLiterals:
    """Test string literal tokenization."""

    def test_simple_string(self) -> None:
        """Simple string with no interpolation."""
        tokens = lex('"hello"')
        assert tokens[0].type == TokenType.STRING_LIT
        assert tokens[0].value == "hello"

    def test_empty_string(self) -> None:
        """Empty string."""
        tokens = lex('""')
        assert tokens[0].type == TokenType.STRING_LIT
        assert tokens[0].value == ""

    def test_string_with_escapes(self) -> None:
        """String with escape sequences."""
        tokens = lex(r'"line\nbreak"')
        assert tokens[0].type == TokenType.STRING_LIT
        assert tokens[0].value == "line\nbreak"

    def test_string_with_tab_escape(self) -> None:
        """String with tab escape."""
        tokens = lex(r'"col\tcol"')
        assert tokens[0].value == "col\tcol"

    def test_string_with_escaped_quote(self) -> None:
        """String with escaped double quote."""
        tokens = lex(r'"say \"hi\""')
        assert tokens[0].value == 'say "hi"'

    def test_string_with_escaped_backslash(self) -> None:
        """String with escaped backslash."""
        tokens = lex(r'"path\\file"')
        assert tokens[0].value == "path\\file"

    def test_string_with_escaped_brace(self) -> None:
        """Escaped brace in string prevents interpolation."""
        tokens = lex(r'"not \{interp}"')
        assert tokens[0].type == TokenType.STRING_LIT
        assert tokens[0].value == "not {interp}"

    def test_multiline_string(self) -> None:
        """Multiline string preserves newlines."""
        tokens = lex('"line1\nline2"')
        assert tokens[0].type == TokenType.STRING_LIT
        assert tokens[0].value == "line1\nline2"

    def test_unterminated_string(self) -> None:
        """Unterminated string raises LexError."""
        with pytest.raises(LexError):
            lex('"hello')


# ══════════════════════════════════════════════════════════════════
# STRING INTERPOLATION
# ══════════════════════════════════════════════════════════════════

class TestStringInterpolation:
    """Test string interpolation tokenization."""

    def test_simple_interpolation(self) -> None:
        """String with one interpolation."""
        types = lex_types('"hello {name}"')
        assert types == [
            TokenType.STRING_START,
            TokenType.INTERP_START,
            TokenType.IDENTIFIER,
            TokenType.INTERP_END,
            TokenType.STRING_END,
        ]

    def test_interpolation_values(self) -> None:
        """Check values in interpolated string."""
        tokens_list = lex('"hello {name}!"')
        values = [(t.type, t.value) for t in tokens_list if t.type != TokenType.EOF]
        assert values[0] == (TokenType.STRING_START, "hello ")
        assert values[1] == (TokenType.INTERP_START, "{")
        assert values[2] == (TokenType.IDENTIFIER, "name")
        assert values[3] == (TokenType.INTERP_END, "}")
        assert values[4] == (TokenType.STRING_END, "!")

    def test_multiple_interpolations(self) -> None:
        """String with multiple interpolations."""
        types = lex_types('"{a} and {b}"')
        assert types == [
            TokenType.STRING_START,
            TokenType.INTERP_START,
            TokenType.IDENTIFIER,
            TokenType.INTERP_END,
            TokenType.STRING_PART,
            TokenType.INTERP_START,
            TokenType.IDENTIFIER,
            TokenType.INTERP_END,
            TokenType.STRING_END,
        ]

    def test_interpolation_with_expression(self) -> None:
        """Interpolation containing an expression."""
        types = lex_types('"{x + 1}"')
        assert types == [
            TokenType.STRING_START,
            TokenType.INTERP_START,
            TokenType.IDENTIFIER,
            TokenType.PLUS,
            TokenType.INT_LIT,
            TokenType.INTERP_END,
            TokenType.STRING_END,
        ]

    def test_interpolation_at_start(self) -> None:
        """Interpolation at the very start of the string."""
        types = lex_types('"{x} world"')
        assert types == [
            TokenType.STRING_START,
            TokenType.INTERP_START,
            TokenType.IDENTIFIER,
            TokenType.INTERP_END,
            TokenType.STRING_END,
        ]
        # The STRING_START should have empty value
        tokens = lex('"{x} world"')
        assert tokens[0].value == ""

    def test_interpolation_at_end(self) -> None:
        """Interpolation at the very end of the string."""
        types = lex_types('"hello {x}"')
        assert types == [
            TokenType.STRING_START,
            TokenType.INTERP_START,
            TokenType.IDENTIFIER,
            TokenType.INTERP_END,
            TokenType.STRING_END,
        ]


# ══════════════════════════════════════════════════════════════════
# RAW STRINGS
# ══════════════════════════════════════════════════════════════════

class TestRawStrings:
    """Test raw string tokenization."""

    def test_raw_string_no_escapes(self) -> None:
        """Raw strings do not process escape sequences."""
        tokens = lex(r'r"C:\Users\path"')
        assert tokens[0].type == TokenType.STRING_LIT
        assert tokens[0].value == r"C:\Users\path"

    def test_raw_string_no_interpolation(self) -> None:
        """Raw strings do not process interpolation."""
        tokens = lex(r'r"no {interp} here"')
        assert tokens[0].type == TokenType.STRING_LIT
        assert tokens[0].value == "no {interp} here"

    def test_raw_string_regex(self) -> None:
        """Raw string with regex pattern."""
        tokens = lex(r'r"\d+\.\d+"')
        assert tokens[0].value == r"\d+\.\d+"


# ══════════════════════════════════════════════════════════════════
# CHAR LITERALS
# ══════════════════════════════════════════════════════════════════

class TestCharLiterals:
    """Test character literal tokenization."""

    def test_simple_char(self) -> None:
        """Simple character literal."""
        tokens = lex("'a'")
        assert tokens[0].type == TokenType.CHAR_LIT
        assert tokens[0].value == "a"

    def test_escape_char(self) -> None:
        """Escaped character literal."""
        tokens = lex(r"'\n'")
        assert tokens[0].type == TokenType.CHAR_LIT
        assert tokens[0].value == "\n"

    def test_escaped_backslash_char(self) -> None:
        """Escaped backslash in char literal."""
        tokens = lex("'\\\\'")
        assert tokens[0].type == TokenType.CHAR_LIT
        assert tokens[0].value == "\\"

    def test_empty_char_error(self) -> None:
        """Empty char literal is an error."""
        with pytest.raises(LexError):
            lex("''")

    def test_unterminated_char_error(self) -> None:
        """Unterminated char literal is an error."""
        with pytest.raises(LexError):
            lex("'a")


# ══════════════════════════════════════════════════════════════════
# ALL OPERATORS
# ══════════════════════════════════════════════════════════════════

class TestOperators:
    """Test all operator tokenization."""

    @pytest.mark.parametrize("source,expected", [
        # Arithmetic
        ("+", TokenType.PLUS),
        ("-", TokenType.MINUS),
        ("*", TokenType.STAR),
        ("/", TokenType.SLASH),
        ("//", TokenType.DOUBLE_SLASH),
        ("%", TokenType.PERCENT),
        ("**", TokenType.DOUBLE_STAR),
        # Comparison
        ("==", TokenType.EQ),
        ("!=", TokenType.NEQ),
        ("<", TokenType.LT),
        (">", TokenType.GT),
        ("<=", TokenType.LTE),
        (">=", TokenType.GTE),
        # Bitwise
        ("&", TokenType.AMP),
        ("|", TokenType.PIPE_SINGLE),
        ("^", TokenType.CARET),
        ("~", TokenType.TILDE),
        ("<<", TokenType.SHL),
        (">>", TokenType.SHR),
        # Pipe and compose
        ("|>", TokenType.PIPE_ARROW),
        # Optional/error
        ("?.", TokenType.QUESTION_DOT),
        ("??", TokenType.DOUBLE_QUESTION),
        ("!", TokenType.BANG),
        # Dot and range
        (".", TokenType.DOT),
        ("..", TokenType.DOUBLE_DOT),
        ("..=", TokenType.DOUBLE_DOT_EQ),
        # Arrows
        ("->", TokenType.ARROW),
        ("=>", TokenType.FAT_ARROW),
        # Assignment
        ("=", TokenType.ASSIGN),
        ("+=", TokenType.PLUS_EQ),
        ("-=", TokenType.MINUS_EQ),
        ("*=", TokenType.STAR_EQ),
        ("/=", TokenType.SLASH_EQ),
        ("//=", TokenType.DOUBLE_SLASH_EQ),
        ("%=", TokenType.PERCENT_EQ),
        ("**=", TokenType.DOUBLE_STAR_EQ),
    ])
    def test_operator(self, source: str, expected: TokenType) -> None:
        """Each operator produces its correct token type."""
        assert lex_types(source) == [expected]


# ══════════════════════════════════════════════════════════════════
# DELIMITERS
# ══════════════════════════════════════════════════════════════════

class TestDelimiters:
    """Test delimiter tokenization."""

    @pytest.mark.parametrize("source,expected", [
        ("(", TokenType.LPAREN),
        (")", TokenType.RPAREN),
        ("{", TokenType.LBRACE),
        ("}", TokenType.RBRACE),
        ("[", TokenType.LBRACKET),
        ("]", TokenType.RBRACKET),
        (",", TokenType.COMMA),
        (":", TokenType.COLON),
    ])
    def test_delimiter(self, source: str, expected: TokenType) -> None:
        """Each delimiter produces its correct token type."""
        assert lex_types(source) == [expected]


# ══════════════════════════════════════════════════════════════════
# COMMENTS
# ══════════════════════════════════════════════════════════════════

class TestComments:
    """Test comment handling."""

    def test_single_line_comment_stripped(self) -> None:
        """Single-line comments are stripped from output."""
        types = lex_types("-- this is a comment\n42")
        assert types == [TokenType.INT_LIT]

    def test_doc_comment_stripped(self) -> None:
        """Doc comments (---) are also stripped (they start with --)."""
        types = lex_types("--- doc comment\n42")
        assert types == [TokenType.INT_LIT]

    def test_block_comment_stripped(self) -> None:
        """Block comments are stripped."""
        types = lex_types("{- block comment -} 42")
        assert types == [TokenType.INT_LIT]

    def test_nested_block_comment(self) -> None:
        """Nested block comments are handled correctly."""
        types = lex_types("{- outer {- inner -} still outer -} 42")
        assert types == [TokenType.INT_LIT]

    def test_unterminated_block_comment(self) -> None:
        """Unterminated block comment raises error."""
        with pytest.raises(LexError):
            lex("{- not closed")

    def test_comment_preserves_code_after(self) -> None:
        """Code after a comment on the next line is preserved."""
        types = lex_types("-- comment\nlet x = 5")
        assert types == [TokenType.LET, TokenType.IDENTIFIER, TokenType.ASSIGN, TokenType.INT_LIT]


# ══════════════════════════════════════════════════════════════════
# ERROR CASES
# ══════════════════════════════════════════════════════════════════

class TestErrors:
    """Test error handling in the lexer."""

    def test_invalid_character(self) -> None:
        """Invalid character produces E001."""
        codes = lex_errors("@")
        assert "E001" in codes

    def test_invalid_dollar(self) -> None:
        """Dollar sign is not valid."""
        codes = lex_errors("$")
        assert "E001" in codes

    def test_unterminated_string_code(self) -> None:
        """Unterminated string produces E002."""
        codes = lex_errors('"hello')
        assert "E002" in codes

    def test_unterminated_block_comment_code(self) -> None:
        """Unterminated block comment produces E003."""
        codes = lex_errors("{- not closed")
        assert "E003" in codes

    def test_empty_char_code(self) -> None:
        """Empty char literal produces E005."""
        codes = lex_errors("''")
        assert "E005" in codes

    def test_invalid_escape_code(self) -> None:
        """Invalid escape sequence produces E006."""
        codes = lex_errors('"\\q"')
        assert "E006" in codes

    def test_bare_question_mark(self) -> None:
        """Bare ? is not valid (must be ?. or ??)."""
        codes = lex_errors("? ")
        assert "E001" in codes


# ══════════════════════════════════════════════════════════════════
# POSITION TRACKING
# ══════════════════════════════════════════════════════════════════

class TestPositionTracking:
    """Test that tokens have correct line/column positions."""

    def test_first_token_position(self) -> None:
        """First token starts at line 1, column 1."""
        tokens = lex("hello")
        assert tokens[0].line == 1
        assert tokens[0].column == 1

    def test_token_after_space(self) -> None:
        """Token after spaces has correct column."""
        tokens = lex("   hello")
        assert tokens[0].line == 1
        assert tokens[0].column == 4

    def test_token_on_second_line(self) -> None:
        """Token on second line has line=2."""
        tokens = lex("\nhello")
        assert tokens[0].line == 2
        assert tokens[0].column == 1

    def test_multichar_token_end_column(self) -> None:
        """Multi-character token has correct end_column."""
        tokens = lex("hello")
        assert tokens[0].column == 1
        assert tokens[0].end_column == 6  # exclusive: past 'o'

    def test_multiple_tokens_positions(self) -> None:
        """Multiple tokens on one line have correct positions."""
        tokens = lex("let x = 5")
        # let: col 1-4, x: col 5-6, =: col 7-8, 5: col 9-10
        assert tokens[0].column == 1  # let
        assert tokens[1].column == 5  # x
        assert tokens[2].column == 7  # =
        assert tokens[3].column == 9  # 5

    def test_operator_position(self) -> None:
        """Multi-character operator has correct span."""
        tokens = lex("|>")
        assert tokens[0].column == 1
        assert tokens[0].end_column == 3

    def test_eof_position(self) -> None:
        """EOF token is at the end of source."""
        tokens = lex("x")
        eof = tokens[-1]
        assert eof.type == TokenType.EOF


# ══════════════════════════════════════════════════════════════════
# COMPLEX EXPRESSIONS
# ══════════════════════════════════════════════════════════════════

class TestComplexExpressions:
    """Test tokenization of complex multi-token expressions."""

    def test_function_definition(self) -> None:
        """Function definition tokens."""
        types = lex_types("fn add(a: int, b: int) -> int { a + b }")
        assert types == [
            TokenType.FN, TokenType.IDENTIFIER, TokenType.LPAREN,
            TokenType.IDENTIFIER, TokenType.COLON, TokenType.IDENTIFIER, TokenType.COMMA,
            TokenType.IDENTIFIER, TokenType.COLON, TokenType.IDENTIFIER, TokenType.RPAREN,
            TokenType.ARROW, TokenType.IDENTIFIER,
            TokenType.LBRACE, TokenType.IDENTIFIER, TokenType.PLUS, TokenType.IDENTIFIER, TokenType.RBRACE,
        ]

    def test_let_binding(self) -> None:
        """Let binding tokens."""
        types = lex_types("let mut x: int = 42")
        assert types == [
            TokenType.LET, TokenType.MUT, TokenType.IDENTIFIER,
            TokenType.COLON, TokenType.IDENTIFIER, TokenType.ASSIGN, TokenType.INT_LIT,
        ]

    def test_pipe_chain(self) -> None:
        """Pipe chain tokens."""
        types = lex_types("x |> f |> g")
        assert types == [
            TokenType.IDENTIFIER, TokenType.PIPE_ARROW, TokenType.IDENTIFIER,
            TokenType.PIPE_ARROW, TokenType.IDENTIFIER,
        ]

    def test_match_expression(self) -> None:
        """Match expression tokens."""
        types = lex_types("match x { 0 => 1 _ => 2 }")
        assert types == [
            TokenType.MATCH, TokenType.IDENTIFIER, TokenType.LBRACE,
            TokenType.INT_LIT, TokenType.FAT_ARROW, TokenType.INT_LIT,
            TokenType.IDENTIFIER, TokenType.FAT_ARROW, TokenType.INT_LIT,
            TokenType.RBRACE,
        ]

    def test_range_expression(self) -> None:
        """Range expressions."""
        types = lex_types("0..10")
        assert types == [TokenType.INT_LIT, TokenType.DOUBLE_DOT, TokenType.INT_LIT]

    def test_inclusive_range(self) -> None:
        """Inclusive range."""
        types = lex_types("0..=10")
        assert types == [TokenType.INT_LIT, TokenType.DOUBLE_DOT_EQ, TokenType.INT_LIT]

    def test_error_propagation(self) -> None:
        """Error propagation operator."""
        types = lex_types("result!")
        assert types == [TokenType.IDENTIFIER, TokenType.BANG]

    def test_optional_chaining(self) -> None:
        """Optional chaining."""
        types = lex_types("x?.field")
        assert types == [
            TokenType.IDENTIFIER, TokenType.QUESTION_DOT, TokenType.IDENTIFIER,
        ]

    def test_null_coalescing(self) -> None:
        """Null coalescing."""
        types = lex_types("x ?? 0")
        assert types == [
            TokenType.IDENTIFIER, TokenType.DOUBLE_QUESTION, TokenType.INT_LIT,
        ]

    def test_generic_type(self) -> None:
        """Generic type syntax."""
        types = lex_types("Stack[int]")
        assert types == [
            TokenType.IDENTIFIER, TokenType.LBRACKET,
            TokenType.IDENTIFIER, TokenType.RBRACKET,
        ]

    def test_result_type(self) -> None:
        """Result type in annotation."""
        types = lex_types("Result[int, str]")
        assert types == [
            TokenType.IDENTIFIER, TokenType.LBRACKET,
            TokenType.IDENTIFIER, TokenType.COMMA, TokenType.IDENTIFIER,
            TokenType.RBRACKET,
        ]

    def test_struct_definition(self) -> None:
        """Struct definition tokens."""
        src = "pub struct Point { x: float y: float }"
        types = lex_types(src)
        assert types == [
            TokenType.PUB, TokenType.STRUCT, TokenType.IDENTIFIER, TokenType.LBRACE,
            TokenType.IDENTIFIER, TokenType.COLON, TokenType.IDENTIFIER,
            TokenType.IDENTIFIER, TokenType.COLON, TokenType.IDENTIFIER,
            TokenType.RBRACE,
        ]

    def test_lambda(self) -> None:
        """Lambda expression tokens."""
        types = lex_types("|x: int| x * 2")
        assert types == [
            TokenType.PIPE_SINGLE, TokenType.IDENTIFIER, TokenType.COLON,
            TokenType.IDENTIFIER, TokenType.PIPE_SINGLE,
            TokenType.IDENTIFIER, TokenType.STAR, TokenType.INT_LIT,
        ]

    def test_use_import(self) -> None:
        """Use import tokens."""
        types = lex_types("use math_utils.{add, sub as subtract}")
        assert types == [
            TokenType.USE, TokenType.IDENTIFIER, TokenType.DOT,
            TokenType.LBRACE, TokenType.IDENTIFIER, TokenType.COMMA,
            TokenType.IDENTIFIER, TokenType.AS, TokenType.IDENTIFIER, TokenType.RBRACE,
        ]


# ══════════════════════════════════════════════════════════════════
# INTEGRATION: EXAMPLE PROGRAMS
# ══════════════════════════════════════════════════════════════════

class TestExamplePrograms:
    """Test that all 5 example programs tokenize without error."""

    EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"

    def _lex_file(self, path: Path) -> list[Token]:
        """Read and tokenize a file."""
        source = path.read_text(encoding="utf-8")
        return Lexer(source, str(path)).tokenize()

    def test_01_hello_world(self) -> None:
        """Example 01 tokenizes successfully."""
        tokens = self._lex_file(self.EXAMPLES_DIR / "01_hello_world.zy")
        assert tokens[-1].type == TokenType.EOF
        assert len(tokens) > 10  # sanity check

    def test_02_fibonacci(self) -> None:
        """Example 02 tokenizes successfully."""
        tokens = self._lex_file(self.EXAMPLES_DIR / "02_fibonacci.zy")
        assert tokens[-1].type == TokenType.EOF
        assert len(tokens) > 10

    def test_03_generics_stack(self) -> None:
        """Example 03 tokenizes successfully."""
        tokens = self._lex_file(self.EXAMPLES_DIR / "03_generics_stack.zy")
        assert tokens[-1].type == TokenType.EOF
        assert len(tokens) > 10

    def test_04_error_handling(self) -> None:
        """Example 04 tokenizes successfully."""
        tokens = self._lex_file(self.EXAMPLES_DIR / "04_error_handling.zy")
        assert tokens[-1].type == TokenType.EOF
        assert len(tokens) > 10

    def test_05_modules_math_utils(self) -> None:
        """Example 05 math_utils module tokenizes successfully."""
        tokens = self._lex_file(self.EXAMPLES_DIR / "05_modules" / "math_utils.zy")
        assert tokens[-1].type == TokenType.EOF
        assert len(tokens) > 10

    def test_05_modules_main(self) -> None:
        """Example 05 main module tokenizes successfully."""
        tokens = self._lex_file(self.EXAMPLES_DIR / "05_modules" / "main.zy")
        assert tokens[-1].type == TokenType.EOF
        assert len(tokens) > 10


# ══════════════════════════════════════════════════════════════════
# ERROR FORMATTING
# ══════════════════════════════════════════════════════════════════

class TestErrorFormatting:
    """Test that LexErrors contain proper diagnostic info."""

    def test_error_has_location(self) -> None:
        """Lex errors include source location."""
        _, errors = Lexer("@", "<test>").tokenize_collecting_errors()
        assert len(errors) > 0
        assert errors[0].location.line == 1
        assert errors[0].location.column == 1

    def test_error_has_hint(self) -> None:
        """Lex errors include a hint."""
        _, errors = Lexer("@", "<test>").tokenize_collecting_errors()
        assert errors[0].hint != ""

    def test_error_has_source_line(self) -> None:
        """Lex errors include the source line."""
        _, errors = Lexer("let x = @", "<test>").tokenize_collecting_errors()
        assert "@" in errors[0].source_line
