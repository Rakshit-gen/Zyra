"""Lexer for the Zyra programming language.

Converts source text (UTF-8 string) into a stream of tokens with precise
source positions. Handles all Zyra constructs: keywords, identifiers,
number literals, string literals with interpolation, raw strings, character
literals, all operators, delimiters, and comments.
"""

from __future__ import annotations

from zyra.src.token_types import Token, TokenType, KEYWORDS
from zyra.src.error_handler import (
    ErrorCategory,
    ErrorCollector,
    LexError,
    SourceLocation,
    ZyraError,
)


class Lexer:
    """Tokenizer for Zyra source code.

    Converts a source string into a list of Token objects. Each token
    carries its type, raw value, and precise source location.

    Usage:
        lexer = Lexer(source, "file.zy")
        tokens = lexer.tokenize()
    """

    def __init__(self, source: str, file_path: str = "<stdin>") -> None:
        """Initialize the lexer with source code and file path.

        Args:
            source: The full source code string to tokenize.
            file_path: Path to the source file (for error reporting).
        """
        self._source = source
        self._file = file_path
        self._pos = 0          # current index in source
        self._line = 1         # current line (1-based)
        self._column = 1       # current column (1-based)
        self._tokens: list[Token] = []
        self._errors = ErrorCollector()
        # Track interpolation nesting depth for string handling
        self._interp_brace_depth: list[int] = []

    @property
    def errors(self) -> list[ZyraError]:
        """Return collected lex errors."""
        return self._errors.errors

    @property
    def has_errors(self) -> bool:
        """Return True if any lex errors occurred."""
        return self._errors.has_errors

    def tokenize(self) -> list[Token]:
        """Tokenize the entire source string.

        Returns:
            A list of tokens ending with an EOF token.

        Raises:
            LexError: If errors were collected during tokenization.
        """
        while not self._at_end():
            self._skip_whitespace_and_comments()
            if self._at_end():
                break
            try:
                self._scan_token()
            except LexError as e:
                self._errors.add(e.error)
                if self._errors.is_full():
                    break
                # Error-raising code already advanced past the problematic
                # character(s). No additional advance needed here.

        # Append EOF
        self._tokens.append(Token(
            type=TokenType.EOF,
            value="",
            file=self._file,
            line=self._line,
            column=self._column,
            end_line=self._line,
            end_column=self._column,
        ))

        if self._errors.has_errors:
            raise LexError(self._errors.errors[0])

        return self._tokens

    def tokenize_collecting_errors(self) -> tuple[list[Token], list[ZyraError]]:
        """Tokenize, returning both tokens and errors without raising.

        Returns:
            A tuple of (tokens, errors). Tokens may be partial if errors occurred.
        """
        while not self._at_end():
            try:
                self._skip_whitespace_and_comments()
                if self._at_end():
                    break
                self._scan_token()
            except LexError as e:
                self._errors.add(e.error)
                if self._errors.is_full():
                    break

        self._tokens.append(Token(
            type=TokenType.EOF,
            value="",
            file=self._file,
            line=self._line,
            column=self._column,
            end_line=self._line,
            end_column=self._column,
        ))

        return self._tokens, self._errors.errors

    # ── Scanning dispatch ──────────────────────────────────────────

    def _scan_token(self) -> None:
        """Scan the next token starting at current position."""
        ch = self._peek()

        # Check if we are inside string interpolation and hit closing }
        if ch == "}" and self._interp_brace_depth:
            if self._interp_brace_depth[-1] == 0:
                # This } closes the interpolation
                start_line, start_col = self._line, self._column
                self._advance()  # consume }
                self._tokens.append(self._make_token(
                    TokenType.INTERP_END, "}",
                    start_line, start_col,
                    self._line, self._column,
                ))
                self._interp_brace_depth.pop()
                # Continue scanning the rest of the string
                self._scan_string_continuation()
                return
            else:
                # Nested brace inside interpolation — decrement depth
                self._interp_brace_depth[-1] -= 1

        # Check if we're inside interpolation and encounter {
        if ch == "{" and self._interp_brace_depth:
            self._interp_brace_depth[-1] += 1

        if ch == '"':
            self._scan_string()
        elif ch == 'r' and self._peek_next() == '"':
            self._scan_raw_string()
        elif ch == "'":
            self._scan_char()
        elif ch.isdigit():
            self._scan_number()
        elif ch.isalpha() or ch == '_':
            self._scan_identifier_or_keyword()
        else:
            self._scan_operator_or_delimiter()

    # ── Strings ────────────────────────────────────────────────────

    def _scan_string(self) -> None:
        """Scan a double-quoted string, handling interpolation.

        Strings may contain {expr} interpolations. When an interpolation is
        found, the string is split into STRING_START, INTERP_START, ...,
        INTERP_END, STRING_PART/STRING_END tokens.
        """
        start_line = self._line
        start_col = self._column
        self._advance()  # consume opening "

        value_chars: list[str] = []
        has_interpolation = False

        while not self._at_end():
            ch = self._peek()

            if ch == '"':
                # End of string
                self._advance()  # consume closing "
                if has_interpolation:
                    # Emit STRING_END
                    self._tokens.append(self._make_token(
                        TokenType.STRING_END, "".join(value_chars),
                        start_line, start_col,
                        self._line, self._column,
                    ))
                else:
                    # No interpolation — emit plain STRING_LIT
                    self._tokens.append(self._make_token(
                        TokenType.STRING_LIT, "".join(value_chars),
                        start_line, start_col,
                        self._line, self._column,
                    ))
                return

            if ch == '{':
                # Start interpolation
                has_interpolation = True
                # Emit the string part before this interpolation
                if not self._tokens or self._tokens[-1].type not in (
                    TokenType.INTERP_END,
                ):
                    # First interpolation — emit STRING_START
                    self._tokens.append(self._make_token(
                        TokenType.STRING_START, "".join(value_chars),
                        start_line, start_col,
                        self._line, self._column,
                    ))
                else:
                    # Subsequent interpolation — emit STRING_PART
                    self._tokens.append(self._make_token(
                        TokenType.STRING_PART, "".join(value_chars),
                        start_line, start_col,
                        self._line, self._column,
                    ))

                # Emit INTERP_START
                interp_line, interp_col = self._line, self._column
                self._advance()  # consume {
                self._tokens.append(self._make_token(
                    TokenType.INTERP_START, "{",
                    interp_line, interp_col,
                    self._line, self._column,
                ))

                # Push interpolation brace depth tracker
                self._interp_brace_depth.append(0)
                return  # Return to main scan loop to lex the expression

            if ch == '\\':
                # Escape sequence
                escaped = self._scan_escape_sequence()
                value_chars.append(escaped)
                continue

            if ch == '\n':
                # Multiline string
                value_chars.append(ch)
                self._advance()
                continue

            value_chars.append(ch)
            self._advance()

        # Unterminated string
        self._raise_error(
            "E002", "string literal is not closed",
            start_line, start_col, self._line, self._column,
            'add a closing `"` to terminate the string',
        )

    def _scan_string_continuation(self) -> None:
        """Continue scanning a string after an interpolation closes.

        Called after INTERP_END is emitted — picks up the string from
        the current position until the next { or closing ".
        """
        start_line = self._line
        start_col = self._column
        value_chars: list[str] = []

        while not self._at_end():
            ch = self._peek()

            if ch == '"':
                # End of string
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.STRING_END, "".join(value_chars),
                    start_line, start_col,
                    self._line, self._column,
                ))
                return

            if ch == '{':
                # Another interpolation
                self._tokens.append(self._make_token(
                    TokenType.STRING_PART, "".join(value_chars),
                    start_line, start_col,
                    self._line, self._column,
                ))

                interp_line, interp_col = self._line, self._column
                self._advance()  # consume {
                self._tokens.append(self._make_token(
                    TokenType.INTERP_START, "{",
                    interp_line, interp_col,
                    self._line, self._column,
                ))

                self._interp_brace_depth.append(0)
                return  # Back to main scan loop

            if ch == '\\':
                escaped = self._scan_escape_sequence()
                value_chars.append(escaped)
                continue

            if ch == '\n':
                value_chars.append(ch)
                self._advance()
                continue

            value_chars.append(ch)
            self._advance()

        self._raise_error(
            "E002", "string literal is not closed",
            start_line, start_col, self._line, self._column,
            'add a closing `"` to terminate the string',
        )

    def _scan_raw_string(self) -> None:
        """Scan a raw string r"..." with no escape processing."""
        start_line = self._line
        start_col = self._column
        self._advance()  # consume 'r'
        self._advance()  # consume '"'

        value_chars: list[str] = []

        while not self._at_end():
            ch = self._peek()
            if ch == '"':
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.STRING_LIT, "".join(value_chars),
                    start_line, start_col,
                    self._line, self._column,
                ))
                return
            if ch == '\n':
                value_chars.append(ch)
                self._advance()
                continue
            value_chars.append(ch)
            self._advance()

        self._raise_error(
            "E002", "string literal is not closed",
            start_line, start_col, self._line, self._column,
            'add a closing `"` to terminate the string',
        )

    def _scan_escape_sequence(self) -> str:
        """Scan a backslash escape sequence and return the resolved character.

        Returns:
            The resolved escape character.
        """
        start_line = self._line
        start_col = self._column
        self._advance()  # consume backslash

        if self._at_end():
            self._raise_error(
                "E006", "unexpected end of file after backslash",
                start_line, start_col, self._line, self._column,
                "valid escapes are: \\n \\t \\r \\\\ \\' \\\" \\0 \\{",
            )

        ch = self._peek()
        escape_map: dict[str, str] = {
            'n': '\n',
            't': '\t',
            'r': '\r',
            '\\': '\\',
            "'": "'",
            '"': '"',
            '0': '\0',
            '{': '{',
        }

        if ch in escape_map:
            self._advance()
            return escape_map[ch]

        self._advance()
        self._raise_error(
            "E006", f"unknown escape sequence '\\{ch}'",
            start_line, start_col, self._line, self._column,
            "valid escapes are: \\n \\t \\r \\\\ \\' \\\" \\0 \\{",
        )
        return ""  # unreachable, but satisfies mypy

    # ── Characters ─────────────────────────────────────────────────

    def _scan_char(self) -> None:
        """Scan a character literal 'c'."""
        start_line = self._line
        start_col = self._column
        self._advance()  # consume opening '

        if self._at_end():
            self._raise_error(
                "E008", "character literal is not closed",
                start_line, start_col, self._line, self._column,
                "add a closing `'`",
            )

        ch = self._peek()

        if ch == "'":
            # Empty char literal ''
            self._advance()
            self._raise_error(
                "E005", "character literal is empty",
                start_line, start_col, self._line, self._column,
                "put exactly one character between the quotes: `'a'`",
            )

        # Handle escape in char
        if ch == '\\':
            value = self._scan_escape_sequence()
        else:
            value = ch
            self._advance()

        # Expect closing '
        if self._at_end() or self._peek() != "'":
            self._raise_error(
                "E004", "character literal must contain exactly one character",
                start_line, start_col, self._line, self._column,
                'use `"..."` for strings, `\'c\'` for a single character',
            )

        self._advance()  # consume closing '
        self._tokens.append(self._make_token(
            TokenType.CHAR_LIT, value,
            start_line, start_col,
            self._line, self._column,
        ))

    # ── Numbers ────────────────────────────────────────────────────

    def _scan_number(self) -> None:
        """Scan an integer or float literal, supporting _ separators."""
        start_line = self._line
        start_col = self._column
        chars: list[str] = []
        is_float = False

        # Consume digits and underscores
        while not self._at_end() and (self._peek().isdigit() or self._peek() == '_'):
            ch = self._peek()
            if ch == '_':
                # Underscore separator: must be between digits
                self._advance()
                if self._at_end() or not self._peek().isdigit():
                    self._raise_error(
                        "E007", "malformed number literal",
                        start_line, start_col, self._line, self._column,
                        "underscore `_` must be between digits in a number",
                    )
                continue
            chars.append(ch)
            self._advance()

        # Check for decimal point (but not .. range operator)
        if (not self._at_end() and self._peek() == '.'
                and self._peek_next() != '.' and self._peek_next() != '='):
            # Check it's followed by a digit (not a method call like 5.to_string)
            next_after_dot = self._peek_at(self._pos + 1)
            if next_after_dot is not None and next_after_dot.isdigit():
                is_float = True
                chars.append('.')
                self._advance()  # consume .

                # Consume decimal digits
                while not self._at_end() and (self._peek().isdigit() or self._peek() == '_'):
                    ch = self._peek()
                    if ch == '_':
                        self._advance()
                        continue
                    chars.append(ch)
                    self._advance()

        value_str = "".join(chars)

        if is_float:
            self._tokens.append(self._make_token(
                TokenType.FLOAT_LIT, value_str,
                start_line, start_col,
                self._line, self._column,
            ))
        else:
            self._tokens.append(self._make_token(
                TokenType.INT_LIT, value_str,
                start_line, start_col,
                self._line, self._column,
            ))

    # ── Identifiers and keywords ───────────────────────────────────

    def _scan_identifier_or_keyword(self) -> None:
        """Scan an identifier or keyword."""
        start_line = self._line
        start_col = self._column
        chars: list[str] = []

        while not self._at_end() and (self._peek().isalnum() or self._peek() == '_'):
            chars.append(self._peek())
            self._advance()

        word = "".join(chars)
        token_type = KEYWORDS.get(word, TokenType.IDENTIFIER)

        self._tokens.append(self._make_token(
            token_type, word,
            start_line, start_col,
            self._line, self._column,
        ))

    # ── Operators and delimiters ───────────────────────────────────

    def _scan_operator_or_delimiter(self) -> None:
        """Scan an operator or delimiter token."""
        start_line = self._line
        start_col = self._column
        ch = self._peek()

        # Two-or-three character operators first (longest match)
        if ch == '|':
            if self._peek_next() == '>':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.PIPE_ARROW, "|>",
                    start_line, start_col, self._line, self._column,
                ))
                return
            # Single pipe (bitwise or)
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.PIPE_SINGLE, "|",
                start_line, start_col, self._line, self._column,
            ))
            return

        if ch == '*':
            if self._peek_next() == '*':
                self._advance()
                self._advance()
                if not self._at_end() and self._peek() == '=':
                    self._advance()
                    self._tokens.append(self._make_token(
                        TokenType.DOUBLE_STAR_EQ, "**=",
                        start_line, start_col, self._line, self._column,
                    ))
                    return
                self._tokens.append(self._make_token(
                    TokenType.DOUBLE_STAR, "**",
                    start_line, start_col, self._line, self._column,
                ))
                return
            if self._peek_next() == '=':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.STAR_EQ, "*=",
                    start_line, start_col, self._line, self._column,
                ))
                return
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.STAR, "*",
                start_line, start_col, self._line, self._column,
            ))
            return

        if ch == '/':
            if self._peek_next() == '/':
                self._advance()
                self._advance()
                if not self._at_end() and self._peek() == '=':
                    self._advance()
                    self._tokens.append(self._make_token(
                        TokenType.DOUBLE_SLASH_EQ, "//=",
                        start_line, start_col, self._line, self._column,
                    ))
                    return
                self._tokens.append(self._make_token(
                    TokenType.DOUBLE_SLASH, "//",
                    start_line, start_col, self._line, self._column,
                ))
                return
            if self._peek_next() == '=':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.SLASH_EQ, "/=",
                    start_line, start_col, self._line, self._column,
                ))
                return
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.SLASH, "/",
                start_line, start_col, self._line, self._column,
            ))
            return

        if ch == '+':
            if self._peek_next() == '=':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.PLUS_EQ, "+=",
                    start_line, start_col, self._line, self._column,
                ))
                return
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.PLUS, "+",
                start_line, start_col, self._line, self._column,
            ))
            return

        if ch == '-':
            nxt = self._peek_next()
            if nxt == '>':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.ARROW, "->",
                    start_line, start_col, self._line, self._column,
                ))
                return
            if nxt == '=':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.MINUS_EQ, "-=",
                    start_line, start_col, self._line, self._column,
                ))
                return
            # Note: -- comments are handled in _skip_whitespace_and_comments
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.MINUS, "-",
                start_line, start_col, self._line, self._column,
            ))
            return

        if ch == '%':
            if self._peek_next() == '=':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.PERCENT_EQ, "%=",
                    start_line, start_col, self._line, self._column,
                ))
                return
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.PERCENT, "%",
                start_line, start_col, self._line, self._column,
            ))
            return

        if ch == '=':
            if self._peek_next() == '=':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.EQ, "==",
                    start_line, start_col, self._line, self._column,
                ))
                return
            if self._peek_next() == '>':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.FAT_ARROW, "=>",
                    start_line, start_col, self._line, self._column,
                ))
                return
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.ASSIGN, "=",
                start_line, start_col, self._line, self._column,
            ))
            return

        if ch == '!':
            if self._peek_next() == '=':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.NEQ, "!=",
                    start_line, start_col, self._line, self._column,
                ))
                return
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.BANG, "!",
                start_line, start_col, self._line, self._column,
            ))
            return

        if ch == '<':
            if self._peek_next() == '=':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.LTE, "<=",
                    start_line, start_col, self._line, self._column,
                ))
                return
            if self._peek_next() == '<':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.SHL, "<<",
                    start_line, start_col, self._line, self._column,
                ))
                return
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.LT, "<",
                start_line, start_col, self._line, self._column,
            ))
            return

        if ch == '>':
            if self._peek_next() == '=':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.GTE, ">=",
                    start_line, start_col, self._line, self._column,
                ))
                return
            if self._peek_next() == '>':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.SHR, ">>",
                    start_line, start_col, self._line, self._column,
                ))
                return
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.GT, ">",
                start_line, start_col, self._line, self._column,
            ))
            return

        if ch == '?':
            if self._peek_next() == '.':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.QUESTION_DOT, "?.",
                    start_line, start_col, self._line, self._column,
                ))
                return
            if self._peek_next() == '?':
                self._advance()
                self._advance()
                self._tokens.append(self._make_token(
                    TokenType.DOUBLE_QUESTION, "??",
                    start_line, start_col, self._line, self._column,
                ))
                return
            # Bare ? is not a valid token
            self._advance()
            self._raise_error(
                "E001", "unexpected character '?'",
                start_line, start_col, self._line, self._column,
                "use `?.` for optional chaining or `??` for null coalescing",
            )

        if ch == '.':
            if self._peek_next() == '.':
                self._advance()
                self._advance()
                if not self._at_end() and self._peek() == '=':
                    self._advance()
                    self._tokens.append(self._make_token(
                        TokenType.DOUBLE_DOT_EQ, "..=",
                        start_line, start_col, self._line, self._column,
                    ))
                    return
                self._tokens.append(self._make_token(
                    TokenType.DOUBLE_DOT, "..",
                    start_line, start_col, self._line, self._column,
                ))
                return
            self._advance()
            self._tokens.append(self._make_token(
                TokenType.DOT, ".",
                start_line, start_col, self._line, self._column,
            ))
            return

        # Single-character tokens
        simple_tokens: dict[str, TokenType] = {
            '(': TokenType.LPAREN,
            ')': TokenType.RPAREN,
            '{': TokenType.LBRACE,
            '}': TokenType.RBRACE,
            '[': TokenType.LBRACKET,
            ']': TokenType.RBRACKET,
            ',': TokenType.COMMA,
            ':': TokenType.COLON,
            '&': TokenType.AMP,
            '^': TokenType.CARET,
            '~': TokenType.TILDE,
        }

        if ch in simple_tokens:
            self._advance()
            self._tokens.append(self._make_token(
                simple_tokens[ch], ch,
                start_line, start_col, self._line, self._column,
            ))
            return

        # Unknown character
        self._advance()
        self._raise_error(
            "E001", f"unexpected character '{ch}'",
            start_line, start_col, self._line, self._column,
            "remove this character, or use it inside a string literal",
        )

    # ── Whitespace and comments ────────────────────────────────────

    def _skip_whitespace_and_comments(self) -> None:
        """Skip whitespace, single-line comments (--), and block comments ({- -})."""
        while not self._at_end():
            ch = self._peek()

            # Whitespace
            if ch in (' ', '\t', '\r', '\n'):
                self._advance()
                continue

            # Single-line comment: --
            if ch == '-' and self._peek_next() == '-':
                self._skip_single_line_comment()
                continue

            # Block comment: {- ... -}
            if ch == '{' and self._peek_next() == '-':
                self._skip_block_comment()
                continue

            break

    def _skip_single_line_comment(self) -> None:
        """Skip a single-line comment from -- to end of line."""
        # Consume --
        self._advance()
        self._advance()
        while not self._at_end() and self._peek() != '\n':
            self._advance()

    def _skip_block_comment(self) -> None:
        """Skip a block comment {- ... -}, supporting nesting."""
        start_line = self._line
        start_col = self._column

        # Consume {-
        self._advance()
        self._advance()
        depth = 1

        while not self._at_end() and depth > 0:
            ch = self._peek()
            nxt = self._peek_next()

            if ch == '{' and nxt == '-':
                depth += 1
                self._advance()
                self._advance()
            elif ch == '-' and nxt == '}':
                depth -= 1
                self._advance()
                self._advance()
            else:
                self._advance()

        if depth > 0:
            self._raise_error(
                "E003", "multi-line comment `{-` is not closed",
                start_line, start_col, self._line, self._column,
                "add a closing `-}` — note: comments can be nested",
            )

    # ── Character navigation ───────────────────────────────────────

    def _peek(self) -> str:
        """Return the current character without consuming it.

        Returns:
            The current character, or '\\0' if at end.
        """
        if self._pos >= len(self._source):
            return '\0'
        return self._source[self._pos]

    def _peek_next(self) -> str:
        """Return the next character without consuming it.

        Returns:
            The next character, or '\\0' if at end.
        """
        if self._pos + 1 >= len(self._source):
            return '\0'
        return self._source[self._pos + 1]

    def _peek_at(self, pos: int) -> str | None:
        """Return the character at an arbitrary position.

        Args:
            pos: The position to peek at.

        Returns:
            The character at pos, or None if out of bounds.
        """
        if pos >= len(self._source):
            return None
        return self._source[pos]

    def _advance(self) -> str:
        """Consume the current character and advance position.

        Returns:
            The consumed character.
        """
        ch = self._source[self._pos]
        self._pos += 1
        if ch == '\n':
            self._line += 1
            self._column = 1
        else:
            self._column += 1
        return ch

    def _at_end(self) -> bool:
        """Return True if we've consumed all source characters."""
        return self._pos >= len(self._source)

    # ── Token creation ─────────────────────────────────────────────

    def _make_token(
        self,
        token_type: TokenType,
        value: str,
        start_line: int,
        start_col: int,
        end_line: int,
        end_col: int,
    ) -> Token:
        """Create a Token with the given type, value, and position.

        Args:
            token_type: The token kind.
            value: The raw string value.
            start_line: Starting line (1-based).
            start_col: Starting column (1-based).
            end_line: Ending line (1-based).
            end_col: Ending column (1-based, exclusive).

        Returns:
            A new Token instance.
        """
        return Token(
            type=token_type,
            value=value,
            file=self._file,
            line=start_line,
            column=start_col,
            end_line=end_line,
            end_column=end_col,
        )

    # ── Error reporting ────────────────────────────────────────────

    def _raise_error(
        self,
        code: str,
        message: str,
        start_line: int,
        start_col: int,
        end_line: int,
        end_col: int,
        hint: str,
    ) -> None:
        """Raise a LexError with full location and hint.

        Args:
            code: Error code (e.g. 'E001').
            message: Human-readable message.
            start_line: Error start line.
            start_col: Error start column.
            end_line: Error end line.
            end_col: Error end column.
            hint: Actionable fix suggestion.

        Raises:
            LexError: Always raised.
        """
        # Extract the source line for display
        source_line = self._get_source_line(start_line)

        raise LexError(ZyraError(
            code=code,
            category=ErrorCategory.LEX,
            message=message,
            location=SourceLocation(
                file=self._file,
                line=start_line,
                column=start_col,
                end_line=end_line,
                end_column=end_col,
            ),
            source_line=source_line,
            hint=hint,
        ))

    def _get_source_line(self, line_number: int) -> str:
        """Get the source text of a specific line.

        Args:
            line_number: 1-based line number.

        Returns:
            The source text of that line (without trailing newline).
        """
        lines = self._source.split('\n')
        if 1 <= line_number <= len(lines):
            return lines[line_number - 1]
        return ""
