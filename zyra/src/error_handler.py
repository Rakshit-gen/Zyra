"""Error types, formatting, and collection for the Zyra compiler pipeline.

Every Zyra error includes: error code, category, human-readable message,
precise source location, the source line text, and an actionable hint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


class ErrorCategory(Enum):
    """Category of compiler/runtime error."""

    LEX = auto()
    PARSE = auto()
    NAME = auto()
    TYPE = auto()
    RUNTIME = auto()


@dataclass(slots=True)
class SourceLocation:
    """Precise source position for error reporting.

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


@dataclass(slots=True)
class ZyraError:
    """Base error type for all Zyra compiler and runtime errors.

    Attributes:
        code: Error code, e.g. 'E001'.
        category: LEX, PARSE, NAME, TYPE, or RUNTIME.
        message: Human-readable description.
        location: Precise source position.
        source_line: The actual source text of the line.
        hint: Actionable fix suggestion.
    """

    code: str
    category: ErrorCategory
    message: str
    location: SourceLocation
    source_line: str
    hint: str


class LexError(Exception):
    """Exception raised by the lexer, wrapping a ZyraError for collection.

    Attributes:
        error: The underlying ZyraError with full details.
    """

    def __init__(self, error: ZyraError) -> None:
        """Initialize with a ZyraError."""
        self.error = error
        super().__init__(error.message)


class ParseError(Exception):
    """Exception raised by the parser, wrapping a ZyraError for collection.

    Attributes:
        error: The underlying ZyraError with full details.
    """

    def __init__(self, error: ZyraError) -> None:
        """Initialize with a ZyraError."""
        self.error = error
        super().__init__(error.message)


class TypeError(Exception):
    """Exception raised by the type checker, wrapping a ZyraError for collection.

    Attributes:
        error: The underlying ZyraError with full details.
    """

    def __init__(self, error: ZyraError) -> None:
        """Initialize with a ZyraError."""
        self.error = error
        super().__init__(error.message)


class ErrorCollector:
    """Accumulates errors during a pipeline stage.

    Allows the pipeline to collect multiple errors before aborting,
    so the user sees all issues at once rather than one at a time.
    """

    def __init__(self, max_errors: int = 20) -> None:
        """Initialize with a maximum error count.

        Args:
            max_errors: Stop collecting after this many errors.
        """
        self._errors: list[ZyraError] = []
        self._max_errors = max_errors

    @property
    def errors(self) -> list[ZyraError]:
        """Return the collected errors."""
        return list(self._errors)

    @property
    def has_errors(self) -> bool:
        """Return True if any errors have been collected."""
        return len(self._errors) > 0

    @property
    def count(self) -> int:
        """Return the number of collected errors."""
        return len(self._errors)

    def add(self, error: ZyraError) -> None:
        """Add an error to the collection.

        Args:
            error: The error to collect.
        """
        if len(self._errors) < self._max_errors:
            self._errors.append(error)

    def is_full(self) -> bool:
        """Return True if the error limit has been reached."""
        return len(self._errors) >= self._max_errors


def format_error(error: ZyraError) -> str:
    """Format a single ZyraError into the standard display string.

    Format:
        [CODE] Category — file:line:column
          message
          LINE | source code line
               | ^^^^ indicator
          hint: suggestion

    Args:
        error: The error to format.

    Returns:
        A formatted, multi-line error string.
    """
    loc = error.location
    category_name = _category_display_name(error.category)

    # Build the caret indicator line
    # Column is 1-based; we want carets under the error span
    span_length = max(1, error.location.end_column - error.location.column)
    carets = "^" * span_length

    # Line number gutter width
    line_str = str(loc.line)
    gutter_width = len(line_str)

    # Source line with line number
    source_display = f"  {line_str} | {error.source_line}"

    # Caret line aligned under source
    padding = " " * (error.location.column - 1)
    caret_display = f"  {' ' * gutter_width} | {padding}{carets}"

    lines = [
        f"[{error.code}] {category_name} — {loc.file}:{loc.line}:{loc.column}",
        f"  {error.message}",
        source_display,
        caret_display,
        f"  hint: {error.hint}",
    ]
    return "\n".join(lines)


def format_error_list(errors: list[ZyraError]) -> str:
    """Format a list of errors into a combined display string.

    Args:
        errors: The errors to format.

    Returns:
        A formatted string with all errors and a summary line.
    """
    if not errors:
        return ""

    parts: list[str] = []
    for error in errors:
        parts.append(format_error(error))

    summary = f"\nFound {len(errors)} error{'s' if len(errors) != 1 else ''}."
    parts.append(summary)
    return "\n\n".join(parts)


def _category_display_name(category: ErrorCategory) -> str:
    """Return the human-readable display name for an error category.

    Args:
        category: The error category.

    Returns:
        Display name string.
    """
    mapping: dict[ErrorCategory, str] = {
        ErrorCategory.LEX: "LexError",
        ErrorCategory.PARSE: "ParseError",
        ErrorCategory.NAME: "NameError",
        ErrorCategory.TYPE: "TypeError",
        ErrorCategory.RUNTIME: "RuntimeError",
    }
    return mapping[category]
