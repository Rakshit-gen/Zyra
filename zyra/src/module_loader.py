"""Module loader for the Zyra compiler.

Resolves `use` import paths to source files, parses them, builds the
import graph, and detects circular imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from zyra.src.ast_nodes import Module, SourceLocation as ASTSourceLocation, UseImport
from zyra.src.error_handler import (
    ErrorCategory,
    ErrorCollector,
    SourceLocation as ErrSourceLocation,
    ZyraError,
)
from zyra.src.lexer import Lexer
from zyra.src.parser import Parser


# Standard library module stubs — names that don't map to user files.
_STD_MODULES: set[str] = {
    "std", "std.io", "std.fs", "std.math", "std.collections",
    "std.string", "std.os", "std.net", "std.json", "std.testing",
}


class ModuleLoader:
    """Resolves, parses, and caches modules from `use` imports.

    Usage:
        loader = ModuleLoader(base_dir)
        modules = loader.load_all(main_module)
        errors = loader.errors
    """

    def __init__(self, base_dir: Path) -> None:
        """Initialize with the base directory for resolving relative imports.

        Args:
            base_dir: Directory containing the entry-point .zy file.
        """
        self._base_dir = base_dir
        self._errors = ErrorCollector(max_errors=50)
        # Parsed module cache: module_name -> Module AST.
        self._cache: dict[str, Module] = {}
        # Import graph for cycle detection: module_name -> set of imported module names.
        self._import_graph: dict[str, set[str]] = {}
        # DFS state for cycle detection.
        self._visiting: set[str] = set()
        self._visited: set[str] = set()

    @property
    def errors(self) -> list[ZyraError]:
        """Return any errors encountered during loading."""
        return self._errors.errors

    @property
    def has_errors(self) -> bool:
        """Return True if any errors were found."""
        return self._errors.has_errors

    @property
    def modules(self) -> dict[str, Module]:
        """Return all loaded modules."""
        return dict(self._cache)

    def load_all(self, entry_module: Module) -> dict[str, Module]:
        """Load all modules imported by the entry module (transitively).

        Args:
            entry_module: The already-parsed entry-point module.

        Returns:
            Dict mapping module name to its parsed Module AST.
        """
        entry_name = entry_module.name
        self._cache[entry_name] = entry_module

        # Collect imports from the entry module.
        self._load_imports(entry_name, entry_module)

        return dict(self._cache)

    def _load_imports(self, module_name: str, module: Module) -> None:
        """Recursively load all imports referenced by a module."""
        if module_name in self._visited:
            return

        self._visiting.add(module_name)
        imports: set[str] = set()

        for stmt in module.statements:
            if isinstance(stmt, UseImport):
                dep_name = ".".join(stmt.module_path)
                imports.add(dep_name)

                # Skip standard library modules.
                if dep_name in _STD_MODULES or dep_name.startswith("std."):
                    continue

                # Check for circular import.
                if dep_name in self._visiting:
                    cycle = self._build_cycle_path(module_name, dep_name)
                    self._add_error(
                        "E205",
                        f"circular import detected: {cycle}",
                        stmt.location,
                        "break the cycle by restructuring your modules",
                    )
                    continue

                # Load the dependency if not already cached.
                if dep_name not in self._cache:
                    dep_module = self._resolve_and_parse(dep_name, stmt.location)
                    if dep_module is not None:
                        self._cache[dep_name] = dep_module
                        self._load_imports(dep_name, dep_module)

        self._import_graph[module_name] = imports
        self._visiting.discard(module_name)
        self._visited.add(module_name)

    def _resolve_and_parse(
        self, module_name: str, location: ASTSourceLocation,
    ) -> Optional[Module]:
        """Resolve a module name to a file and parse it.

        Args:
            module_name: Dot-separated module path (e.g. "math_utils").
            location: Location of the use statement (for error reporting).

        Returns:
            The parsed Module, or None if the file was not found.
        """
        # Convert dot path to file path.
        parts = module_name.split(".")
        rel_path = Path(*parts).with_suffix(".zy")
        file_path = self._base_dir / rel_path

        if not file_path.exists():
            self._add_error(
                "E206",
                f"module '{module_name}' not found",
                location,
                f"expected file at '{file_path}'",
            )
            return None

        source = file_path.read_text(encoding="utf-8")
        try:
            tokens = Lexer(source, str(file_path)).tokenize()
            module = Parser(tokens, str(file_path)).parse()
            return module
        except Exception as e:
            self._add_error(
                "E206",
                f"failed to parse module '{module_name}': {e}",
                location,
                "fix the syntax errors in the imported module",
            )
            return None

    def _build_cycle_path(self, from_module: str, to_module: str) -> str:
        """Build a human-readable cycle path string.

        Args:
            from_module: The module that imports to_module.
            to_module: The module that is already being visited.

        Returns:
            A string like "a -> b -> c -> a".
        """
        # Walk the visiting chain to reconstruct the cycle.
        # Simple approach: just show from -> to -> from.
        # For deeper cycles, this is sufficient.
        return f"{to_module} -> ... -> {from_module} -> {to_module}"

    def _add_error(
        self, code: str, message: str, location: ASTSourceLocation, hint: str,
    ) -> None:
        """Add an error to the collector."""
        self._errors.add(ZyraError(
            code=code,
            category=ErrorCategory.NAME,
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
