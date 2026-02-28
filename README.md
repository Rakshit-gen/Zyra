# Zyra

**Say what you mean. Mean what you say.**

Zyra is a statically typed, general-purpose programming language built from scratch in Python. It features a complete compiler pipeline (lexer, parser, semantic analyzer, type checker) and a tree-walking interpreter.

## Quick Start

```bash
# Run a program
python3 -m zyra.main run examples/01_hello_world.zy

# Type-check without running
python3 -m zyra.main check examples/01_hello_world.zy

# Start the REPL
python3 -m zyra.main repl
```

## Hello World

```zyra
fn main() {
  let name = "World"
  println("Hello, {name}!")
}
```

## Language Features

### Variables and Types

```zyra
let x = 42              -- immutable by default
let mut counter = 0      -- mutable with 'mut'
let name: str = "Zyra"   -- explicit type annotation
const PI = 3.14159       -- compile-time constant
```

Zyra has six primitive types: `int`, `float`, `bool`, `str`, `char`, and `unit`.

### Functions

```zyra
fn add(a: int, b: int) -> int {
  a + b
}

-- Last expression is the return value (no semicolons needed)
fn greet(name: str) -> str {
  "Hello, {name}!"
}

-- Lambdas
let double = |x| x * 2
```

### Control Flow

```zyra
-- if/else is an expression
let label = if score >= 90 { "A" } else { "B" }

-- Pattern matching
match value {
  0 => "zero"
  1..=9 => "single digit"
  _ => "big number"
}

-- Loops
for i in 0..10 { println(i) }
while condition { do_work() }
loop { if done { break } }
```

### Structs and Enums

```zyra
struct Point {
  x: int
  y: int
}

enum Shape {
  Circle(radius: int)
  Rectangle(width: int, height: int)
}

let p = Point { x: 3, y: 4 }
let s = Circle(5)

match s {
  Circle(r) => println("radius: {r}")
  Rectangle(w, h) => println("{w} x {h}")
}
```

### Error Handling

Zyra uses `Result[T, E]` and `Option[T]` instead of exceptions. The `!` operator propagates errors automatically.

```zyra
fn parse_age(input: str) -> Result[int, str] {
  let age = validate(input)!   -- propagates Err automatically
  guard age >= 0 else { return Err("age must be positive") }
  Ok(age)
}

-- Null coalescing with ??
let name = get_nickname(user) ?? "anonymous"
```

### Pipe Operator

```zyra
let result = value |> transform() |> format()

-- Equivalent to: format(transform(value))
```

### Modules and Imports

```zyra
-- Import a module
use std.math
println(math.sqrt(16.0))   -- 4.0

-- Import specific names
use std.string.{to_upper, trim}
println(to_upper("hello"))  -- HELLO

-- Import your own modules
use my_module
```

### Standard Library

| Module | Functions |
|--------|-----------|
| `std.math` | `sqrt`, `floor`, `ceil`, `pow`, `abs`, `min`, `max` |
| `std.string` | `to_upper`, `to_lower`, `replace`, `split`, `join`, `trim`, `starts_with`, `ends_with`, `char_at` |
| `std.io` | `read_line`, `read_file`, `write_file` |
| `std.list` | `sort`, `reverse`, `flatten`, `map`, `filter`, `reduce`, `zip`, `enumerate`, `contains` |
| `std.map` | `entries`, `merge` |

## CLI Commands

| Command | Description |
|---------|-------------|
| `zyra run <file>` | Run a Zyra program |
| `zyra check <file>` | Type-check without running |
| `zyra tokens <file>` | Show the token stream |
| `zyra ast <file>` | Dump the AST as JSON |
| `zyra repl` | Interactive REPL |
| `--debug` | Show Python stack traces on error |
| `--version` | Show version |

## Example Programs

```bash
python3 -m zyra.main run examples/01_hello_world.zy      # Basics
python3 -m zyra.main run examples/02_fibonacci.zy         # Recursion, loops, match
python3 -m zyra.main run examples/03_generics_stack.zy    # Generics, structs, methods
python3 -m zyra.main run examples/04_error_handling.zy    # Result, Option, ! propagation
python3 -m zyra.main run examples/05_modules/main.zy      # Modules, imports
python3 -m zyra.main run examples/06_gradebook.zy         # Full application
```

## Design Principles

1. **Explicit over implicit** — no hidden coercions, no nulls, no exceptions
2. **Errors are values** — `Result[T, E]` and `Option[T]`, not try/catch
3. **Immutable by default** — `let` is immutable, `let mut` opts in to mutation
4. **Say what you mean** — clear syntax, no operator overloading surprises
5. **One way to do it** — minimal syntax, consistent patterns

## Development

```bash
# Run the test suite (592 tests)
python3 -m pytest tests/ -q

# Type-check the implementation
python3 -m mypy --strict zyra/

# Run a specific test file
python3 -m pytest tests/unit/test_lexer.py -v
```

### Project Structure

```
zyra/
  src/
    token_types.py       # Token types and keywords
    lexer.py             # Lexer (source -> tokens)
    ast_nodes.py         # AST node dataclasses
    parser.py            # Parser (tokens -> AST)
    semantic_analyzer.py # Name resolution, scope checking
    type_checker.py      # Bidirectional type checking
    interpreter.py       # Tree-walking interpreter
    types.py             # Type system hierarchy
    error_handler.py     # Error types and formatting
  stdlib/
    math.zy              # Math functions
    string.zy            # String functions
    io.zy                # I/O functions
    list.zy              # List functions
    map.zy               # Map functions
  main.py                # CLI entry point
examples/                # Example programs
tests/                   # Test suite (592 tests)
```

## Requirements

- Python 3.11+
- No external dependencies

## License

MIT
