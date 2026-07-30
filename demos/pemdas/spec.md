Tokenize a simple PEMDAS arithmetic expression language: numbers, parens, and
the four basic operators (+ - * /).

Tokens have exactly these fields, in this order: type, value, line, col

- type: the token kind, one of: NUMBER, PLUS, MINUS, STAR, SLASH, LPAREN, RPAREN
- value: the exact source text of the token
- line: the 1-based line number the token starts on
- col: the 0-based column the token starts at

Lexical rules:

- NUMBER: one or more digits, optionally followed by a single decimal point
  and one or more digits (e.g. `42`, `3.14`). No leading sign -- a `-` is
  always its own MINUS token.
- PLUS: `+`
- MINUS: `-`
- STAR: `*`
- SLASH: `/`
- LPAREN: `(`
- RPAREN: `)`

Whitespace (spaces, tabs, newlines) separates tokens but must not produce any
tokens of its own -- ignore it entirely.
