"""Boolean query parser. Grammar (precedence NOT > AND > OR, implicit AND between neighbours):

    expr    := and ( OR and )*
    and     := not ( [AND] not )*
    not     := NOT not | primary
    primary := '(' expr ')' | field ':' primary | term
"""
import re
from dataclasses import dataclass, field

from src.preprocessing import FIELDS, query_tokens

OPERATORS = {"AND", "OR", "NOT"}
_LEXER = re.compile(r'(?:[A-Za-z_]+:)?(?:"[^\"]*"|\'[^\']*\')|\(|\)|[^\s()]+')
_FIELD_PREFIX = re.compile(r"^([A-Za-z_]+):(.*)$")


class BooleanSyntaxError(ValueError):
    """Raised for malformed Boolean expressions; the message is shown to the user."""


@dataclass
class Term:
    word: str
    field: str = None


@dataclass
class Phrase:
    text: str
    field: str = None


@dataclass
class And:
    children: list = field(default_factory=list)


@dataclass
class Or:
    children: list = field(default_factory=list)


@dataclass
class Not:
    child: object = None


class BooleanParser:
    def __init__(self, default_field=None):
        self.default_field = default_field
        self.tokens, self.pos = [], 0

    def parse(self, text):
        self.tokens = _LEXER.findall(text or "")
        self.pos = 0
        if not self.tokens:
            raise BooleanSyntaxError("The Boolean expression is empty.")
        node = self._or(self.default_field)
        if self.pos < len(self.tokens):
            raise BooleanSyntaxError(f"Unexpected '{self.tokens[self.pos]}' in the Boolean expression.")
        return node

    def _peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    @staticmethod
    def _is_op(token, name):
        return token is not None and token.upper() == name

    def _or(self, fld):
        nodes = [self._and(fld)]
        while self._is_op(self._peek(), "OR"):
            self.pos += 1
            nodes.append(self._and(fld))
        return nodes[0] if len(nodes) == 1 else Or(nodes)

    def _and(self, fld):
        nodes = [self._not(fld)]
        while True:
            tok = self._peek()
            if tok is None or tok == ")" or self._is_op(tok, "OR"):
                break
            if self._is_op(tok, "AND"):
                self.pos += 1
            nodes.append(self._not(fld))
        return nodes[0] if len(nodes) == 1 else And(nodes)

    def _not(self, fld):
        if self._is_op(self._peek(), "NOT"):
            self.pos += 1
            return Not(self._not(fld))
        return self._primary(fld)

    def _primary(self, fld):
        tok = self._peek()
        if tok is None:
            raise BooleanSyntaxError("The Boolean expression ends unexpectedly (missing operand).")
        if tok == "(":
            self.pos += 1
            node = self._or(fld)
            if self._peek() != ")":
                raise BooleanSyntaxError("Missing closing parenthesis.")
            self.pos += 1
            return node
        if tok == ")":
            raise BooleanSyntaxError("Unexpected closing parenthesis.")
        if tok.upper() in OPERATORS:
            raise BooleanSyntaxError(f"The operator {tok.upper()} is missing an operand.")
        match = _FIELD_PREFIX.match(tok)
        if match:
            name, rest = match.group(1).lower(), match.group(2)
            if name not in FIELDS:
                raise BooleanSyntaxError(f"Unknown field '{name}'. Valid fields: {', '.join(FIELDS)}.")
            self.pos += 1
            if rest:
                return self._term(rest, name)
            if self._peek() is None:
                raise BooleanSyntaxError(f"The field '{name}:' needs a term or a parenthesised group.")
            return self._primary(name)
        self.pos += 1
        return self._term(tok, fld)

    @staticmethod
    def _term(token, fld):
        if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
            return Phrase(token[1:-1], fld)
        return Term(token, fld)


def parse_boolean(text, default_field=None):
    return BooleanParser(default_field).parse(text)


def build_relaxed(text, default_field=None):
    """Relaxed variant: all content terms combined with OR (None if no content terms)."""
    terms = [Term(tok, default_field) for tok in query_tokens(text)]
    if not terms:
        return None
    return terms[0] if len(terms) == 1 else Or(terms)


def combine_and(nodes):
    nodes = [n for n in nodes if n is not None]
    if not nodes:
        return None
    return nodes[0] if len(nodes) == 1 else And(nodes)
