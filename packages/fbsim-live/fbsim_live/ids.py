"""Entity ids: prefix + base32(HMAC-SHA256(K, canonical_json(definition)))[:16]."""

import base64
import hashlib
import hmac
import json
import unicodedata
from typing import Any

ID_CHARS = 16
KEY_BYTES = 32


class DefinitionError(ValueError):
    """A definition holds a value that has no stable canonical form."""


def check_definition(value: Any, path: str = "$") -> None:
    """Allow only dicts with string keys, lists, NFC strings, ints, booleans and None."""
    if value is None or isinstance(value, bool | int):
        return
    if isinstance(value, str):
        if unicodedata.normalize("NFC", value) != value:
            raise DefinitionError(f"{path}: string is not in Unicode NFC form")
        return
    if isinstance(value, list):
        for i, v in enumerate(value):
            check_definition(v, f"{path}[{i}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise DefinitionError(f"{path}: dict key {k!r} is not a string")
            check_definition(k, f"{path}.<key {k}>")
            check_definition(v, f"{path}.{k}")
        return
    if isinstance(value, float):
        raise DefinitionError(f"{path}: float {value!r}; store it as a decimal string")
    raise DefinitionError(f"{path}: unsupported type {type(value).__name__}")


def canonical_json(definition: Any) -> bytes:
    """The definition's canonical bytes; raises DefinitionError on anything unstable."""
    check_definition(definition)
    return json.dumps(
        definition, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def entity_id(prefix: str, definition: dict, key: bytes) -> str:
    """Keyed id of a definition, e.g. entity_id("w_", world_definition, K)."""
    if len(key) != KEY_BYTES:
        raise ValueError(f"id key must be {KEY_BYTES} bytes, got {len(key)}")
    for field in ("kind", "version"):
        if field not in definition:
            raise DefinitionError(f"definition has no {field!r}")
    digest = hmac.new(key, canonical_json(definition), hashlib.sha256).digest()
    return prefix + base64.b32encode(digest).decode("ascii").lower()[:ID_CHARS]
