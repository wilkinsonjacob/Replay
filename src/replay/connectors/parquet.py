"""Translate Teradata result metadata into an explicit Arrow schema."""

import re
from importlib import import_module
from typing import Any

from replay.connectors.exceptions import ConnectorDependencyError, ExtractionError

_PRIMITIVE_ARROW_TYPES: dict[str, str] = {
    "BYTEINT": "int8",
    "SMALLINT": "int16",
    "INTEGER": "int32",
    "INT": "int32",
    "BIGINT": "int64",
    "FLOAT": "float64",
    "CHAR": "string",
    "VARCHAR": "string",
    "CLOB": "large_string",
    "BYTE": "binary",
    "VARBYTE": "binary",
    "BLOB": "large_binary",
    "DATE": "date32",
}


def arrow_modules() -> tuple[Any, Any]:
    """Import and return pyarrow and pyarrow.parquet."""
    try:
        return import_module("pyarrow"), import_module("pyarrow.parquet")
    except ImportError:
        raise ConnectorDependencyError(
            "Teradata extraction requires pyarrow; install replay[teradata]"
        ) from None


def _arrow_type(pa: Any, column: Any, raw_type: Any) -> Any:  # noqa: ANN401
    """Map a Teradata column descriptor and type name to an Arrow type."""
    name = column[0]
    kind = str(raw_type).upper().strip()
    # Drivers may include type parameters in the type name.
    base = re.sub(r"\s*\([^)]*\)", "", kind).strip()
    if base in _PRIMITIVE_ARROW_TYPES:
        return getattr(pa, _PRIMITIVE_ARROW_TYPES[base])()
    if base in {"DECIMAL", "NUMERIC"}:
        precision, scale = column[4], column[5]
        if (
            not isinstance(precision, int)
            or isinstance(precision, bool)
            or not isinstance(scale, int)
            or isinstance(scale, bool)
            or not (1 <= precision <= 38 and 0 <= scale <= precision)
        ):
            raise ExtractionError(f"Invalid decimal metadata for column {name!r}")
        return pa.decimal128(precision, scale)
    if base in {"TIME", "TIMESTAMP"}:
        # Python's datetime types and Arrow microseconds cannot preserve >6 digits.
        match = re.search(r"\(\s*(\d+)\s*\)", kind)
        if match and int(match.group(1)) > 6:
            raise ExtractionError(f"Unsupported precision for column {name!r}: {kind}")
        return pa.time64("us") if base == "TIME" else pa.timestamp("us")
    raise ExtractionError(f"Unsupported Teradata type {kind!r} for column {name!r}")


def arrow_schema(description: Any, type_names: Any) -> Any:  # noqa: ANN401
    """Build a schema before fetching rows, including for empty results."""
    pa, _ = arrow_modules()
    if not description or type_names is None or len(description) != len(type_names):
        raise ExtractionError("Teradata did not provide complete column metadata")
    fields = [
        pa.field(
            column[0],
            _arrow_type(pa, column, raw_type),
            nullable=column[6] is not False,
        )
        for column, raw_type in zip(description, type_names, strict=True)
    ]
    if len({field.name.lower() for field in fields}) != len(fields):
        raise ExtractionError("Teradata returned duplicate column names")
    return pa.schema(fields)
