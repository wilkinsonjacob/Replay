"""Translate Teradata result metadata into an explicit Arrow schema."""

import re
from importlib import import_module
from typing import Any

from replay.connectors.exceptions import ConnectorDependencyError, ExtractionError


def arrow_modules() -> tuple[Any, Any]:
    try:
        return import_module("pyarrow"), import_module("pyarrow.parquet")
    except ImportError:
        raise ConnectorDependencyError(
            "Teradata extraction requires pyarrow; install replay[teradata]"
        ) from None


def arrow_schema(description: Any, type_names: Any) -> Any:  # noqa: ANN401
    """Build a schema before fetching rows, including for empty results."""
    pa, _ = arrow_modules()
    if not description or type_names is None or len(description) != len(type_names):
        raise ExtractionError("Teradata did not provide complete column metadata")
    fields = []
    for column, raw_type in zip(description, type_names, strict=True):
        name = column[0]
        kind = str(raw_type).upper().strip()
        # Drivers may include type parameters in the type name.
        base = re.sub(r"\s*\([^)]*\)", "", kind).strip()
        primitive = {
            "BYTEINT": pa.int8,
            "SMALLINT": pa.int16,
            "INTEGER": pa.int32,
            "INT": pa.int32,
            "BIGINT": pa.int64,
            "FLOAT": pa.float64,
            "CHAR": pa.string,
            "VARCHAR": pa.string,
            "CLOB": pa.large_string,
            "BYTE": pa.binary,
            "VARBYTE": pa.binary,
            "BLOB": pa.large_binary,
            "DATE": pa.date32,
        }
        if base in primitive:
            dtype = primitive[base]()
        elif base in {"DECIMAL", "NUMERIC"}:
            precision, scale = column[4], column[5]
            if (
                not isinstance(precision, int)
                or not isinstance(scale, int)
                or not (1 <= precision <= 38 and 0 <= scale <= precision)
            ):
                raise ExtractionError(f"Invalid decimal metadata for column {name!r}")
            dtype = pa.decimal128(precision, scale)
        elif base in {"TIME", "TIMESTAMP"}:
            # Python's datetime types and Arrow microseconds cannot preserve >6 digits.
            match = re.search(r"\((\d+)\)", kind)
            if match and int(match.group(1)) > 6:
                raise ExtractionError(
                    f"Unsupported precision for column {name!r}: {kind}"
                )
            dtype = pa.time64("us") if base == "TIME" else pa.timestamp("us")
        else:
            raise ExtractionError(
                f"Unsupported Teradata type {kind!r} for column {name!r}"
            )
        fields.append(pa.field(name, dtype, nullable=column[6] is not False))
    if len({field.name.lower() for field in fields}) != len(fields):
        raise ExtractionError("Teradata returned duplicate column names")
    return pa.schema(fields)
