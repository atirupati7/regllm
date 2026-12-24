"""Sources of finished records, independent of provision adapters."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from regllm.errors import SchemaError, SourceError
from regllm.schema import Record, read_records


class RecordSource(Protocol):
    """Provide finished records for the build checks and split assignment."""

    def iter_records(self) -> Iterable[Record]: ...


class JsonlRecordSource:
    """Read a directory's immediate ``*.jsonl`` files in sorted path order.

    ``metadata.origin`` is reserved for the input location. All other metadata,
    generator labels and provenance hashes are preserved.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def iter_records(self) -> Iterable[Record]:
        if not self.directory.is_dir():
            raise SourceError(f"record source {self.directory} is not a directory")
        paths = sorted(self.directory.glob("*.jsonl"))
        if not paths:
            raise SourceError(f"record source {self.directory} contains no JSONL files")
        seen: dict[str, Path] = {}
        for path in paths:
            try:
                records = read_records(path)
            except (AttributeError, TypeError) as exc:
                raise SchemaError(f"{path}: invalid record field type ({exc})") from exc
            for index, record in enumerate(records, start=1):
                if record.id in seen:
                    raise SchemaError(
                        f"{path}: duplicate record id {record.id!r} "
                        f"(first seen in {seen[record.id]})"
                    )
                seen[record.id] = path
                record.metadata["origin"] = {
                    "type": "external",
                    "source": str(path),
                    "record": index,
                }
                yield record
