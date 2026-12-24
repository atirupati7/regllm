"""Build pipeline: sources -> provisions -> records -> heuristic checks -> JSONL.

Every stage fails loudly: no provisions, no generated records, or every record
rejected by the checks raises :class:`~regllm.errors.EmptyOutputError` instead
of writing an empty file. Model failures are counted per provision; usable
records are written even when the model failure limit is exceeded.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from regllm.checks import CheckReport, resolve_grounding_thresholds, run_checks
from regllm.errors import EmptyOutputError, SourceError
from regllm.generate.templates import TemplateConfig, TemplateGenerator
from regllm.records_source import RecordSource
from regllm.schema import (
    Provision,
    Record,
    is_aware,
    parse_timestamp,
    strictest_position,
    write_jsonl,
)
from regllm.sources.base import SourceAdapter

if TYPE_CHECKING:
    from regllm.generate.llm import LLMReport

RECORDS_FILE = "records.jsonl"
PROVISIONS_FILE = "provisions.jsonl"
REJECTED_FILE = "rejected.jsonl"

#: How many record ids an error about unusable split metadata shows.
_BAD_RECORD_PREVIEW = 5

#: Default share of provisions held out for evaluation when ``eval_fraction`` is None.
DEFAULT_EVAL_FRACTION = 0.2

#: Warn when the closest tie-preserving time cut-off misses the requested eval
#: share by more than this.
_QUANTILE_WARN_GAP = 0.1


def _parse_split_by(split_by: str) -> tuple[str, str | None]:
    """Return ``(mode, field)`` for a ``--split-by`` value.

    ``mode`` is ``citation``, ``time`` or ``group``. ``field`` is the metadata
    field named by ``group:<field>`` and None for the other modes.
    """
    if not isinstance(split_by, str):
        raise ValueError(f"--split-by must be text, got {split_by!r}")
    if split_by == "citation":
        return "citation", None
    if split_by == "time":
        return "time", None
    if split_by.startswith("group:"):
        field = split_by[len("group:") :]
        if not field.strip():
            raise ValueError(
                "--split-by group: needs a metadata field name, for example group:case_id"
            )
        return "group", field
    raise ValueError(f"--split-by must be citation, time or group:<field>, got {split_by!r}")


def _bucket(value: str) -> float:
    """Stable hash of a provision citation or group value, in [0, 1]."""
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def _preview_ids(ids: list[str]) -> str:
    shown = ", ".join(ids[:_BAD_RECORD_PREVIEW])
    rest = len(ids) - _BAD_RECORD_PREVIEW
    return f"{shown} (and {rest} more)" if rest > 0 else shown


@dataclass
class BuildConfig:
    templates: TemplateConfig = field(default_factory=TemplateConfig)
    #: Share of provisions held out for evaluation. Splits are assigned per
    #: provision, so no eval provision is ever seen in training. For
    #: ``split_by="time"`` it is the share of records after the time cut-off,
    #: and for ``split_by="group:<field>"`` the share of groups held out.
    #: None means the default 0.2 (applied when splits are assigned) and lets
    #: ``split_at`` be used on its own, including through ``dataclasses.replace``.
    eval_fraction: float | None = None
    #: How train/eval splits are assigned: ``citation`` (default, stable hash per
    #: provision), ``time`` (in ``metadata["timestamp"]`` order) or
    #: ``group:<metadata field>`` (records sharing a value stay in one split).
    split_by: str = "citation"
    #: With ``split_by="time"``: ISO 8601 cut-off. Records before it are train;
    #: records at or after it are eval. Cannot be combined with ``eval_fraction``.
    split_at: str | None = None
    #: Optional model name for LLM enrichment (needs the ``llm`` extra).
    llm_model: str | None = None
    #: Allowed dropped model calls; None fails only when none are kept.
    llm_max_failures: int | None = None
    #: Grounding threshold (0 to 1) per generator kind: ``template``, ``llm`` or
    #: ``human``. Kinds not named keep ``checks.GROUNDING_THRESHOLD``.
    grounding_thresholds: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        limit = self.llm_max_failures
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("--llm-max-failures must be a non-negative integer")
        # Fail on a bad threshold before any generation work starts.
        resolve_grounding_thresholds(self.grounding_thresholds)
        mode, _ = _parse_split_by(self.split_by)
        if self.split_at is not None:
            if mode != "time":
                raise ValueError("--split-at requires --split-by time")
            if self.eval_fraction is not None:
                raise ValueError("--split-at cannot be combined with --eval-fraction")
            # Parse now so a bad date fails before any generation work starts.
            if parse_timestamp(self.split_at) is None:
                raise ValueError(
                    f"--split-at must be an ISO 8601 date or datetime, got {self.split_at!r}"
                )


@dataclass
class BuildResult:
    provisions: list[Provision]
    records: list[Record]
    report: CheckReport
    out_dir: Path | None = None
    llm_report: LLMReport | None = None
    llm_failed: bool = False


def load_provisions(adapters: Iterable[SourceAdapter]) -> list[Provision]:
    provisions: list[Provision] = []
    seen: set[str] = set()
    for adapter in adapters:
        for prov in adapter.provisions():
            if prov.citation in seen:
                raise SourceError(f"duplicate provision {prov.citation!r} across sources")
            if not prov.text or not prov.text.strip():
                raise SourceError(
                    f"adapter {adapter.name!r} returned {prov.citation!r} without text"
                )
            seen.add(prov.citation)
            provisions.append(prov)
    return provisions


def _assign_time_splits(records: list[Record], eval_fraction: float, split_at: str | None) -> None:
    """Split by ``metadata["timestamp"]``: earlier records train, later eval."""
    missing: list[str] = []
    invalid: list[str] = []
    parsed: list[datetime | None] = []
    for r in records:
        raw = r.metadata.get("timestamp") if isinstance(r.metadata, dict) else None
        when = None if raw is None else parse_timestamp(raw)
        if raw is None:
            missing.append(r.id)
        elif when is None:
            invalid.append(r.id)
        parsed.append(when)

    bad = [*missing, *invalid]
    if bad:
        detail = []
        if missing:
            detail.append(f"{len(missing)} missing")
        if invalid:
            detail.append(f"{len(invalid)} not an ISO 8601 date or datetime")
        raise ValueError(
            f"--split-by time: {len(bad)} of {len(records)} record(s) have no usable "
            f"metadata['timestamp'] ({', '.join(detail)}): {_preview_ids(bad)}"
        )

    times = [when for when in parsed if when is not None]
    aware = [r.id for r, when in zip(records, times, strict=True) if is_aware(when)]
    naive = [r.id for r, when in zip(records, times, strict=True) if not is_aware(when)]
    if aware and naive:
        raise ValueError(
            "--split-by time: metadata['timestamp'] mixes timezone-aware and naive values "
            f"({len(aware)} aware, e.g. {aware[0]}; {len(naive)} naive, e.g. {naive[0]})"
        )

    if split_at is not None:
        cutoff = parse_timestamp(split_at)
        if cutoff is None:
            raise ValueError(f"--split-at must be an ISO 8601 date or datetime, got {split_at!r}")
        if is_aware(cutoff) != bool(aware):
            cutoff_kind = "timezone-aware" if is_aware(cutoff) else "naive"
            records_kind = "timezone-aware" if aware else "naive"
            raise ValueError(
                f"--split-at {split_at!r} is {cutoff_kind} but metadata['timestamp'] values "
                f"are {records_kind}"
            )
        for r, when in zip(records, times, strict=True):
            r.split = "train" if when < cutoff else "eval"
        train = sum(1 for r in records if r.split == "train")
        if train == len(records):
            raise ValueError(
                f"--split-at {split_at}: every record is before the cutoff, leaving no eval "
                f"records ({train} of {len(records)} would go to train); choose a later cutoff"
            )
        if train == 0:
            raise ValueError(
                f"--split-at {split_at}: no record is before the cutoff, leaving no train "
                f"records ({len(records)} would go to eval); choose an earlier cutoff"
            )
        return

    if eval_fraction == 0.0:
        for r in records:
            r.split = "train"
        return

    by_time: dict[datetime, int] = {}
    for when in times:
        by_time[when] = by_time.get(when, 0) + 1
    distinct = sorted(by_time)
    if len(distinct) < 2:
        only = distinct[0].isoformat() if distinct else "none"
        raise ValueError(
            f"--split-by time: all {len(records)} record(s) share the timestamp {only!r}; "
            "cannot split them into train and eval without putting equal timestamps on both "
            "sides"
        )
    # Choose the boundary closest to eval_fraction of the records. A boundary at
    # distinct[i] puts distinct[i:] in eval, so records sharing a timestamp stay
    # together and no eval record is earlier than any train record. On a tie the
    # later boundary wins, keeping more records in train.
    target = eval_fraction * len(records)
    suffix = 0
    best_index = len(distinct) - 1
    best_key: tuple[float, int] | None = None
    for i in range(len(distinct) - 1, 0, -1):
        suffix += by_time[distinct[i]]
        key = (abs(suffix - target), -i)
        if best_key is None or key < best_key:
            best_key = key
            best_index = i
    cutoff = distinct[best_index]
    for r, when in zip(records, times, strict=True):
        r.split = "train" if when < cutoff else "eval"
    eval_count = sum(1 for r in records if r.split == "eval")
    actual = eval_count / len(records)
    if abs(actual - eval_fraction) > _QUANTILE_WARN_GAP:
        warnings.warn(
            f"--split-by time: keeping equal timestamps together puts {eval_count} of "
            f"{len(records)} record(s) ({actual:.0%}) in eval, far from the requested "
            f"{eval_fraction:.0%}; pass --split-at for an exact time cut-off",
            UserWarning,
            stacklevel=2,
        )


def _assign_group_splits(records: list[Record], eval_fraction: float, field: str) -> None:
    """Keep every record sharing ``metadata[field]`` in the same split."""
    missing: list[str] = []
    invalid: list[str] = []
    keys: list[str | None] = []
    for r in records:
        raw = r.metadata.get(field) if isinstance(r.metadata, dict) else None
        if raw is None:
            missing.append(r.id)
            keys.append(None)
        elif not isinstance(raw, (str, int, float, bool)):
            invalid.append(r.id)
            keys.append(None)
        else:
            keys.append(f"{type(raw).__name__}:{raw}")

    if missing or invalid:
        detail = []
        if missing:
            detail.append(f"{len(missing)} missing")
        if invalid:
            detail.append(f"{len(invalid)} not a string, number or boolean")
        raise ValueError(
            f"--split-by group:{field}: {len(missing) + len(invalid)} of {len(records)} "
            f"record(s) have no usable metadata[{field!r}] ({', '.join(detail)}): "
            f"{_preview_ids([*missing, *invalid])}"
        )

    groups = sorted({key for key in keys if key is not None})
    if len(groups) < 2:
        if eval_fraction == 0.0:
            for r in records:
                r.split = "train"
            return
        value = groups[0].split(":", 1)[1] if groups else "none"
        raise ValueError(
            f"--split-by group:{field}: all {len(records)} record(s) share one value "
            f"({value!r}); cannot split them into train and eval"
        )
    if eval_fraction == 0.0:
        for r in records:
            r.split = "train"
        return

    eval_groups = {g for g in groups if _bucket(g) < eval_fraction}
    # Small corpora can hash every group into train; keep at least one group out
    # for evaluation whenever that still leaves training data.
    if not eval_groups:
        eval_groups = {min(groups, key=_bucket)}
    # A high fraction can hold out every group; keep at least one for training.
    elif len(eval_groups) == len(groups):
        eval_groups.remove(max(groups, key=_bucket))
    for r, key in zip(records, keys, strict=True):
        r.split = "eval" if key in eval_groups else "train"


def assign_splits(
    records: list[Record],
    eval_fraction: float,
    *,
    split_by: str = "citation",
    split_at: str | None = None,
) -> None:
    """Assign ``train``/``eval`` splits to *records*.

    ``split_by="citation"`` (the default) holds out whole provisions by a stable
    hash of each citation: a record goes to eval if any provision it cites is held
    out, so no eval provision appears in a training record.

    ``split_by="time"`` orders records by ``metadata["timestamp"]`` (ISO 8601
    ``YYYY-MM-DD[(T| )HH:MM[:SS[.ffffff]]][Z|±HH:MM]``; a bare date is
    midnight). With ``split_at``, records before the cut-off are train and those
    at or after it are eval. Without it, the cut-off is the boundary closest to
    ``eval_fraction`` that does not split records sharing a timestamp, so no eval
    record is earlier than any train record. A warning is emitted when keeping
    equal timestamps together lands far from ``eval_fraction``.

    ``split_by="group:<field>"`` keeps every record sharing a value of
    ``metadata[<field>]`` in the same split, chosen by the same stable hash as
    citations.

    ``time`` and ``group`` splits apply to records that already carry the
    metadata key, and unlike ``citation`` they do not guarantee separation per
    provision: the same provision can appear in both train and eval.
    """
    if not 0.0 <= eval_fraction < 1.0:
        raise ValueError("eval_fraction must be in [0, 1)")
    mode, field = _parse_split_by(split_by)
    if split_at is not None and mode != "time":
        raise ValueError("--split-at requires --split-by time")
    if mode == "time":
        _assign_time_splits(records, eval_fraction, split_at)
        return
    if mode == "group":
        assert field is not None
        _assign_group_splits(records, eval_fraction, field)
        return

    citations = sorted({c for r in records for c in r.citations})
    eval_set = {c for c in citations if _bucket(c) < eval_fraction}
    # Small corpora can hash every provision into train; keep at least one
    # provision out for evaluation whenever that still leaves training data.
    if eval_fraction > 0 and not eval_set and len(citations) > 1:
        eval_set = {min(citations, key=_bucket)}
    # A high fraction can hold out every provision; keep at least one for training.
    elif len(eval_set) == len(citations) > 1:
        eval_set.remove(max(citations, key=_bucket))
    for r in records:
        r.split = "eval" if any(c in eval_set for c in r.citations) else "train"


def _language_metadata(record: Record, cited: list[Provision]) -> None:
    """Record the source language and whether any cited text is a translation."""
    languages = sorted({p.language for p in cited if p.language})
    if languages:
        record.metadata["language"] = languages[0] if len(languages) == 1 else languages
    flags = [p.translation for p in cited if p.translation is not None]
    if flags:
        record.metadata["translation"] = any(flags)


def _timestamp_metadata(record: Record, cited: list[Provision]) -> None:
    """Copy the cited provisions' date into ``metadata["timestamp"]``.

    Only fills the key when the record does not already carry one (an existing
    ``metadata["timestamp"]`` is never overwritten) and every cited provision
    has a valid ``timestamp``. The latest date wins; when any cited provision
    has no date, or the dates cannot be ordered because some are timezone-aware
    and some naive, the key is left unset.
    """
    if "timestamp" in record.metadata:
        return
    if not cited or len(cited) != len(record.citations):
        return
    dated: list[tuple[datetime, str]] = []
    for provision in cited:
        when = parse_timestamp(provision.timestamp)
        if when is None:
            return
        assert provision.timestamp is not None
        dated.append((when, provision.timestamp))
    if len({is_aware(when) for when, _ in dated}) > 1:
        return
    _, latest = max(dated, key=lambda item: item[0])
    record.metadata["timestamp"] = latest


def build(
    adapters: Iterable[SourceAdapter],
    config: BuildConfig | None = None,
    out_dir: str | Path | None = None,
    *,
    record_source: RecordSource | None = None,
) -> BuildResult:
    """Build records against a loaded corpus, then check, label and split them.

    When ``record_source`` is supplied it replaces all generation, including
    the optional model step. Imported provenance is verified, never rewritten.
    """
    config = config or BuildConfig()
    provisions = load_provisions(adapters)
    if not provisions:
        raise EmptyOutputError("no provisions found in the given sources")

    llm_report = None
    if record_source is not None:
        records = list(record_source.iter_records())
        seen: set[str] = set()
        for record in records:
            record.validate()
            if record.id in seen:
                raise SourceError(f"duplicate external record id {record.id!r}")
            seen.add(record.id)
            record.metadata.setdefault("origin", {"type": "external"})
    else:
        records = TemplateGenerator(config.templates).generate(provisions)
        if config.llm_model:
            from regllm.generate.llm import LLMGenerator

            generator = LLMGenerator(
                config.llm_model, include_context=config.templates.include_context
            )
            records.extend(generator.generate(provisions))
            llm_report = generator.report
    if not records:
        if record_source is not None:
            raise EmptyOutputError("no external records found in the record source")
        raise EmptyOutputError(
            f"{len(provisions)} provision(s) loaded but no records were generated; "
            "check that the provision text contains full sentences"
        )

    by_id = {p.citation: p for p in provisions}
    for r in records:
        if record_source is not None:
            unknown = [c for c in r.citations if c not in by_id]
            if unknown:
                raise SourceError(
                    f"external record {r.id!r} cites unknown provision(s): {unknown}; "
                    "load each cited provision in the corpus"
                )
        cited = [by_id[c] for c in r.citations if c in by_id]
        r.metadata["position"] = strictest_position(
            by_id[c].position if c in by_id else "user-files" for c in r.citations
        )
        _language_metadata(r, cited)
        _timestamp_metadata(r, cited)

    overrides = config.grounding_thresholds
    options = {"grounding_thresholds": overrides} if overrides else {}
    report = run_checks(records, provisions, **options)
    if llm_report is not None:
        # A reply only counts as kept if its record survives the same checks as
        # templates. Detailed check failures remain in rejected.jsonl.
        rejected_scenarios = sum(r.generator.startswith("llm:") for r, _ in report.failed)
        llm_report.kept -= rejected_scenarios
        if rejected_scenarios:
            llm_report.failures["checks_failed"] += rejected_scenarios
    if not report.passed:
        reasons = ", ".join(f"{k} x{v}" for k, v in report.failure_counts().most_common())
        kind = "external" if record_source is not None else "generated"
        raise EmptyOutputError(
            f"all {report.total} {kind} record(s) failed the heuristic checks ({reasons})"
        )
    eval_fraction = DEFAULT_EVAL_FRACTION if config.eval_fraction is None else config.eval_fraction
    assign_splits(
        report.passed,
        eval_fraction,
        split_by=config.split_by,
        split_at=config.split_at,
    )

    result = BuildResult(
        provisions=provisions,
        records=report.passed,
        report=report,
        llm_report=llm_report,
        llm_failed=llm_report is not None and llm_report.failed(config.llm_max_failures),
    )
    if out_dir is not None:
        out = Path(out_dir)
        write_jsonl(out / PROVISIONS_FILE, provisions)
        write_jsonl(out / RECORDS_FILE, report.passed)
        rejected = [
            {
                "record": r.to_dict(),
                "failures": [{"check": f.check, "detail": f.detail} for f in fails],
            }
            for r, fails in report.failed
        ]
        rejected_path = out / REJECTED_FILE
        if rejected:
            write_jsonl(rejected_path, rejected)
        elif rejected_path.exists():
            rejected_path.unlink()
        result.out_dir = out
    return result
