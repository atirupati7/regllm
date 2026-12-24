"""Finished-record imports exercise the same checks and splits as generation."""

from copy import deepcopy
from pathlib import Path

import pytest

from regllm.cli import main
from regllm.errors import EmptyOutputError, SchemaError, SourceError
from regllm.pipeline import BuildConfig, build
from regllm.records_source import JsonlRecordSource
from regllm.schema import read_records, write_jsonl
from regllm.sources import LocalTextAdapter

FIXTURES = Path(__file__).parent / "fixtures" / "external"


def test_external_build_skips_generators(examples_dir, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("external imports must not invoke generators")

    monkeypatch.setattr("regllm.pipeline.TemplateGenerator.generate", forbidden)
    monkeypatch.setattr("regllm.generate.llm.LLMGenerator.generate", forbidden)
    result = build(
        [LocalTextAdapter(examples_dir)],
        BuildConfig(llm_model="never-call"),
        tmp_path,
        record_source=JsonlRecordSource(FIXTURES),
    )
    original = read_records(FIXTURES / "reviews.jsonl")
    loaded = read_records(tmp_path / "records.jsonl")
    assert [r.id for r in loaded] == [r.id for r in original]
    assert {r.split for r in loaded} == {"train", "eval"}
    assert result.report.total == len(original)
    assert not result.report.failed
    assert result.llm_report is None
    by_id = {p.citation: p for p in result.provisions}
    for record, before in zip(loaded, original, strict=True):
        assert record.provenance == before.provenance
        assert record.messages == before.messages
        assert record.generator == before.generator
        assert record.metadata["case_id"] == before.metadata["case_id"]
        assert record.metadata["origin"]["type"] == "external"
        assert record.metadata["origin"]["source"].endswith("reviews.jsonl")
        assert record.metadata["position"] == by_id[record.citations[0]].position


def test_cli_external_build(examples_dir, tmp_path, capsys):
    assert (
        main(["build", str(examples_dir), "--records-from", str(FIXTURES), "-o", str(tmp_path)])
        == 0
    )
    assert "2 kept, 0 rejected" in capsys.readouterr().out
    assert main(["validate", str(tmp_path)]) == 0


def test_unknown_external_citation_is_clear(examples_dir, tmp_path, capsys):
    record = read_records(FIXTURES / "reviews.jsonl")[0]
    record.citations = ["missing rule"]
    record.provenance = {"missing rule": "sha256:unknown"}
    source = tmp_path / "input"
    write_jsonl(source / "unknown.jsonl", [record])
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "--records-from", str(source), "-o", str(out)]) == 1
    error = capsys.readouterr().err
    assert record.id in error and "unknown provision" in error and "missing rule" in error
    assert not out.exists()


def test_external_checks_reject_stale_hash_and_placeholder(examples_dir, tmp_path):
    records = read_records(FIXTURES / "reviews.jsonl")
    stale = deepcopy(records[0])
    stale.id = "stale"
    stale.provenance[stale.citations[0]] = "sha256:stale"
    placeholder = deepcopy(records[0])
    placeholder.id = "placeholder"
    placeholder.reference = "TODO write a complete answer"
    source = tmp_path / "input"
    write_jsonl(source / "records.jsonl", [*records, stale, placeholder])
    result = build(
        [LocalTextAdapter(examples_dir)],
        out_dir=tmp_path / "out",
        record_source=JsonlRecordSource(source),
    )
    assert {r.id for r in result.records} == {r.id for r in records}
    assert result.report.failure_counts()["provenance"] == 1
    assert result.report.failure_counts()["no_placeholders"] == 1
    assert (tmp_path / "out" / "rejected.jsonl").exists()


@pytest.mark.parametrize("split_by", ["time", "group:case_id"])
def test_external_metadata_splits(examples_dir, split_by):
    result = build(
        [LocalTextAdapter(examples_dir)],
        BuildConfig(split_by=split_by, eval_fraction=0.5),
        record_source=JsonlRecordSource(FIXTURES),
    )
    assert {r.split for r in result.records} == {"train", "eval"}
    assert {r.metadata["timestamp"] for r in result.records} == {"2024-01-01", "2025-01-01"}


def test_record_source_invalid_inputs(tmp_path):
    with pytest.raises(SourceError, match="not a directory"):
        list(JsonlRecordSource(tmp_path / "missing").iter_records())
    with pytest.raises(SourceError, match="no JSONL"):
        list(JsonlRecordSource(tmp_path).iter_records())
    (tmp_path / "bad.jsonl").write_text('{"id": "missing-fields"}\n')
    with pytest.raises(SchemaError, match="missing required field"):
        list(JsonlRecordSource(tmp_path).iter_records())
    (tmp_path / "bad.jsonl").write_text("not JSON\n")
    with pytest.raises(SchemaError, match="bad.jsonl:1: invalid JSON"):
        list(JsonlRecordSource(tmp_path).iter_records())


def test_duplicate_ids_across_files(tmp_path):
    record = read_records(FIXTURES / "reviews.jsonl")[0]
    write_jsonl(tmp_path / "a.jsonl", [record])
    write_jsonl(tmp_path / "b.jsonl", [record])
    with pytest.raises(SchemaError, match="duplicate record id"):
        list(JsonlRecordSource(tmp_path).iter_records())


def test_empty_external_records_fail_without_generation(examples_dir, tmp_path):
    (tmp_path / "empty.jsonl").write_text("\n")
    with pytest.raises(EmptyOutputError, match="no external records"):
        build([LocalTextAdapter(examples_dir)], record_source=JsonlRecordSource(tmp_path))


def test_custom_protocol_source(examples_dir):
    class Reviews:
        def iter_records(self):
            yield from read_records(FIXTURES / "reviews.jsonl")

    result = build([LocalTextAdapter(examples_dir)], record_source=Reviews())
    assert len(result.records) == 2
    assert all(r.metadata["origin"] == {"type": "external"} for r in result.records)


def test_external_labels_use_strictest_cited_position(examples_dir):
    provisions = list(LocalTextAdapter(examples_dir).provisions())
    provisions[0].position = "ships"
    provisions[1].position = "fetch-for-user"
    provisions[1].language = "en"
    provisions[1].translation = True

    class Corpus:
        def provisions(self):
            return provisions

    class Reviews:
        def iter_records(self):
            record = read_records(FIXTURES / "reviews.jsonl")[0]
            record.citations = [p.citation for p in provisions[:2]]
            record.provenance = {p.citation: p.content_hash for p in provisions[:2]}
            record.metadata["position"] = "ships"
            yield record

    record = build([Corpus()], record_source=Reviews()).records[0]
    assert record.metadata["position"] == "fetch-for-user"
    assert record.metadata["language"] == "en"
    assert record.metadata["translation"] is True


def test_external_grounding_threshold_applies(examples_dir, tmp_path):
    record = read_records(FIXTURES / "reviews.jsonl")[0]
    record.reference = "Unrelated astronauts explore distant galaxies."
    write_jsonl(tmp_path / "records.jsonl", [record])
    with pytest.raises(EmptyOutputError, match="all 1 external record.*grounded"):
        build(
            [LocalTextAdapter(examples_dir)],
            BuildConfig(grounding_thresholds={"human": 0.9}),
            record_source=JsonlRecordSource(tmp_path),
        )


@pytest.mark.parametrize("field,value", [("generator", None), ("provenance", None)])
def test_invalid_field_types_report_schema_error(tmp_path, field, value):
    record = read_records(FIXTURES / "reviews.jsonl")[0].to_dict()
    record[field] = value
    write_jsonl(tmp_path / "bad.jsonl", [record])
    with pytest.raises(SchemaError, match="bad.jsonl: invalid record field type"):
        list(JsonlRecordSource(tmp_path).iter_records())
