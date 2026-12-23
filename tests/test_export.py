import ast
import csv
import dataclasses
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

from regllm.export import ALIASES, TARGETS, ExportError, export, get_target
from regllm.export.preference import preference_pairs, reverse_verdict
from regllm.pipeline import build
from regllm.sources import LocalTextAdapter

ROLES = {"system", "user", "assistant"}


@pytest.fixture(scope="module")
def records():
    root = Path(__file__).resolve().parent.parent / "examples" / "corpus"
    return build([LocalTextAdapter(root)]).records


@pytest.fixture(scope="module")
def many_records(records):
    """At least 100 training records, for services with a minimum (Bedrock RFT)."""
    train = [r for r in records if r.split == "train"]
    out = list(records)
    i = 0
    while sum(r.split == "train" for r in out) < 120:
        src = train[i % len(train)]
        out.append(dataclasses.replace(src, id=f"{src.id}-copy{i}"))
        i += 1
    return out


def test_export_warns_about_stale_files_from_earlier_export(records, tmp_path):
    out = tmp_path / "repeat"

    export(records, "trl-sft", out, split="all")
    export(records, "trl-sft", out, split="train")

    ctx = export(records, "trl-sft", out, split="train")
    assert any("eval.jsonl" in w for w in ctx.warnings)


def test_export_same_options_twice_has_no_stale_warning(records, tmp_path):
    out = tmp_path / "same"
    export(records, "trl-sft", out, split="train")
    ctx = export(records, "trl-sft", out, split="train")
    assert not [w for w in ctx.warnings if "earlier export" in w]


def test_export_new_folder_has_no_stale_warning(records, tmp_path):
    ctx = export(records, "trl-sft", tmp_path / "fresh", split="train")
    assert not [w for w in ctx.warnings if "earlier export" in w]


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run(records, target, tmp_path, **kw):
    out = tmp_path / target
    ctx = export(records, target, out, **kw)
    assert (out / "README.md").read_text().startswith("# ")
    return out, ctx


def check_chat(messages, last_role="assistant"):
    assert isinstance(messages, list) and messages
    for m in messages:
        assert set(m) == {"role", "content"}
        assert m["role"] in ROLES and isinstance(m["content"], str) and m["content"]
    assert messages[-1]["role"] == last_role


# ------------------------------------------------------------ cross-cutting


def test_registry_has_every_target():
    expected = {
        "azure-foundry-sft",
        "azure-foundry-dpo",
        "azure-foundry-rft",
        "bedrock-rft",
        "bedrock-nova",
        "bedrock-prompt-completion",
        "vertex-gemini",
        "vertex-gemini-preference",
        "vertex-gemini-rlft",
        "trl-sft",
        "trl-dpo",
        "trl-grpo",
        "together",
        "nebius",
        "axolotl",
        "snowflake",
        "mlflow",
        "pydantic-evals",
    }
    assert set(TARGETS) == expected
    assert get_target("unsloth").name == "axolotl"
    assert get_target("openai-compatible-rft").name == "azure-foundry-rft"
    assert get_target("databricks").name == "mlflow"
    assert get_target("pydantic-ai").name == "pydantic-evals"
    assert not set(ALIASES) & set(TARGETS)


def test_unknown_target_and_bad_split(records, tmp_path):
    with pytest.raises(ExportError, match="unknown export target"):
        export(records, "nope", tmp_path)
    with pytest.raises(ExportError, match="split"):
        export(records, "trl-sft", tmp_path, split="test")


@pytest.mark.parametrize("target", sorted(TARGETS))
def test_split_rule_and_provenance(target, many_records, tmp_path):
    out, _ = run(many_records, target, tmp_path)
    by_id = {r.id: r for r in many_records}
    prov = rows(out / "provenance.jsonl")
    assert prov
    for p in prov:
        rec = by_id[p["regllm_id"]]
        assert p["split"] == rec.split
        assert p["citations"] == rec.citations and p["provenance"] == rec.provenance
        name = Path(p["file"]).name
        if "train" in name:
            assert rec.split == "train", (target, name)
        else:
            assert "eval" in name or "validation" in name, name
            assert rec.split == "eval", (target, name)
        # The sidecar points at a real line of the written file.
        if target == "pydantic-evals":
            cases = json.loads((out / p["file"]).read_text(encoding="utf-8"))["cases"]
            assert cases[p["line"] - 1]["name"] == rec.id
            assert p["json_pointer"] == f"/cases/{p['line'] - 1}"
        else:
            assert len(rows(out / p["file"])) >= p["line"]


def test_provenance_wraps_string_source_url(records):
    import dataclasses

    from regllm.export.base import provenance_fields

    (rec, *_) = records
    url = "https://www.ecfr.gov/current/title-17/section-240.15c3-1"
    with_str = dataclasses.replace(rec, metadata={**rec.metadata, "source_urls": url})
    assert provenance_fields(with_str)["source_urls"] == [url]
    with_list = dataclasses.replace(rec, metadata={**rec.metadata, "source_urls": [url]})
    assert provenance_fields(with_list)["source_urls"] == [url]
    with_none = dataclasses.replace(rec, metadata={**rec.metadata, "source_urls": None})
    assert provenance_fields(with_none)["source_urls"] == []


@pytest.mark.parametrize("target", sorted(set(TARGETS) - {"mlflow", "pydantic-evals"}))
def test_split_train_writes_no_eval_files(target, many_records, tmp_path):
    out, ctx = run(many_records, target, tmp_path, split="train")
    data = [p for p in ctx.written if p.suffix in (".jsonl", ".csv")]
    assert data
    for p in data:
        if p.name != "provenance.jsonl":
            assert "eval" not in p.name and "validation" not in p.name, p
    assert {p["split"] for p in rows(out / "provenance.jsonl")} == {"train"}


# ------------------------------------------------------------- per target


def test_azure_sft(records, tmp_path):
    out, _ = run(records, "azure-foundry-sft", tmp_path)
    train = rows(out / "train.jsonl")
    assert len(train) == sum(r.split == "train" for r in records)
    for row in train + rows(out / "validation.jsonl"):
        assert set(row) == {"messages"}
        check_chat(row["messages"])


def test_azure_dpo(records, tmp_path):
    out, _ = run(records, "azure-foundry-dpo", tmp_path)
    for row in rows(out / "train.jsonl"):
        assert set(row) == {"input", "preferred_output", "non_preferred_output"}
        check_chat(row["input"]["messages"], last_role="user")
        (good,) = row["preferred_output"]
        (bad,) = row["non_preferred_output"]
        assert good["role"] == bad["role"] == "assistant"
        assert good["content"][:2] != bad["content"][:2]


def test_azure_rft_files(records, tmp_path):
    out, _ = run(records, "azure-foundry-rft", tmp_path)
    for row in rows(out / "train.jsonl"):
        check_chat(row["messages"], last_role="user")
        assert {"reference", "citations", "task"} <= set(row)
    grader = json.loads((out / "grader.json").read_text())
    assert grader["type"] == "python" and "def grade(sample, item)" in grader["source"]
    assert len(grader["source"].encode()) < 256_000
    sm = json.loads((out / "grader_score_model.json").read_text())
    assert sm["type"] == "score_model" and sm["range"] == [0, 1]
    assert "{{ sample.output_text }}" in sm["input"][1]["content"]


def test_bedrock_rft_limits(records, many_records, tmp_path):
    with pytest.raises(ExportError, match="at least 100"):
        export(records, "bedrock-rft", tmp_path / "small")
    ctx = export(records, "bedrock-rft", tmp_path / "forced", ignore_limits=True)
    assert any("at least 100" in w for w in ctx.warnings)
    out, _ = run(many_records, "bedrock-rft", tmp_path)
    train = rows(out / "train.jsonl")
    assert 100 <= len(train) <= 20_000
    for row in train:
        check_chat(row["messages"], last_role="user")
        assert set(row["reference_answer"]) == {"reference", "citations", "task"}
        assert row["domain"] and row["task_id"] == row["id"]
    for name in ("handler.py", "rlaif_handler.py", "regllm_scoring.py"):
        assert (out / "lambda_grader" / name).is_file()


def test_bedrock_nova(records, tmp_path):
    out, _ = run(records, "bedrock-nova", tmp_path)
    for row in rows(out / "sft_train.jsonl"):
        assert row["schemaVersion"] == "bedrock-conversation-2024"
        assert row["system"][0]["text"]
        roles = [m["role"] for m in row["messages"]]
        assert roles[0] == "user" and roles[-1] == "assistant"
        for m in row["messages"]:
            assert [set(b) for b in m["content"]] == [{"text"}]
    for row in rows(out / "dpo_train.jsonl"):
        last = row["messages"][-1]
        assert last["role"] == "assistant" and "content" not in last
        labels = [c["preferenceLabel"] for c in last["candidates"]]
        assert labels == ["preferred", "non-preferred"]


def test_bedrock_prompt_completion(records, tmp_path):
    out, ctx = run(records, "bedrock-prompt-completion", tmp_path)
    for row in rows(out / "train.jsonl"):
        assert set(row) == {"prompt", "completion"} and row["prompt"] and row["completion"]
    assert any("100 to 10,000" in w for w in ctx.warnings)


def test_vertex_sft(records, tmp_path):
    out, _ = run(records, "vertex-gemini", tmp_path)
    for row in rows(out / "train.jsonl"):
        assert row["systemInstruction"]["parts"][0]["text"]
        roles = [c["role"] for c in row["contents"]]
        assert set(roles) <= {"user", "model"} and roles[-1] == "model"


def test_vertex_preference(records, tmp_path):
    out, _ = run(records, "vertex-gemini-preference", tmp_path)
    for row in rows(out / "train.jsonl"):
        assert row["contents"][-1]["role"] == "user"
        assert [c["score"] for c in row["completions"]] == [1, 0]
        assert all(c["completion"]["role"] == "model" for c in row["completions"])


def test_vertex_rlft(records, tmp_path):
    out, _ = run(records, "vertex-gemini-rlft", tmp_path)
    for row in rows(out / "train.jsonl"):
        assert row["contents"][-1]["role"] == "user"
        refs = row["references"]
        assert all(isinstance(v, str) for v in refs.values())
        assert json.loads(refs["citations"])
    assert (out / "reward.py").is_file() and (out / "cloud_run" / "main.py").is_file()


def test_trl_files(records, tmp_path):
    out, _ = run(records, "trl-sft", tmp_path)
    for row in rows(out / "train.jsonl"):
        check_chat(row["messages"])
    out, _ = run(records, "trl-dpo", tmp_path)
    for row in rows(out / "train.jsonl"):
        assert set(row) == {"prompt", "chosen", "rejected"}
        check_chat(row["prompt"], last_role="user")
        check_chat(row["chosen"])
        check_chat(row["rejected"])
    out, _ = run(records, "trl-grpo", tmp_path)
    for row in rows(out / "train.jsonl"):
        check_chat(row["prompt"], last_role="user")
        assert isinstance(row["citations"], list) and row["reference"] and row["task"]


def test_together(records, tmp_path):
    out, _ = run(records, "together", tmp_path)
    for row in rows(out / "sft_train.jsonl"):
        check_chat(row["messages"])
    for row in rows(out / "dpo_train.jsonl"):
        assert set(row) == {"input", "preferred_output", "non_preferred_output"}
        assert len(row["preferred_output"]) == len(row["non_preferred_output"]) == 1


def test_together_without_verdicts_writes_sft_only(records, tmp_path):
    qa = [r for r in records if r.task != "compliance_check"]
    out, ctx = run(qa, "together", tmp_path)
    assert (out / "sft_train.jsonl").is_file() and not (out / "dpo_train.jsonl").exists()
    assert any("no preference files" in w for w in ctx.warnings)


def test_dpo_without_verdicts_fails(records, tmp_path):
    qa = [r for r in records if r.task != "compliance_check"]
    with pytest.raises(ExportError, match="nothing to export"):
        export(qa, "trl-dpo", tmp_path)


def test_nebius(records, tmp_path):
    out, _ = run(records, "nebius", tmp_path)
    for row in rows(out / "train.jsonl"):
        check_chat(row["messages"])


def test_axolotl(records, tmp_path):
    out, _ = run(records, "unsloth", tmp_path)
    cfg = yaml.safe_load((out / "axolotl.yml").read_text())
    (ds,) = cfg["datasets"]
    assert ds["type"] == "chat_template" and ds["path"] == "train.jsonl"
    assert ds["field_messages"] == "messages"
    assert cfg["test_datasets"][0]["path"] == "eval.jsonl"
    assert "FastLanguageModel" in (out / "README.md").read_text()


def test_snowflake(records, tmp_path):
    out, _ = run(records, "snowflake", tmp_path)
    with (out / "train.csv").open(newline="") as fh:
        table = list(csv.DictReader(fh))
    assert len(table) == sum(r.split == "train" for r in records)
    assert all(row["prompt"] and row["completion"] for row in table)
    assert json.loads(table[0]["citations"])
    readme = (out / "README.md").read_text()
    assert "SNOWFLAKE.CORTEX.FINETUNE" in readme and "Q1 2027" in readme
    assert (out / "cortex_training" / "reward.py").is_file()


def test_mlflow(records, tmp_path):
    out, _ = run(records, "mlflow", tmp_path)
    data = rows(out / "eval_mlflow.jsonl")
    assert len(data) == sum(r.split == "eval" for r in records)
    for row in data:
        check_chat(row["inputs"]["messages"], last_role="user")
        assert {"reference", "citations", "task"} <= set(row["expectations"])
    with pytest.raises(ExportError, match="eval records"):
        export(records, "mlflow", tmp_path / "t", split="train")


def test_pydantic_evals(records, tmp_path):
    out, _ = run(records, "pydantic-evals", tmp_path)
    dataset = json.loads((out / "eval_dataset.json").read_text(encoding="utf-8"))
    assert dataset["evaluators"] == ["RegllmScore"]
    expected = [r for r in records if r.split == "eval"]
    assert len(dataset["cases"]) == len(expected)
    provenance = rows(out / "provenance.jsonl")
    assert len(provenance) == len(expected)
    for i, (case, record, proof) in enumerate(
        zip(dataset["cases"], expected, provenance, strict=True)
    ):
        assert case["name"] == record.id
        assert case["inputs"]["messages"] == record.messages
        check_chat(case["inputs"]["messages"], last_role="user")
        assert case["expected_output"] == record.reference
        assert case["metadata"] == {
            "reference": record.reference,
            "citations": record.citations,
            "task": record.task,
            "regllm_id": record.id,
        }
        assert proof["regllm_id"] == record.id and proof["citations"] == record.citations
        assert proof["file"] == "eval_dataset.json" and proof["line"] == i + 1
        assert proof["json_pointer"] == f"/cases/{i}"
    assert (out / "regllm_pydantic_evals.py").is_file()
    target = tmp_path / "train"
    with pytest.raises(ExportError, match="eval records"):
        export(records, "pydantic-evals", target, split="train")
    assert not list(target.glob("eval_dataset.json"))


# ------------------------------------------------------------ preferences


def test_reversed_verdict_is_the_twin_reference(records):
    checks = [r for r in records if r.task == "compliance_check"]
    refs = {r.reference for r in checks}
    pairs, skipped = preference_pairs(checks)
    assert pairs and skipped == 0
    twins = [p for p in pairs if p.rejected in refs]
    assert twins, "template twins should match the reversed verdict exactly"
    for p in pairs:
        assert reverse_verdict(p.rejected) == p.chosen


def test_reverse_verdict_without_verdict():
    assert reverse_verdict("12 CFR 1005.2 provides as follows") is None


@pytest.mark.parametrize(
    ("reference", "rest"),
    [
        ("Yes, 17 CFR 240.10b-5 prohibits it.", "17 CFR 240.10b-5 prohibits it."),
        ("Yes. The rule applies.", "The rule applies."),
        ("YES. The rule applies.", "The rule applies."),
        ("Yes The rule applies.", "The rule applies."),
        ("Yes; see 12 CFR 1005.2.", "see 12 CFR 1005.2."),
        ("Yes - the rule applies.", "the rule applies."),
        ("Yes\u2014the rule applies.", "the rule applies."),
        ("Yes, -5% is the floor.", "-5% is the floor."),
        ("No, the firm need not report.", "the firm need not report."),
        ("No: the rule does not apply.", "the rule does not apply."),
        ("no! \u2013 the rule does not apply.", "the rule does not apply."),
        ("No, The statement reverses the requirement. See Art. 5.", "See Art. 5."),
    ],
)
def test_reverse_verdict_drops_the_old_punctuation(reference, rest):
    said_yes = reference.lower().startswith("yes")
    opening = "No. The statement reverses the requirement. " if said_yes else "Yes. "
    assert reverse_verdict(reference) == opening + rest


def test_export_has_no_heavy_imports():
    assert "pyarrow" not in sys.modules and "mlflow" not in sys.modules


@pytest.mark.parametrize("target", ["trl-sft", "trl-dpo", "trl-grpo"])
@pytest.mark.parametrize("split", ["train", "eval", "all"])
def test_trl_readme_uses_only_exported_splits(target, split, records, tmp_path):
    out, _ = run(records, target, tmp_path, split=split)
    readme = (out / "README.md").read_text()
    snippet = re.search(r"```python\n(.*?)```", readme, re.DOTALL).group(1)
    tree = ast.parse(snippet)
    loader = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "load_dataset"
    )
    files = ast.literal_eval(next(arg.value for arg in loader.keywords if arg.arg == "data_files"))
    expected = {"train": "train.jsonl", "test": "eval.jsonl"}
    if split != "all":
        expected = {
            key: name
            for key, name in expected.items()
            if key == ("train" if split == "train" else "test")
        }
    assert files == expected
    assert all((out / name).is_file() for name in files.values())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "data"
        ):
            assert ast.literal_eval(node.slice) in files
    assert ("trainer.train()" in snippet) == ("train" in files)
    if target in {"trl-sft", "trl-dpo"}:
        assert ("eval_dataset=" in snippet) == (split == "all")
