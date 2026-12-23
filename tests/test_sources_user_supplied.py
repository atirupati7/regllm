"""FCA and MAS adapters read user-supplied files only, plus the source CLI.

The FCA and MAS texts below are illustrative test wording, not regulator
material.
"""

import json

import pytest

import regllm.sources.http as http
from regllm.cli import main
from regllm.errors import SourceError
from regllm.sources import FcaHandbookAdapter, MasAdapter, SourceOptions, create_adapter
from regllm.sources._util import user_files
from regllm.sources.documents import PDF_HELP
from regllm.sources.http import HttpResponse
from regllm.sources.registry import SOURCES
from tests.fakes import FakeFetch, client

FCA_TEXT = """\
# SYSC 6.1 Compliance (illustrative test text)

SYSC 6.1.1R
A firm must establish, implement and maintain adequate policies and procedures
for the purposes described in this test.

SYSC 6.1.2 G
A firm should consider the guidance in this test fixture.

COBS 4.2.1R A firm must ensure that a communication is fair, clear and not misleading
in this illustrative example.
Further text that belongs to COBS 4.2.1R.
"""

FCA_HTML = """<html><head><title>x</title><script>var a = 1;</script></head><body>
<h2>SYSC 10A.1.6 R</h2><p>A firm must record the calls described in this test.</p>
<p>SYSC 10A.1.7 E</p><p>Keeping such records may be relied on as tending to show compliance.</p>
</body></html>"""

MAS_TEXT = """\
MAS Notice 999 (illustrative test text)

1 Introduction
1.1 This Notice applies to every example institution in this test fixture.
1.2 An example institution shall keep records for the period set out in this test.
2 Definitions
2.1 In this Notice, "example" means an illustration used only in tests.
"""


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_user_files_skips_hidden_folders_and_readme(tmp_path):
    for rel in (
        "a.txt",
        ".ipynb_checkpoints/a-checkpoint.txt",
        ".git/x.txt",
        "README.md",
        "Readme.txt",
        "notes/Readme.markdown",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    assert user_files(tmp_path, (".txt", ".md", ".markdown")) == [tmp_path / "a.txt"]


def test_directly_named_readme_is_still_read(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("Notes", encoding="utf-8")
    assert user_files(readme, (".md",)) == [readme]


def test_fca_parses_rule_references(tmp_path):
    write(tmp_path, "sysc.md", FCA_TEXT)
    write(tmp_path, "sysc10a.html", FCA_HTML)
    provs = {p.provision_id: p for p in FcaHandbookAdapter(tmp_path).provisions()}
    assert set(provs) == {
        "SYSC 6.1.1R",
        "SYSC 6.1.2G",
        "COBS 4.2.1R",
        "SYSC 10A.1.6R",
        "SYSC 10A.1.7E",
    }
    rule = provs["SYSC 6.1.1R"]
    assert rule.jurisdiction == "UK" and rule.regulator == "FCA"
    assert rule.instrument == "FCA Handbook, SYSC"
    assert rule.title == "SYSC 6.1.1R (rule)"
    assert rule.text.startswith("A firm must establish")
    assert rule.text_ref == "sysc.md"
    assert rule.source_licence == (
        "FCA Handbook material © Financial Conduct Authority; supplied by the user. "
        "Check the FCA Handbook terms before redistributing."
    )
    assert provs["SYSC 6.1.2G"].title.endswith("(guidance)")
    assert provs["SYSC 10A.1.7E"].title.endswith("(evidential provision)")
    assert "Further text that belongs to COBS 4.2.1R." in provs["COBS 4.2.1R"].text
    assert "var a" not in provs["SYSC 10A.1.6R"].text


def test_fca_duplicate_and_empty(tmp_path):
    write(tmp_path, "a.txt", "SYSC 6.1.1R A firm must do one thing.\n")
    write(tmp_path, "b.txt", "SYSC 6.1.1R A firm must do another thing.\n")
    with pytest.raises(SourceError, match="already read"):
        list(FcaHandbookAdapter(tmp_path).provisions())
    empty = tmp_path / "empty"
    empty.mkdir()
    write(empty, "notes.txt", "Nothing that looks like a rule reference.\n")
    with pytest.raises(SourceError, match="no FCA Handbook references"):
        list(FcaHandbookAdapter(empty).provisions())


def test_mas_parses_numbered_paragraphs(tmp_path):
    write(tmp_path, "notice.txt", MAS_TEXT)
    provs = list(MasAdapter(tmp_path).provisions())
    assert [p.provision_id for p in provs] == [
        "MAS Notice 999, paragraph 1.1",
        "MAS Notice 999, paragraph 1.2",
        "MAS Notice 999, paragraph 2.1",
    ]
    p = provs[1]
    assert p.jurisdiction == "SG" and p.regulator == "MAS"
    assert p.text.startswith("An example institution shall keep records")
    assert p.source_licence == (
        "MAS material © Monetary Authority of Singapore; supplied by the user. "
        "Do not redistribute without MAS permission."
    )
    named = list(MasAdapter(tmp_path / "notice.txt", instrument="MAS Notice 1").provisions())
    assert named[0].provision_id == "MAS Notice 1, paragraph 1.1"


@pytest.mark.parametrize("name", ["fca", "mas"])
def test_user_supplied_sources_never_fetch(tmp_path, name, monkeypatch):
    write(tmp_path, "a.md", FCA_TEXT if name == "fca" else MAS_TEXT)
    fetch = FakeFetch()

    def no_default_fetch(*args, **kwargs):
        raise AssertionError("default network fetcher called")

    monkeypatch.setattr(http, "urllib_fetch", no_default_fetch)
    adapter = create_adapter(name, SourceOptions(path=str(tmp_path)), client=client(fetch))
    assert list(adapter.provisions())
    assert fetch.calls == []
    assert adapter.redistribution_warning


# ---------------------------------------------------------------------------- CLI


@pytest.mark.parametrize(
    "name, warning",
    [("fca", "FCA Handbook terms"), ("mas", "without MAS permission")],
)
def test_cli_warns_about_redistribution(tmp_path, capsys, name, warning):
    src = tmp_path / "src"
    src.mkdir()
    write(src, "a.md", FCA_TEXT if name == "fca" else MAS_TEXT)
    assert main(["fetch", "--source", name, "--path", str(src), "-o", str(tmp_path / "o")]) == 0
    err = capsys.readouterr().err
    assert "warning" in err and warning in err
    rows = [json.loads(x) for x in (tmp_path / "o" / f"{name}.jsonl").read_text().splitlines()]
    assert rows and all(r["source_licence"] for r in rows)
    assert main(["build", "--source", name, "--path", str(src), "-o", str(tmp_path / "b")]) == 0
    err = capsys.readouterr().err
    assert err.count("warning") == 1
    assert "for use inside your firm only, see docs/legal-positions.md" in err


def test_cli_path_folder_skips_hidden_folders_and_readme(tmp_path):
    src = tmp_path / "src"
    (src / ".hidden").mkdir(parents=True)
    (src / ".ipynb_checkpoints").mkdir()
    write(src, "a.md", FCA_TEXT)
    write(src / ".hidden", "a.md", FCA_TEXT)
    write(src / ".ipynb_checkpoints", "a-checkpoint.md", FCA_TEXT)
    write(src, "README.md", "# Handwritten notes, not regulation\n")
    out = tmp_path / "o"
    assert main(["fetch", "--source", "fca", "--path", str(src), "-o", str(out)]) == 0
    rows = [json.loads(x) for x in (out / "fca.jsonl").read_text().splitlines()]
    assert [r["provision_id"] for r in rows] == [
        "SYSC 6.1.1R",
        "SYSC 6.1.2G",
        "COBS 4.2.1R",
    ]


def test_cli_fetch_ecfr_offline(fixtures_dir, tmp_path, monkeypatch, capsys):
    import gzip

    titles = (fixtures_dir / "ecfr_titles.json").read_bytes()
    section = gzip.compress((fixtures_dir / "ecfr_17_240.10b-5.xml").read_bytes())
    fetch = FakeFetch(
        {
            "https://www.ecfr.gov/api/versioner/v1/titles.json": HttpResponse(200, titles),
            "https://www.ecfr.gov/api/versioner/v1/full/": HttpResponse(
                200, section, {"Content-Encoding": "gzip"}
            ),
        }
    )
    monkeypatch.setattr(http, "urllib_fetch", fetch)
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    out = tmp_path / "corpus"
    args = ["fetch", "--source", "ecfr", "--select", "title=17,section=240.10b-5", "-o", str(out)]
    assert main(args) == 0
    (row,) = [json.loads(x) for x in (out / "ecfr.jsonl").read_text().splitlines()]
    assert row["provision_id"] == "17 CFR 240.10b-5"
    assert "warning" not in capsys.readouterr().err
    assert main(["build", str(out), "-o", str(tmp_path / "out")]) == 0


def test_cli_source_needs_its_options(tmp_path, capsys):
    assert main(["fetch", "--source", "ecfr", "-o", str(tmp_path)]) == 1
    assert "--select" in capsys.readouterr().err
    assert main(["build", "-o", str(tmp_path)]) == 1
    assert "--source" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["fetch", "build"])
def test_cli_help_documents_sources(capsys, command):
    with pytest.raises(SystemExit):
        main([command, "--help"])
    out = capsys.readouterr().out
    for name in SOURCES:
        assert name in out
    assert "03:00 and 07:00 Singapore Time" in out


@pytest.mark.parametrize("adapter", [MasAdapter, FcaHandbookAdapter])
@pytest.mark.parametrize("suffix", [".pdf", ".PDF", ".docx", ".DOCX"])
def test_direct_unsupported_user_file_is_rejected(adapter, suffix, tmp_path):
    path = tmp_path / ("notice" + suffix)
    if suffix.lower() == ".pdf":
        path.write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n")
    else:
        path.write_text(MAS_TEXT if adapter is MasAdapter else FCA_TEXT, encoding="utf-8")
    with pytest.raises(SourceError) as exc:
        list(adapter(path).provisions())
    message = str(exc.value)
    assert str(path) in message
    for accepted in (".txt", ".md", ".markdown", ".html", ".htm"):
        assert accepted in message
    if suffix.lower() == ".pdf":
        assert "PDF" in message
        assert PDF_HELP in message


@pytest.mark.parametrize(
    "name,suffixes",
    [
        ("notice.TXT", (".txt",)),
        ("rule.XML", (".xml",)),
        ("record.JSON", (".json",)),
        ("act.XHTML", (".xhtml", ".html", ".xml")),
        ("README.md", (".md",)),
    ],
)
def test_supported_single_file_keeps_caller_suffixes(name, suffixes, tmp_path):
    path = write(tmp_path, name, "synthetic")
    assert user_files(path, suffixes) == [path]
