"""Command-line interface: ``regllm fetch | build | validate | stats | export | eval``."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from regllm import __version__
from regllm.checks import GROUNDING_THRESHOLD, run_checks
from regllm.errors import EmptyOutputError, RegllmError
from regllm.evaluate import evaluate
from regllm.export import ALIASES, TARGETS, export
from regllm.generate.templates import ALL_TEMPLATES, TemplateConfig
from regllm.pipeline import PROVISIONS_FILE, RECORDS_FILE, BuildConfig, build
from regllm.records_source import JsonlRecordSource
from regllm.schema import (
    POSITION_WARNING,
    Record,
    iter_jsonl,
    read_provisions,
    read_records,
    record_position,
    write_jsonl,
)
from regllm.sources.base import SourceAdapter
from regllm.sources.http import offline_from_env
from regllm.sources.local import LocalTextAdapter
from regllm.sources.registry import SOURCES, SourceOptions, create_adapter, plugin_packages

SOURCE_HELP = """\
sources (--source NAME), with their redistribution position (docs/legal-positions.md):
  ecfr            ships. US eCFR, public domain.
                  --select title=17,part=240[,section=240.10b-5] (repeatable);
                  optional --date YYYY-MM-DD (default: the title's up-to-date date).
  eurlex          ships. EU acts via CELLAR, reuse under Decision 2011/833/EU.
                  --celex 32022R2554 or a shortcut (DORA, MIFID2, MIFIR, AIACT),
                  repeatable; optional --articles 5,6.
  uk-legislation  ships. legislation.gov.uk, OGL v3.0. --url URL (repeatable);
                  waits --crawl-delay seconds between requests (default 5).
  sg-statutes     ships. Singapore Statutes Online. --act SFA2001; fetches only
                  between 03:00 and 07:00 Singapore Time, or reads --path FILE.
  fca             user-files. FCA Handbook, never fetched. --path FILE_OR_DIR of
                  .txt/.md/.html that you obtained yourself.
  mas             user-files. MAS notices/guidelines, never fetched. --path
                  FILE_OR_DIR; optional --instrument "MAS Notice 626".
 India
  india-code      fetch-for-user. Sections of a central Act from India Code.
                  --act "The Securities and Exchange Board of India Act, 1992"
                  (or its id AC_CEN_...); one request every 2 seconds.
  sebi, rbi,      user-files, never fetched. --path FILE_OR_DIR of .txt/.md/.html;
  ifsca           optional --instrument and --url (the page you copied from).
 Brazil (all ships: official acts are not protected, Lei 9.610/1998 art. 8, IV)
  br-planalto     laws and decrees. --url https://www.planalto.gov.br/... page.
  br-bcb          Banco Central normativos. --act "Resolução BCB 1" (';' for several).
  br-cvm          CVM resolutions from --path .txt/.html you saved (convert PDFs).
 Japan
  jp-egov         ships. e-Gov law API, Japanese text, one provision per article.
                  --act FIEA | BANKING | PSA | INSURANCE | APTCP | law id | exact
                  title (金融商品取引法); optional --articles 24,27-2.
  jp-fsa          ships. FSA notices/guidelines from --path files you saved.
  jp-jlt          user-files. Japanese Law Translation (unofficial) from --path.
 lexcore pinned corpus
  lexcore         lexcore's verbatim corpus from --path (a checkout or its corpus/
                  folder); local files only. ships or user-files per licence.
 United Arab Emirates (Arabic prevails; English recorded as a translation)
  uae-federal     user-files; federal laws from --path. --law-text-ships marks the
                  law's own words 'ships' and strips portal headings and notes
                  (Federal Decree-Law No. 38 of 2021, Art. 3(2)).
  cbuae, dfsa,    user-files, never fetched. --path FILE_OR_DIR.
  difc, adgm
  uae-cma         fetch-for-user. uaecma.gov.ae (formerly SCA) HTML pages, --url.
  vara            fetch-for-user. rulebooks.vara.ae pages, --url (one per section).
 Saudi Arabia (Arabic governs; English recorded as a translation)
  ksa-boe         user-files; laws from --path. --law-text-ships as for uae-federal
                  (Copyright Law, Royal Decree M/41, Art. 4).
  sama            user-files, never fetched. --path FILE_OR_DIR.
  ksa-cma         fetch-for-user. cma.gov.sa HTML pages, --url; convert PDFs to
                  text yourself and pass them with --path.
  --language ar|en|pt|ja sets the language of user files when the script alone
  does not tell (Arabic and Japanese are detected).

Records built from a source that is not 'ships' are for use inside your firm
only; build and export print a warning, and 'regllm stats' counts them.

local files and air-gapped use:
  --path also reads files saved earlier for ecfr (eCFR full-text .xml, needs
  --date), eurlex (CELLAR .xhtml; one file with one --celex, or a directory of
  files named <CELEX>.xhtml), uk-legislation (data.xml files), india-code,
  jp-egov and br-bcb (saved JSON responses), br-planalto, uae-cma, vara and
  ksa-cma (saved pages).
  --offline (or REGLLM_OFFLINE=1) refuses all network access.
network settings: HTTPS_PROXY / HTTP_PROXY / NO_PROXY and SSL_CERT_FILE /
  SSL_CERT_DIR (or REQUESTS_CA_BUNDLE) are honoured.

examples:
  regllm fetch --source ecfr --select title=17,part=240,section=240.10b-5 -o corpus/
  regllm fetch --source eurlex --celex DORA --articles 5,6 -o corpus/
  regllm fetch --source uk-legislation \\
      --url https://www.legislation.gov.uk/ukpga/2000/8/section/19 -o corpus/
  regllm build --offline --source fca --path my-handbook-export/ -o out/
  regllm fetch --source jp-egov --act FIEA --articles 24 -o corpus/
  regllm fetch --source br-bcb --act "Resolução BCB 1" -o corpus/
  regllm build --source uae-federal --path aml-law/ --law-text-ships -o out/
"""


def _source_help(plugins: dict[str, str]) -> str:
    """``SOURCE_HELP``, plus the sources that installed plug-in packages add."""
    if not plugins:
        return SOURCE_HELP
    lines = [f"  {name:<15} from package {package}" for name, package in plugins.items()]
    return "\n".join([SOURCE_HELP, "plug-in sources (docs/sources.md):", *lines, ""])


def _add_source_args(p: argparse.ArgumentParser, required: bool, plugins: dict[str, str]) -> None:
    g = p.add_argument_group("source selection (see 'sources' below)")
    g.add_argument(
        "--source",
        choices=[*SOURCES, *plugins],
        required=required,
        help="named source adapter",
    )
    g.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="SPEC",
        help="ecfr: title=N,part=P[,section=S][,regulator=NAME] (repeatable)",
    )
    g.add_argument("--date", default=None, help="ecfr: point-in-time date YYYY-MM-DD")
    g.add_argument(
        "--celex",
        action="append",
        default=[],
        help="eurlex: CELEX number or shortcut DORA/MIFID2/MIFIR/AIACT (repeatable)",
    )
    g.add_argument(
        "--articles", default="", help="eurlex, jp-egov: comma-separated article numbers to keep"
    )
    g.add_argument(
        "--url",
        action="append",
        default=[],
        help="uk-legislation, br-planalto, uae-cma, vara, ksa-cma: page URL (repeatable); "
        "file sources: the page your copy came from",
    )
    g.add_argument(
        "--crawl-delay",
        type=float,
        default=5.0,
        help="uk-legislation: seconds between requests (default 5; floor 0.2)",
    )
    g.add_argument(
        "--path",
        default=None,
        help="local file or directory: required for file-only sources; saved copies for the others",
    )
    g.add_argument(
        "--act",
        default=None,
        help="sg-statutes: SSO act code (SFA2001); india-code: Act name or id; jp-egov: law "
        "id, title or shortcut; br-bcb: 'Resolução BCB 1'",
    )
    g.add_argument(
        "--instrument",
        default=None,
        help="name of the instrument in your files (optional; detected when possible); "
        "sg-statutes: act title",
    )
    g.add_argument(
        "--language",
        default=None,
        metavar="CODE",
        help="ISO 639-1 language of the text (ar, en, pt, ja); detected from the script "
        "when not given",
    )
    g.add_argument(
        "--law-text-ships",
        action="store_true",
        help="uae-federal, ksa-boe: mark the law's own words 'ships' and strip the "
        "portal's headings and notes (see docs/legal-positions.md)",
    )
    g.add_argument(
        "--user-agent",
        default=None,
        help="HTTP User-Agent for network sources (default identifies regllm)",
    )
    g.add_argument(
        "--offline",
        action="store_true",
        default=offline_from_env(),
        help="never use the network; read only local files (--path). Also set by REGLLM_OFFLINE=1",
    )


def _source_adapter(args: argparse.Namespace) -> SourceAdapter | None:
    if not args.source:
        return None
    options = SourceOptions(
        select=args.select,
        date=args.date,
        celex=args.celex,
        articles=[a for a in args.articles.split(",") if a.strip()],
        url=args.url,
        crawl_delay=args.crawl_delay,
        path=args.path,
        act=args.act,
        instrument=args.instrument,
        user_agent=args.user_agent,
        offline=args.offline,
        language=args.language,
        law_text_ships=args.law_text_ships,
    )
    return create_adapter(args.source, options)


def _warn_position(records: list[Record], action: str) -> None:
    """One warning when any record is not from a ``ships`` source."""
    restricted = Counter(p for p in map(record_position, records) if p != "ships")
    if restricted:
        detail = ", ".join(f"{n} {p}" for p, n in sorted(restricted.items()))
        print(
            f"regllm: warning: {action} {sum(restricted.values())} of {len(records)} records "
            f"from sources that are not 'ships' ({detail}): {POSITION_WARNING}",
            file=sys.stderr,
        )


def _add_grounding_arg(p: argparse.ArgumentParser) -> None:
    defaults = ", ".join(f"{kind}={value:g}" for kind, value in GROUNDING_THRESHOLD.items())
    p.add_argument(
        "--grounding-threshold",
        action="append",
        default=[],
        metavar="KIND=SHARE",
        help="minimum share (0 to 1) of answer words found in the cited text, per generator "
        f"kind; repeatable (defaults: {defaults}; 0 means no minimum)",
    )


def _grounding_thresholds(specs: Sequence[str]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for spec in specs:
        kind, _, value = spec.partition("=")
        try:
            thresholds[kind.strip()] = float(value)
        except ValueError:
            raise ValueError(
                f"--grounding-threshold must be KIND=SHARE, for example human=0.1; got {spec!r}"
            ) from None
    return thresholds


def _format_thresholds(thresholds: dict[str, float]) -> str:
    return ", ".join(f"{kind} {value:g}" for kind, value in thresholds.items())


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="regllm",
        description="Turn regulation into source-traceable training and evaluation records.",
    )
    parser.add_argument("--version", action="version", version=f"regllm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    plugins = plugin_packages()
    source_help = _source_help(plugins)

    f = sub.add_parser(
        "fetch",
        help="fetch provisions from a named source into a JSONL file",
        description="Fetch provisions from a named source and write <out>/<source>.jsonl, "
        "which 'regllm build <out>' can read.",
        epilog=source_help,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_source_args(f, required=True, plugins=plugins)
    f.add_argument("-o", "--out", type=Path, required=True, help="output directory")
    f.add_argument(
        "--overwrite",
        action="store_true",
        help="replace <out>/<source>.jsonl if an earlier fetch wrote it (default: stop)",
    )

    b = sub.add_parser(
        "build",
        help="read provisions from directories and/or a named source and write records",
        epilog=source_help,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    b.add_argument(
        "sources", nargs="*", type=Path, help="directories of provision files (optional)"
    )
    _add_source_args(b, required=False, plugins=plugins)
    b.add_argument(
        "--records-from",
        type=Path,
        metavar="DIR",
        help="read finished records from DIR/*.jsonl instead of running generators; "
        "check citations and provenance against the loaded corpus, then assign splits",
    )
    b.add_argument(
        "-o",
        "--out",
        type=Path,
        required=True,
        help="output directory (records.jsonl, provisions.jsonl, rejected.jsonl)",
    )
    b.add_argument(
        "--templates",
        default=",".join(ALL_TEMPLATES),
        help=f"comma-separated templates (default: {','.join(ALL_TEMPLATES)})",
    )
    b.add_argument(
        "--closed-book", action="store_true", help="leave the provision text out of prompts"
    )
    b.add_argument(
        "--eval-fraction",
        type=float,
        default=None,
        help="share of provisions held out as eval (default: 0.2); with --split-by time, "
        "the share of records after the time cut-off; with --split-by group:<field>, "
        "the share of groups held out; cannot be combined with --split-at",
    )
    b.add_argument(
        "--split-by",
        default="citation",
        metavar="MODE",
        help="how train/eval splits are assigned: citation (default; stable hash per "
        "provision), time (ordered by metadata['timestamp']; records inherit it from the "
        "timestamp of the provisions they cite: no built-in source fills a provision's "
        "timestamp today, local provision files can set it) or "
        "group:<metadata field> (records sharing that value stay in the same split; the "
        "field must already be in metadata; built-in keys are instrument and template). "
        "time and group splits work per record, so the same provision can appear in both "
        "train and eval",
    )
    b.add_argument(
        "--split-at",
        default=None,
        metavar="DATE",
        help="with --split-by time: ISO 8601 date or datetime; records before it are train "
        "and records at or after it are eval",
    )
    b.add_argument(
        "--max-items",
        type=int,
        default=3,
        help="max definition / compliance-check items per provision (default: 3)",
    )
    b.add_argument(
        "--llm-model",
        default=None,
        help="optional litellm model name for scenario enrichment (off by default; "
        "needs the 'llm' extra and may call a paid API)",
    )
    b.add_argument(
        "--llm-max-failures",
        type=int,
        default=None,
        metavar="N",
        help="allow at most N dropped model calls before exiting non-zero; "
        "default: fail only if no model records are kept. Usable records are always written",
    )

    _add_grounding_arg(b)

    v = sub.add_parser("validate", help="run schema and heuristic checks on a records file")
    v.add_argument("records", type=Path, help="records JSONL file or build output directory")
    v.add_argument(
        "--provisions",
        type=Path,
        default=None,
        help="provisions JSONL file or build output directory to verify citations "
        "and provenance against "
        "(default: provisions.jsonl next to the records file, if present)",
    )

    _add_grounding_arg(v)

    s = sub.add_parser("stats", help="summarise a records file")
    s.add_argument("records", type=Path, help="records JSONL file or build output directory")
    s.add_argument("--json", action="store_true", help="print machine-readable JSON")

    targets = sorted([*TARGETS, *ALIASES])
    e = sub.add_parser(
        "export",
        help="write records in the format of a fine-tuning service",
        description="Targets: "
        + "; ".join(f"{t.name}: {t.summary}" for t in TARGETS.values())
        + ". See docs/integrations.md.",
    )
    e.add_argument("records", type=Path, help="records JSONL file or build output directory")
    e.add_argument("--to", required=True, choices=targets, metavar="TARGET", help="export target")
    e.add_argument("-o", "--out", type=Path, required=True, help="output directory")
    e.add_argument(
        "--split",
        choices=("train", "eval", "all"),
        default="all",
        help="which split(s) to write; eval records never go into train files (default: all)",
    )
    e.add_argument(
        "--ignore-limits",
        action="store_true",
        help="write files even when the service's documented record limits are not met",
    )
    e.add_argument(
        "--verdict-gate",
        action="store_true",
        help="exported graders score a wrong or missing verdict in a compliance check as 0",
    )

    ev = sub.add_parser("eval", help="score a model's answers against the records")
    ev.add_argument(
        "predictions",
        type=Path,
        help='JSONL of {"id": <record id>, "answer": "..."} rows',
    )
    ev.add_argument("--records", type=Path, required=True, help="records JSONL or build directory")
    ev.add_argument("--json", action="store_true", help="print machine-readable JSON")
    ev.add_argument(
        "--verdict-gate",
        action="store_true",
        help="score a wrong or missing verdict in a compliance check as 0",
    )
    return parser


def _records_path(path: Path) -> Path:
    return path / RECORDS_FILE if path.is_dir() else path


def _check_out_dir(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise RegllmError(f"output path {path} exists and is not a directory")


def _cmd_build(args: argparse.Namespace) -> int:
    if args.eval_fraction is not None and not 0 <= args.eval_fraction < 1:
        raise ValueError(
            f"--eval-fraction must be at least 0 and less than 1, got {args.eval_fraction}"
        )
    _check_out_dir(args.out)
    templates = tuple(t.strip() for t in args.templates.split(",") if t.strip())
    config = BuildConfig(
        templates=TemplateConfig(
            templates=templates,
            include_context=not args.closed_book,
            max_items_per_template=args.max_items,
        ),
        eval_fraction=args.eval_fraction,
        split_by=args.split_by,
        split_at=args.split_at,
        llm_model=args.llm_model,
        llm_max_failures=args.llm_max_failures,
        grounding_thresholds=_grounding_thresholds(args.grounding_threshold),
    )
    adapters: list[SourceAdapter] = [
        LocalTextAdapter(src, exclude=[args.out]) for src in args.sources
    ]
    named = _source_adapter(args)
    if named is not None:
        adapters.append(named)
    if not adapters:
        raise RegllmError("give at least one source directory or --source NAME")
    record_source = JsonlRecordSource(args.records_from) if args.records_from is not None else None
    result = build(adapters, config, out_dir=args.out, record_source=record_source)
    _warn_position(result.records, "built")
    splits = Counter(r.split for r in result.records)
    print(f"provisions: {len(result.provisions)}")
    print(
        f"records:    {len(result.records)} kept, {len(result.report.failed)} rejected "
        f"(train {splits.get('train', 0)}, eval {splits.get('eval', 0)})"
    )
    print(f"grounding:  {_format_thresholds(result.report.grounding_thresholds)}")
    if result.llm_report is not None:
        print(result.llm_report.summary())
    print(f"written to: {result.out_dir}")
    if result.llm_failed:
        reason = (
            "model step kept no records"
            if args.llm_max_failures is None
            else f"model step exceeded --llm-max-failures {args.llm_max_failures}"
        )
        print(f"regllm: error: {reason}; output files were written", file=sys.stderr)
    return int(result.llm_failed)


def _cmd_fetch(args: argparse.Namespace) -> int:
    _check_out_dir(args.out)
    path = args.out / f"{args.source}.jsonl"
    if path.is_file() and not args.overwrite:
        # Count lines without parsing them: the file may be from an older regllm.
        old = sum(1 for line in path.read_bytes().splitlines() if line.strip())
        raise RegllmError(
            f"{path} already exists ({old} provision{'' if old == 1 else 's'} from an earlier "
            "fetch); pass --overwrite to replace it, or use a different -o folder to keep both"
        )
    adapter = _source_adapter(args)
    assert adapter is not None
    warning = getattr(adapter, "redistribution_warning", None)
    if warning:
        print(f"regllm: warning: {warning}", file=sys.stderr)
    provisions = list(adapter.provisions())
    if not provisions:
        raise EmptyOutputError(f"source {args.source!r} returned no provisions")
    write_jsonl(path, provisions)
    print(f"provisions: {len(provisions)}")
    print(f"written to: {path}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    path = _records_path(args.records)
    if not path.is_file():
        raise RegllmError(f"records file not found: {path}")
    records = read_records(path)
    if not records:
        raise EmptyOutputError(f"{path} contains no records")
    prov_path = args.provisions or path.parent / PROVISIONS_FILE
    if args.provisions:
        if prov_path.is_dir():
            prov_path = prov_path / PROVISIONS_FILE
        if not prov_path.is_file():
            raise RegllmError(f"provisions file not found: {prov_path}")
    provisions = read_provisions(prov_path) if prov_path.is_file() else []
    if args.provisions and not provisions:
        raise RegllmError(f"no provisions read from {prov_path}")
    report = run_checks(
        records, provisions, grounding_thresholds=_grounding_thresholds(args.grounding_threshold)
    )
    for record, fails in report.failed:
        for f in fails:
            print(f"FAIL {record.id} [{f.check}] {f.detail}", file=sys.stderr)
    checked = "with provisions" if provisions else "without provisions (citations unverified)"
    print(f"{len(report.passed)}/{report.total} records passed heuristic checks, {checked}")
    return 1 if report.failed else 0


def _jurisdiction_labels(record: Record) -> list[str]:
    """Jurisdictions a record counts under in ``stats``.

    A record may name one jurisdiction or a list of them, and each named
    jurisdiction counts once. Anything else counts as ``unknown``.
    """
    value = record.metadata.get("jurisdiction", "unknown")
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return list(dict.fromkeys(value))
    return ["unknown"]


def _cmd_stats(args: argparse.Namespace) -> int:
    path = _records_path(args.records)
    if not path.is_file():
        raise RegllmError(f"records file not found: {path}")
    records = read_records(path)
    if not records:
        raise EmptyOutputError(f"{path} contains no records")
    stats = {
        "records": len(records),
        "provisions_cited": len({c for r in records for c in r.citations}),
        "by_task": dict(Counter(r.task for r in records).most_common()),
        "by_split": dict(Counter(r.split for r in records).most_common()),
        "by_generator": dict(Counter(r.generator for r in records).most_common()),
        "by_jurisdiction": dict(
            Counter(label for r in records for label in _jurisdiction_labels(r)).most_common()
        ),
        "by_position": {
            p: n for p, n in Counter(record_position(r) for r in records).most_common()
        },
    }
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        for key, value in stats.items():
            if isinstance(value, dict):
                print(f"{key}: " + ", ".join(f"{k}={v}" for k, v in value.items()))
            else:
                print(f"{key}: {value}")
    return 0


def _load_records(path: Path) -> list[Record]:
    path = _records_path(path)
    if not path.is_file():
        raise RegllmError(f"records file not found: {path}")
    records = read_records(path)
    if not records:
        raise EmptyOutputError(f"{path} contains no records")
    return records


def _cmd_export(args: argparse.Namespace) -> int:
    _check_out_dir(args.out)

    if args.out.resolve() == _records_path(args.records).resolve().parent:
        raise RegllmError(
            f"-o {args.out} is the folder that holds the records file; "
            "export into a separate folder, "
            f"for example -o {args.out / 'export' / args.to}"
        )

    records = _load_records(args.records)

    _warn_position(
        [r for r in records if args.split == "all" or r.split == args.split], "exporting"
    )
    ctx = export(
        records,
        args.to,
        args.out,
        split=args.split,
        ignore_limits=args.ignore_limits,
        verdict_gate=args.verdict_gate,
    )
    print(f"target:     {args.to}")
    print(f"written to: {ctx.out_dir}")
    for path in ctx.written:
        print(f"  {path.relative_to(ctx.out_dir)}")
    print(f"next steps: {ctx.out_dir / 'README.md'}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    records = _load_records(args.records)
    if not args.predictions.is_file():
        raise RegllmError(f"predictions file not found: {args.predictions}")
    report = evaluate(records, iter_jsonl(args.predictions), verdict_gate=args.verdict_gate)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    def fmt(v):
        return "-" if v is None else f"{v:.3f}"

    print(f"{'task':<18} {'n':>4} {'score':>7} {'citation':>9} {'grounding':>10} {'verdict':>8}")
    rows = [*report.by_task.items(), ("all", report.overall)]
    for task, m in rows:
        print(
            f"{task:<18} {m['n']:>4} {fmt(m['score']):>7} {fmt(m['citation']):>9} "
            f"{fmt(m['grounding']):>10} {fmt(m['verdict']):>8}"
        )
    if report.missing:
        print(f"note: {report.missing} records in the scored split(s) have no prediction")
    return 0


COMMANDS = {
    "fetch": _cmd_fetch,
    "build": _cmd_build,
    "validate": _cmd_validate,
    "stats": _cmd_stats,
    "export": _cmd_export,
    "eval": _cmd_eval,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (RegllmError, ValueError, OSError) as exc:
        print(f"regllm: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
