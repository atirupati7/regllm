"""Chat-format targets: TRL (SFT, DPO, GRPO), Together AI, Nebius, Axolotl / Unsloth.

The TRL formats are also what Gemma cookbook recipes, NeMo Customizer DPO
(``prompt``/``chosen``/``rejected``), Databricks AI Runtime, Snowflake Cortex
Training and Red Hat training_hub consume.

Docs (checked 2026-12-20):
* TRL dataset formats: https://huggingface.co/docs/trl/main/en/dataset_formats
* TRL GRPO rewards: https://huggingface.co/docs/trl/main/en/grpo_trainer
* Together SFT: https://docs.together.ai/docs/fine-tuning-data-preparation
* Together DPO: https://docs.together.ai/docs/preference-fine-tuning
* Nebius Token Factory: https://docs.tokenfactory.nebius.com/fine-tuning/how-to-fine-tune
* Axolotl: https://docs.axolotl.ai/docs/dataset-formats/conversation.html
* Unsloth: https://unsloth.ai/docs/basics/chat-templates
"""

from __future__ import annotations

import json

from regllm.export.base import (
    ExportContext,
    Target,
    chat_messages,
    citation_note,
    prompt_messages,
    require_rows,
    split_file_names,
)
from regllm.export.grader_files import trl_reward_source
from regllm.export.preference import openai_dpo_row, write_pair_files

EVAL_STEP = """## Evaluate

Generate answers for the eval records, save them as
`{"id": "<regllm_id>", "answer": "..."}` lines and run
`regllm eval predictions.jsonl --records records.jsonl`.
"""

DPO_NOTE = (
    "Preference rows come only from Yes/No compliance checks. `chosen` is the "
    "regllm reference; `rejected` is the same answer with the verdict reversed "
    "(the reference of the record's twin question), so both cite and quote the "
    "same provision and differ only in the verdict."
)


def write_messages(ctx: ExportContext, target: str, train: str, eval_: str) -> list[str]:
    names = []
    for split, name in split_file_names(ctx, train, eval_):
        recs = ctx.records_for(split)
        ctx.write_jsonl(name, ({"messages": chat_messages(r)} for r in recs), recs)
        names.append(name)
    require_rows(ctx, target, len(names))
    return names


def _files(names: list[str]) -> str:
    return ", ".join(f"`{n}`" for n in names)


def _trl_data_files(names: list[str]) -> str:
    return json.dumps(
        {
            key: name
            for key, name in (("train", "train.jsonl"), ("test", "eval.jsonl"))
            if name in names
        }
    )


def _trl_example(names: list[str], kind: str, config_args: str) -> str:
    lines = ["from datasets import load_dataset"]
    has_train = "train.jsonl" in names
    if has_train:
        lines.append(f"from trl import {kind}Config, {kind}Trainer")
        if kind == "GRPO":
            lines.append("from reward import regllm_reward")
    lines.extend(["", f'data = load_dataset("json", data_files={_trl_data_files(names)})'])
    if has_train:
        lines.extend(
            [
                f"trainer = {kind}Trainer(",
                '    model="Qwen/Qwen2.5-0.5B-Instruct",',
            ]
        )
        if kind == "GRPO":
            lines.append("    reward_funcs=regllm_reward,")
        lines.append('    train_dataset=data["train"],')
        if kind != "GRPO" and "eval.jsonl" in names:
            lines.append('    eval_dataset=data["test"],')
        lines.extend([f"    args={kind}Config({config_args}),", ")", "trainer.train()"])
    snippet = "```python\n" + "\n".join(lines) + "\n```"
    if not has_train:
        snippet += (
            '\n\nOnly evaluation records were exported. Use `data["test"]` for evaluation; '
            "export `--split train` or `--split all` to get a training example."
        )
    return snippet


# ------------------------------------------------------------------------ TRL


def write_trl_sft(ctx: ExportContext) -> None:
    names = write_messages(ctx, "trl-sft", "train.jsonl", "eval.jsonl")
    ctx.finish(
        f"""# TRL supervised fine-tuning (conversational)

Files: {_files(names)} — `{{"messages": [system, user, assistant]}}` per line.
{citation_note()}

{_trl_example(names, "SFT", 'output_dir="regllm-sft", assistant_only_loss=True')}

{EVAL_STEP}"""
    )


def trl_dpo_row(pair) -> dict:
    return {
        "prompt": prompt_messages(pair.record),
        "chosen": [{"role": "assistant", "content": pair.chosen}],
        "rejected": [{"role": "assistant", "content": pair.rejected}],
    }


def write_trl_dpo(ctx: ExportContext) -> None:
    names = write_pair_files(ctx, "trl-dpo", "train.jsonl", "eval.jsonl", trl_dpo_row)
    ctx.finish(
        f"""# TRL direct preference optimization (conversational)

Files: {_files(names)} — `{{"prompt": [...], "chosen": [assistant], "rejected": [assistant]}}`.
{DPO_NOTE} {citation_note()}

The same rows work for NeMo Customizer DPO and other `prompt`/`chosen`/`rejected` trainers.

{_trl_example(names, "DPO", 'output_dir="regllm-dpo", beta=0.1')}

{EVAL_STEP}"""
    )


def trl_grpo_row(record) -> dict:
    return {
        "prompt": prompt_messages(record),
        "reference": record.reference,
        "citations": list(record.citations),
        "task": record.task,
        "regllm_id": record.id,
    }


def write_trl_grpo(ctx: ExportContext) -> None:
    names = []
    for split, name in split_file_names(ctx, "train.jsonl", "eval.jsonl"):
        recs = ctx.records_for(split)
        ctx.write_jsonl(name, (trl_grpo_row(r) for r in recs), recs)
        names.append(name)
    require_rows(ctx, "trl-grpo", len(names))
    ctx.write_text("reward.py", trl_reward_source(ctx.verdict_gate))
    ctx.finish(
        f"""# TRL GRPO with the regllm reward

| File | What it is |
| --- | --- |
| {_files(names)} | Prompt-only rows (`prompt` as chat messages) plus `reference`, `citations`, `task`, `regllm_id` columns |
| `reward.py` | `regllm_reward(completions, **kwargs) -> list[float]`: the regllm scoring core, standard library only |
| `provenance.jsonl` | One line per row: file, line, citations, provenance hashes, source URLs |

TRL passes the extra dataset columns to the reward function as keyword
arguments; `regllm_reward` reads `reference`, `citations` and `task` and
returns the regllm score (0 to 1) for each completion. The same reward
function works in other trainers that call TRL-style reward functions
(Gemma cookbook GRPO, Snowflake Cortex Training, Databricks AI Runtime jobs).

{_trl_example(names, "GRPO", 'output_dir="regllm-grpo", max_completion_length=512')}

{EVAL_STEP}"""
    )


# ------------------------------------------------------------------- Together


def write_together(ctx: ExportContext) -> None:
    names = write_messages(ctx, "together", "sft_train.jsonl", "sft_validation.jsonl")
    names += write_pair_files(
        ctx,
        "together (DPO)",
        "dpo_train.jsonl",
        "dpo_validation.jsonl",
        openai_dpo_row,
        required=False,
    )
    has_dpo = "dpo_train.jsonl" in names
    dpo = (
        f"""
### DPO

`dpo_*.jsonl` use Together's preference format
(`input.messages`, `preferred_output`, `non_preferred_output`). {DPO_NOTE}

```bash
tg files upload dpo_train.jsonl
tg fine-tuning create --training-file <dpo-file-id> \\
  --model meta-llama/Meta-Llama-3.1-8B-Instruct-Reference --lora \\
  --training-method dpo --dpo-beta 0.1
```
"""
        if has_dpo
        else ""
    )
    ctx.finish(
        f"""# Together AI fine-tuning

Files: {_files(names)}. {citation_note()}

## Upload and train

```bash
uv tool install "together[cli]"
export TOGETHER_API_KEY=...
```

### SFT

`sft_*.jsonl` are conversational `{{"messages": [...]}}` rows; loss is on the
assistant turn.

```bash
tg files upload sft_train.jsonl
tg files upload sft_validation.jsonl
tg fine-tuning create --training-file <train-file-id> --validation-file <validation-file-id> \\
  --n-evals 1 --model meta-llama/Meta-Llama-3.1-8B-Instruct-Reference --lora
```
{dpo}
GRPO-style post-training on Together runs your own training loop; use
`regllm export --to trl-grpo` for a ready reward function.

{EVAL_STEP}"""
    )


# --------------------------------------------------------------------- Nebius


def write_nebius(ctx: ExportContext) -> None:
    names = write_messages(ctx, "nebius", "train.jsonl", "validation.jsonl")
    ctx.finish(
        f"""# Nebius Token Factory fine-tuning

Files: {_files(names)} — conversational `{{"messages": [...]}}` rows (OpenAI
chat format). {citation_note()}

## Upload and train

```python
import os
from openai import OpenAI

client = OpenAI(base_url="https://api.tokenfactory.nebius.com/v1/",
                api_key=os.environ["NEBIUS_API_KEY"])
train = client.files.create(file=open("train.jsonl", "rb"), purpose="fine-tune")
valid = client.files.create(file=open("validation.jsonl", "rb"), purpose="fine-tune")
job = client.fine_tuning.jobs.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    training_file=train.id,
    validation_file=valid.id,
    hyperparameters={{"n_epochs": 3, "lora": True}},
)
print(job.id, job.status)
```

{EVAL_STEP}"""
    )


# ---------------------------------------------------------- Axolotl / Unsloth

AXOLOTL_YML = """\
# Axolotl config for regllm chat data. Change base_model to the model you tune.
base_model: Qwen/Qwen2.5-7B-Instruct
chat_template: tokenizer_default

datasets:
  - path: {train}
    ds_type: json
    type: chat_template
    field_messages: messages
    message_property_mappings:
      role: role
      content: content
    roles_to_train: ["assistant"]
{test}
output_dir: ./regllm-axolotl
adapter: lora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_linear: true
sequence_len: 4096
sample_packing: false
micro_batch_size: 2
gradient_accumulation_steps: 4
num_epochs: 2
learning_rate: 0.0002
optimizer: adamw_torch
lr_scheduler: cosine
bf16: auto
"""

AXOLOTL_TEST = """\
test_datasets:
  - path: {eval_}
    ds_type: json
    split: train
    type: chat_template
    field_messages: messages
    message_property_mappings:
      role: role
      content: content
"""


def write_axolotl(ctx: ExportContext) -> None:
    names = write_messages(ctx, "axolotl", "train.jsonl", "eval.jsonl")
    if "train.jsonl" not in names:
        ctx.warn("axolotl.yml needs train.jsonl; export with --split all or train")
    test = AXOLOTL_TEST.format(eval_="eval.jsonl") if "eval.jsonl" in names else ""
    ctx.write_text("axolotl.yml", AXOLOTL_YML.format(train="train.jsonl", test=test))
    ctx.finish(
        f"""# Axolotl and Unsloth

Files: {_files(names)} — `{{"messages": [system, user, assistant]}}` per line,
and `axolotl.yml` (dataset `type: chat_template`, local paths, LoRA).
{citation_note()}

## Axolotl

```bash
pip install axolotl
axolotl train axolotl.yml
```

## Unsloth

```python
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

model, tokenizer = FastLanguageModel.from_pretrained(
    "unsloth/Qwen2.5-7B-Instruct", max_seq_length=4096, load_in_4bit=True
)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16)
tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

data = load_dataset("json", data_files={{"train": "train.jsonl"}})["train"]
data = data.map(lambda row: {{"text": tokenizer.apply_chat_template(
    row["messages"], tokenize=False, add_generation_prompt=False)}})

trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=data,
    args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=2,
                   gradient_accumulation_steps=4, num_train_epochs=2,
                   learning_rate=2e-4, output_dir="regllm-unsloth"),
)
trainer.train()
```

{EVAL_STEP}"""
    )


TARGETS = [
    Target("trl-sft", "trl", "TRL conversational SFT JSONL (messages)", write_trl_sft),
    Target(
        "trl-dpo", "trl", "TRL DPO JSONL (prompt/chosen/rejected) from verdict pairs", write_trl_dpo
    ),
    Target(
        "trl-grpo",
        "trl",
        "TRL GRPO prompts + reward.py (regllm_reward over the scoring core)",
        write_trl_grpo,
        has_grader=True,
    ),
    Target("together", "together", "Together AI SFT + DPO JSONL", write_together),
    Target(
        "nebius",
        "nebius",
        "Nebius Token Factory SFT JSONL (OpenAI chat format)",
        write_nebius,
    ),
    Target(
        "axolotl",
        "open-weight",
        "Chat JSONL + axolotl.yml + Unsloth snippet",
        write_axolotl,
        aliases=("unsloth",),
    ),
]
