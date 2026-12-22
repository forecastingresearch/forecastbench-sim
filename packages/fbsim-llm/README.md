# fbsim-llm

LLM forecasters for the ForecastBench-Sim live benchmark:

- `fbsim_llm/prompts.py` turns a published question set (`questions_<date>_fbs.json`) into prompts, and parses the
  answer blocks of a model's replies. It is also the reference for teams who prompt their own models.

## Using the prompt builder alone

`prompts.py` uses the Python standard library only, so a copy of the file runs anywhere:

```sh
python prompts.py questions_2027-02-21_fbs.json --out prompts/ [--per-prompt N] [--overwrite]
```

In this repository, the same file runs as `uv run python -m fbsim_llm.prompts ...`.

The output directory gets one text file per prompt, `<world_id>.<binary|numeric>.<NN>.txt`, and `index.jsonl`,
one line per prompt with `file`, `world_id`, `source`, `question_type`, `question_ids` (in prompt order) and, for
numeric prompts, `quantile_levels`. The answer line `Qn` belongs to the n-th id. To read a reply back:

```python
from prompts import parse_reply  # or: from fbsim_llm.prompts import parse_reply

parse_reply(reply_text, index_line)  # {id: probability} or {id: [quantiles in quantile_levels order]}
```

The last answer block with answers wins. Small deviations are accepted, such as bold text, bullets, `p10: 5` or
"65%". Missing and invalid answers are left out: a probability outside [0, 1], quantiles out of order, or anything
that is not plainly one number (`1/3`, `1 in 20`, `0.6-0.7`, `45k`).

## Prompts

Each prompt is a single user message about one world report and one question type. A group larger than the
per-prompt cap (default 50 binary, 20 numeric) is split evenly. Binary questions are ordered by horizon, numeric
questions by template, then horizon; ties by id. Conditional questions are skipped for now. A prompt has:

1. An intro: the forecaster persona and task, a line saying the questions are about a simulation that is run
   forward many times and that a forecast is about one such run picked at random, the source's `source_intro`, and that forecasts are scored with a proper
   scoring rule, named generically so the prompts stay valid if the scoring changes.
2. `## World report` and the report.
3. `## Questions`, each as `N. <question>` with an indented `Resolution criteria:` line, plus `Background:` when
   there is one and the unit and bounds for numeric questions.
4. The answer format. The model may reason first but must end with

   ```
   <<<PROBABILITIES>>>
   Q1: 0.65
   <<<END>>>
   ```

   or, for numeric questions, a `<<<PERCENTILES>>>` block of `Q1: p10=..., p25=..., p50=..., p75=..., p90=...`
   lines named after the question's `quantile_levels`.
