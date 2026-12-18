# grok-agent-arena

Compare OpenAI-compatible chat models on the same agent-style tasks, then pick one with a documented score over quality, cost, and latency.

A task passes when the reply satisfies a JSON Schema or a list of required fields. The run also records latency, prompt and completion tokens, and a cost estimated from an editable price table. The router turns those measurements into a score and selects a model. Nothing here is a public leaderboard: quality means "pass rate on the suite you just ran."

The offline demo ships with six original tasks and deterministic scripted replies, so the whole path runs without an API key. Live mode calls any `/chat/completions` server, including xAI at `https://api.x.ai/v1`.

Author: Ryan Yi ([Ryan-Yai](https://github.com/Ryan-Yai)).

## ä¸­æ–‡ç®€ä»‹

grok-agent-arena ç”¨åŒä¸€æ‰¹ä»»åŠ¡æ¯”è¾ƒå…¼å®¹ OpenAI æŽ¥å£çš„æ¨¡åž‹ï¼ŒåŒ…æ‹¬é€šè¿‡ `https://api.x.ai/v1` è°ƒç”¨çš„ Grokã€‚å®ƒè®°å½•å»¶è¿Ÿã€è¾“å…¥å’Œè¾“å‡º tokenã€æŒ‰æœ¬åœ°ä»·ç›®è¡¨ä¼°ç®—çš„è´¹ç”¨ï¼Œä»¥åŠå›žå¤æ˜¯å¦é€šè¿‡ JSON ç»“æž„æ ¡éªŒï¼Œå†æŒ‰è´¨é‡ã€è´¹ç”¨å’Œå»¶è¿Ÿçš„åŠ æƒåˆ†æ•°é€‰æ‹©æ¨¡åž‹ã€‚ä»“åº“è‡ªå¸¦ç¦»çº¿æ¼”ç¤ºï¼Œå›žå¤ã€å»¶è¿Ÿå’Œ token éƒ½æ˜¯é¢„å…ˆå†™å¥½çš„ï¼Œä¸éœ€è¦ API keyã€‚ä¸‹æ–‡è¡¨æ ¼é‡Œçš„æ•°å­—æ¥è‡ªä¸€æ¬¡ç¦»çº¿æ¼”ç¤ºï¼Œä¸æ˜¯å…¬å¼€æ¦œå•ï¼Œä¹Ÿä¸æ˜¯ xAI çš„è´¦å•ã€‚

## Offline demo

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
grok-arena demo
```

That writes `runs/demo/report.json` and `runs/demo/dashboard.html`. Open the HTML file in a browser. It does not load anything from the network.

The same entry point is `python -m grok_agent_arena demo`. Other commands:

```bash
grok-arena route --report runs/demo/report.json --preset quality
grok-arena route --report runs/demo/report.json --preset frugal
grok-arena route --report runs/demo/report.json --preset balanced --category planning
grok-arena dashboard --report runs/demo/report.json
```

Presets:

| Preset | Quality | Cost | Latency | What it emphasizes |
| --- | ---: | ---: | ---: | --- |
| `balanced` | 0.60 | 0.25 | 0.15 | Default. Pass rate still matters most. |
| `quality` | 0.85 | 0.10 | 0.05 | Structured-output pass rate. |
| `frugal` | 0.15 | 0.70 | 0.15 | Estimated cost. |

Weights are divided by their sum before scoring, so `60, 25, 15` is the same policy as `0.60, 0.25, 0.15`.

### What the saved run shows

The figures below are the offline run saved in [`docs/example-report.json`](docs/example-report.json), generated `2026-12-18T05:19:52+00:00`. The dashboard screenshots are that same page. Re-running `grok-arena demo` recomputes the same pass/fail results, scripted latencies, and costs. The harness wall time is the only field that can move by a few milliseconds.

Three scripted stand-ins were compared on the Harbor desk suite. They use model ids you might send to an API. This run did not call `api.x.ai`.

| Model | Pass | Field coverage | Mean latency | Mean prompt tokens | Mean completion tokens | Mean cost | Balanced score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| grok-4 | 6/6 | 100% | 2,020 ms | 815.0 | 276.7 | $0.006595 | 0.644 |
| grok-4-fast | 5/6 | 100% | 758 ms | 636.7 | 196.7 | $0.000226 | 0.808 |
| grok-3-mini | 3/6 | 75% | 492 ms | 483.3 | 90.0 | $0.000190 | 0.700 |

Scores in the table are the report values rounded to three decimals, which is what the CLI and the dashboard show. The unrounded balanced scores are 0.643712, 0.807740, and 0.700000. Dollars in the table are rounded to six places, so `grok-4-fast` shows $0.000226 for a mean of $0.0002256667. Milliseconds are rounded to the nearest millisecond.

On this run:

- **Balanced** selects `grok-4-fast` (0.808).
- **Quality** selects `grok-4` (0.865).
- **Frugal** selects `grok-3-mini` (0.925).

By category, still with balanced weights:

| Category | Chosen | Score | Why |
| --- | --- | ---: | --- |
| extraction | grok-3-mini | 1.000 | Every model passed the only task, so cost and latency decide. |
| classification | grok-3-mini | 1.000 | Same situation. |
| policy | grok-4-fast | 0.926 | grok-3-mini omitted `policy_clause`. |
| planning | grok-4-fast | 0.689 | Pass counts were 3/3, 2/3, and 1/3. |

The four scripted failures:

- `grok-4-fast` on `lisbon-itinerary`: JSON parsed, but `budget_usd` was the string `"148"` instead of a number. Field coverage stays 100% because every required key is present.
- `grok-3-mini` on `refund-policy`: JSON omitted `policy_clause` (coverage 75%).
- `grok-3-mini` on `lisbon-itinerary`: prose, no JSON object.
- `grok-3-mini` on `runbook-trace`: JSON omitted `evidence`.

`grok-4-fast` wrapped one passing reply in a ` ```json ` fence, and `grok-3-mini` put a preamble in front of another. Both still pass, which is the extractor doing its job.

Costs use the sample rates in `src/grok_agent_arena/data/prices.yaml` (USD per 1,000,000 tokens): grok-4 at $3 / $15, grok-4-fast at $0.20 / $0.50, grok-3-mini at $0.30 / $0.50. Those rows are not fetched from xAI and are not an invoice. Replace them before you use a cost for a real decision.

The saved report's harness wall time is 3.86 ms with 8 workers. That clock is the evaluator. Offline latencies above are the scripted values, not measurements of the network. The simulator does not sleep.

![Recommendation, comparison table, and charts](docs/dashboard-overview.png)

![Pass and fail for each task](docs/dashboard-matrix.png)

![Presets, category routes, and the weight sandbox](docs/dashboard-routing.png)

## Routing formula

For each model that still satisfies the constraints:

```text
score(m) = w_quality * pass_rate(m)
         + w_cost * (lowest_cost / cost(m))
         + w_latency * (lowest_latency / latency(m))
```

- `pass_rate` is the fraction of trials whose reply satisfied the contract. Provider errors count as failures.
- `cost` and `latency` are means over calls that returned a completion. A failed call is not treated as free or instant, because that would make outages look cheap.
- `lowest_cost` and `lowest_latency` are the minimums inside the eligible set, not inside the models a constraint already removed. Dropping an expensive model changes everyone else's cost score.
- The cheapest eligible model scores 1 on cost. The fastest scores 1 on latency.
- If the lowest cost is 0, every zero-cost model scores 1 and every positive-cost model scores 0. The same rule applies to latency, so the formula never divides by zero.
- Weights are normalized to sum to 1. Negative weights are rejected.
- Tie break: higher score, then higher pass rate, then lower mean cost, then lower mean latency, then model id A to Z.

Optional constraints, applied before the ratios: `--min-pass-rate`, `--max-cost`, `--max-latency-ms`.

Worked balanced score for `grok-4-fast` on the saved run. The lowest mean cost is $0.000190 and the lowest mean latency is 491.667 ms, both from `grok-3-mini`.

```text
pass rate     = 5/6 = 0.833333
cost score    = 0.000190 / 0.0002256667 = 0.841950
latency score = 491.6667 / 758.3333 = 0.648352
score         = 0.60 * 0.833333 + 0.25 * 0.841950 + 0.15 * 0.648352
              = 0.807740
```

The dashboard rounds 0.807740 to 0.808. The weight sandbox in the page repeats this formula in the browser so you can move the sliders without another process. The saved report remains the source of truth.

## Live API

The client sends `POST {base_url}/chat/completions` with a bearer token. No key is read from the repo, and the CLI does not take a key as an argument, so it does not land in your shell history.

```bash
export XAI_API_KEY="..."          # or ARENA_API_KEY, or OPENAI_API_KEY
export ARENA_BASE_URL="https://api.x.ai/v1"   # this is also the default
grok-arena eval \
  --bundled-tasks \
  --models grok-4-fast \
  --out runs/live
```

Resolution order:

| Setting | Order |
| --- | --- |
| API key | `ARENA_API_KEY`, then `XAI_API_KEY`, then `OPENAI_API_KEY` |
| Base URL | `--base-url`, then `ARENA_BASE_URL`, then `OPENAI_BASE_URL`, then `https://api.x.ai/v1` |

Blank values count as unset. Copy [`.env.example`](.env.example) if you want a reminder of the names. Do not commit a filled-in env file.

Model ids change. Confirm the current list with `GET /v1/models` before a live run. If the response omits `usage`, token counts are estimated at one token per four characters and the trial is marked `usage_estimated`. Latency in live mode is the measured time of the HTTP call.

Point `--base-url` at another OpenAI-compatible server, and pass `--prices` when its rates differ from the sample table. Unknown models use the table's `default` row, and the trial records that the default was used.

```bash
grok-arena eval \
  --tasks my_tasks.yaml \
  --prices my_prices.yaml \
  --models local-model \
  --base-url http://127.0.0.1:11434/v1 \
  --out runs/local
```

`--offline` replays `src/grok_agent_arena/data/demo_scripts.yaml`, or a file you pass with `--scripts`. Scripts are keyed by model id and task id. The simulator ignores the prompt text and the temperature on purpose: editing a prompt without editing the script still replays the old reply, so a demo stays repeatable.

## Architecture

```mermaid
flowchart LR
  suite[Task suite]
  prices[Price table]
  suite --> eval[Thread pool]
  prices --> eval
  eval --> provider{Provider}
  provider --> sim[Simulator]
  provider --> api["POST /chat/completions"]
  eval --> check[JSON extract and schema check]
  check --> report[report.json]
  report --> route[Router]
  report --> page[dashboard.html]
```

One trial:

1. Build a system message, when the task has one, and a user message from the prompt.
2. Call the provider. Live calls run in a thread pool because they wait on the network. One `ProviderError` is recorded and the rest of the batch continues.
3. Pull a JSON value out of a raw document, a fenced block, or the first balanced object or array in prose.
4. Validate with JSON Schema Draft 2020-12, required top-level fields, or both. Coverage is the fraction of those required names that are present and not null.
5. Estimate cost as `(prompt_tokens * input_price + completion_tokens * output_price) / 1_000_000`.
6. Aggregate pass rate, coverage, latency, tokens, and cost per model.
7. Rank the eligible models with the formula above.

The task suite is original copy for this project. A pass is a structural check, not a judgment that the business decision was right, and not a score on a public benchmark.

## Project layout

```text
src/grok_agent_arena/
  cli.py            grok-arena demo, eval, route, dashboard
  evaluate.py       thread pool and per-model aggregates
  route.py          the formula and the three presets
  providers.py      simulator and OpenAI-compatible client
  validate.py       JSON extraction and contract checks
  pricing.py        sample USD table
  dashboard.py      self-contained HTML, inline SVG, no CDN
  data/             Harbor desk tasks, scripts, and prices
tests/              offline unit tests
docs/               screenshots and the example report
```

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests
python -m ruff format --check src tests
```

GitHub Actions runs that on Python 3.11 and 3.12. The tests never call a network API. They cover the price math, JSON extraction, the routing formula including the zero-cost case and constraint re-scoring, scripted failures, a provider error that must not make the mean cost look cheaper, overlapping calls, and the CLI demo.

## License

MIT. See [LICENSE](LICENSE). Copyright 2026 Ryan Yi.
