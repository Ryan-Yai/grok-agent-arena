"""Render a self-contained HTML dashboard from a report dict.

The page does not load remote fonts, scripts, or images, so it opens from
disk during an offline demo. Charts are inline SVG. The weight sandbox
repeats the routing formula in the browser; the saved scores in the report
remain the source of truth.
"""

from __future__ import annotations

import html
import json

from grok_agent_arena.format import (
    format_cost,
    format_ms,
    format_pass,
    format_percent,
    format_score,
    format_tokens,
)

_COLORS = ("#1c1915", "#1c6b46", "#8d4f24", "#2c3d55", "#6d3a55", "#3e5c4e")


def render_dashboard(report: dict[str, object]) -> str:
    data = _json_for_script(_sandbox_payload(report))
    body = "\n".join(
        [
            _header(report),
            _hero(report),
            _stats(report),
            _comparison(report),
            _charts(report),
            _matrix(report),
            _policy(report),
            _prices(report),
            _replies(report),
            _footer(report),
        ]
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Arena report 路 grok-agent-arena</title>
<style>
{CSS}
</style>
</head>
<body>
<div class="stripe"></div>
<div class="wrap">
{body}
</div>
<script type="application/json" id="arena-data">{data}</script>
<script>
{JS}
</script>
</body>
</html>
"""


def _header(report: dict[str, object]) -> str:
    mode = str(report["mode"])
    badge = "Offline demo" if mode == "offline" else "Live API"
    suite = _mapping(report["suite"])
    return f"""
<header class="top">
  <div class="brand">
    {_logo()}
    <div>
      <strong>Arena</strong>
      <span>grok-agent-arena {esc(report["project_version"])}</span>
    </div>
  </div>
  <div class="top-meta sans">
    <span class="badge {esc(mode)}">{badge}</span>
    <span>{esc(suite["task_count"])} tasks 路 {esc(len(_models(report)))} models</span>
  </div>
</header>
<p class="lede">{esc(suite["description"])}</p>
"""


def _hero(report: dict[str, object]) -> str:
    decision = _mapping(_routing(report)["balanced"])
    if not decision.get("ok"):
        title = "No eligible model"
        detail = esc(decision.get("error") or "Every model was rejected.")
        meta = ""
    else:
        chosen = str(decision["chosen"])
        aggregate = _aggregate_for(report, chosen)
        title = esc(chosen)
        detail = _blurb(report)
        meta = f"""
    <dl class="hero-metrics">
      <div><dt>Score</dt><dd class="num">{esc(format_score(_float(decision.get("score"))))}</dd></div>
      <div><dt>Pass rate</dt><dd class="num">{esc(_pass_label(aggregate))}</dd></div>
      <div><dt>Mean cost</dt><dd class="num">{esc(format_cost(_optional_float(aggregate, "mean_cost_usd")))}</dd></div>
      <div><dt>Mean latency</dt><dd class="num">{esc(format_ms(_optional_float(aggregate, "mean_latency_ms")))}</dd></div>
    </dl>"""
    body = f"""
<section id="overview" class="hero">
  <p class="kicker"><span>01</span> Recommendation</p>
  <p class="eyebrow sans">Balanced policy</p>
  <h1>{title}</h1>
  <p class="blurb">@@BLURB@@</p>
  {meta}
  <p class="note">{esc(_latency_note(report))}</p>
</section>
"""
    return body.replace("@@BLURB@@", detail)


def _stats(report: dict[str, object]) -> str:
    aggregates = _rows(report["aggregates"])
    best = sorted(aggregates, key=lambda row: (-_float(row["pass_rate"]), str(row["model"])))[0]
    priced = [row for row in aggregates if row.get("mean_cost_usd") is not None]
    if priced:
        cheapest = sorted(priced, key=lambda row: (_float(row["mean_cost_usd"]), str(row["model"])))
        cheap_value = format_cost(_float(cheapest[0]["mean_cost_usd"]))
        cheap_note = str(cheapest[0]["model"])
    else:
        cheap_value = "n/a"
        cheap_note = "No successful calls"
    suite = _mapping(report["suite"])
    cards = [
        ("Models", str(len(_models(report))), "Same tasks for each"),
        ("Tasks", str(suite["task_count"]), str(suite["name"])),
        ("Highest pass rate", format_percent(_float(best["pass_rate"])), str(best["model"])),
        ("Lowest mean cost", cheap_value, cheap_note),
    ]
    body = "\n".join(
        '<article class="stat">'
        f"<p>{esc(label)}</p><strong>{esc(value)}</strong><span>{esc(note)}</span>"
        "</article>"
        for label, value, note in cards
    )
    return f'<section class="stats">{body}</section>'


def _comparison(report: dict[str, object]) -> str:
    decision = _mapping(_routing(report)["balanced"])
    scores = {str(row["model"]): row for row in _rows(decision.get("scores"))}
    chosen = str(decision.get("chosen") or "")
    body = []
    for aggregate in _rows(report["aggregates"]):
        model = str(aggregate["model"])
        score = scores.get(model, {}).get("score")
        mark = " chosen" if model == chosen else ""
        route = '<span class="route-tag">Route</span>' if model == chosen else ""
        cells = "".join(
            [
                f"<td>{esc(model)}{route}</td>",
                f'<td class="num">{esc(_pass_label(aggregate))}</td>',
                f'<td class="num">{esc(format_percent(_float(aggregate["mean_field_coverage"])))}</td>',
                f'<td class="num">{esc(format_ms(_optional_float(aggregate, "mean_latency_ms")))}</td>',
                f'<td class="num">{esc(format_tokens(_optional_float(aggregate, "mean_prompt_tokens")))}</td>',
                '<td class="num">'
                f"{esc(format_tokens(_optional_float(aggregate, 'mean_completion_tokens')))}</td>",
                f'<td class="num">{esc(format_cost(_optional_float(aggregate, "mean_cost_usd")))}</td>',
                f'<td class="num">{esc(format_score(None if score is None else _float(score)))}</td>',
            ]
        )
        body.append(f'<tr class="{mark.strip()}">{cells}</tr>')
    return f"""
<section id="comparison">
  <p class="kicker"><span>02</span> Measurements</p>
  <h2>Model comparison</h2>
  <div class="table-wrap card">
    <table>
      <thead>
        <tr>
          <th>Model</th><th>Pass</th><th>Coverage</th><th>Latency</th>
          <th>Prompt tok</th><th>Completion tok</th><th>Mean cost</th><th>Score</th>
        </tr>
      </thead>
      <tbody>
        {"".join(body)}
      </tbody>
    </table>
  </div>
</section>
"""


def _charts(report: dict[str, object]) -> str:
    colors = _color_map(report)
    aggregates = _rows(report["aggregates"])
    rows = [
        {
            "model": str(row["model"]),
            "pass_rate": _float(row["pass_rate"]),
            "cost": row.get("mean_cost_usd"),
            "latency": row.get("mean_latency_ms"),
            "color": colors.get(str(row["model"]), _COLORS[0]),
        }
        for row in aggregates
    ]
    pass_chart = _bars(
        "Pass rate",
        "Share of trials whose reply satisfied the JSON contract.",
        [(row["model"], row["pass_rate"], row["color"]) for row in rows],
        scale=1,
        fmt=lambda value: format_percent(value),
    )
    costs = [float(row["cost"]) for row in rows if row["cost"] is not None]
    cost_scale = max(costs) if costs else 1
    cost_chart = _bars(
        "Mean cost",
        "Linear scale. A much higher cost shrinks the other bars; the labels are the estimates.",
        [
            (row["model"], 0 if row["cost"] is None else float(row["cost"]), row["color"])
            for row in rows
        ],
        scale=cost_scale,
        fmt=lambda value: format_cost(value),
    )
    latencies = [float(row["latency"]) for row in rows if row["latency"] is not None]
    latency_scale = max(latencies) if latencies else 1
    latency_chart = _bars(
        "Mean latency",
        _latency_note(report),
        [
            (row["model"], 0 if row["latency"] is None else float(row["latency"]), row["color"])
            for row in rows
        ],
        scale=latency_scale,
        fmt=lambda value: format_ms(value),
    )
    return f"""
<section id="charts">
  <div class="charts">
    {pass_chart}
    {cost_chart}
    {latency_chart}
  </div>
</section>
"""


def _matrix(report: dict[str, object]) -> str:
    models = _models(report)
    header = "".join(f"<th>{esc(model)}</th>" for model in models)
    index = {
        (str(trial["task_id"]), str(trial["model"])): trial for trial in _rows(report["trials"])
    }
    body = []
    for task in _rows(report["tasks"]):
        cells = [_trial_cell(index.get((str(task["id"]), model))) for model in models]
        body.append(
            "<tr>"
            f'<th scope="row"><span class="task-title">{esc(task["title"])}</span>'
            f'<span class="task-meta sans">{esc(task["id"])} 路 {esc(task["category"])}'
            f" 路 {esc(task['difficulty'])}</span></th>"
            f"{''.join(cells)}</tr>"
        )
    return f"""
<section id="matrix">
  <p class="kicker"><span>03</span> Tasks</p>
  <h2>Structured-output results</h2>
  <p class="note">Pass means the reply parsed as JSON and satisfied the contract.
  A cell can list every required field and still fail when a value has the wrong type.</p>
  <div class="table-wrap card">
    <table class="matrix">
      <thead><tr><th>Task</th>{header}</tr></thead>
      <tbody>{"".join(body)}</tbody>
    </table>
  </div>
</section>
"""


def _policy(report: dict[str, object]) -> str:
    routing = _routing(report)
    formula = esc(report["formula"])
    presets = "\n".join(
        _preset_card(name, _mapping(routing[name])) for name in ("balanced", "quality", "frugal")
    )
    categories = []
    for category, decision_raw in _mapping(routing["by_category"]).items():
        decision = _mapping(decision_raw)
        rows = _rows(_mapping(report["category_aggregates"])[category])
        rates = " 路 ".join(
            f"{row['model']} {format_pass(int(row['passed']), int(row['trials']))}" for row in rows
        )
        if decision.get("ok"):
            chosen = str(decision["chosen"])
            note = _category_note(rows, chosen)
            chosen_html = esc(chosen)
            score = format_score(_float(decision["score"]))
        else:
            chosen_html = "none"
            note = str(decision.get("error") or "No eligible model.")
            score = "n/a"
        categories.append(
            "<tr>"
            f"<td>{esc(category)}</td>"
            f'<td class="num">{esc(rows[0]["trials"] if rows else 0)}</td>'
            f"<td>{chosen_html}</td>"
            f'<td class="num">{esc(score)}</td>'
            f"<td>{esc(rates)}</td>"
            f"<td>{esc(note)}</td>"
            "</tr>"
        )
    return f"""
<section id="routing">
  <p class="kicker"><span>04</span> Policy</p>
  <h2>How the route was chosen</h2>
  <p class="formula">{formula}</p>
  <p class="note">Weights are divided by their sum so they add up to 1.
  <code>lowest_cost</code> and <code>lowest_latency</code> are the minimums
  among models that still satisfy the constraints. A zero minimum scores 1
  for every model at zero and 0 for the rest, so the formula never divides by zero.
  Ties break by pass rate, then lower cost, then lower latency, then model id.</p>
  <div class="preset-grid">
    {presets}
  </div>
  <h3>Balanced weights by category</h3>
  <div class="table-wrap card">
    <table>
      <thead>
        <tr><th>Category</th><th>Tasks</th><th>Chosen</th><th>Score</th><th>Pass counts</th><th>Why</th></tr>
      </thead>
      <tbody>{"".join(categories)}</tbody>
    </table>
  </div>
  <h3>Weight sandbox</h3>
  <p class="note">Move the weights or switch category. This panel recomputes the same formula
  from the aggregates above. It does not call a model.</p>
  <div class="sandbox card">
    <div class="sandbox-controls sans">
      <label>Category <select id="sandbox-category"></select></label>
      <label>Quality <span id="label-quality" class="num">0.60</span>
        <input id="weight-quality" type="range" min="0" max="1" step="0.01" value="0.60">
      </label>
      <label>Cost <span id="label-cost" class="num">0.25</span>
        <input id="weight-cost" type="range" min="0" max="1" step="0.01" value="0.25">
      </label>
      <label>Latency <span id="label-latency" class="num">0.15</span>
        <input id="weight-latency" type="range" min="0" max="1" step="0.01" value="0.15">
      </label>
      <div class="preset-buttons">
        <button type="button" data-preset="balanced">Balanced</button>
        <button type="button" data-preset="quality">Quality</button>
        <button type="button" data-preset="frugal">Frugal</button>
      </div>
    </div>
    <div>
      <p id="sandbox-weights" class="note"></p>
      <p id="sandbox-winner" class="sandbox-winner"></p>
      <ol id="sandbox-ranking"></ol>
    </div>
  </div>
  <noscript><p class="note">The preset cards above are the saved result. JavaScript only powers the sliders.</p></noscript>
</section>
"""


def _prices(report: dict[str, object]) -> str:
    table = _mapping(report["price_table"])
    known = _mapping(table["models"])
    default = _mapping(table["default"])
    rows = []
    for model in _models(report):
        rate = _mapping(known[model]) if model in known else default
        source = "listed rate" if model in known else "default rate"
        rows.append(
            "<tr>"
            f"<td>{esc(model)}</td>"
            f'<td class="num">{esc(format_rate(rate["input_per_million"]))}</td>'
            f'<td class="num">{esc(format_rate(rate["output_per_million"]))}</td>'
            f"<td>{esc(source)}</td>"
            "</tr>"
        )
    rows.append(
        "<tr>"
        "<td>default</td>"
        f'<td class="num">{esc(format_rate(default["input_per_million"]))}</td>'
        f'<td class="num">{esc(format_rate(default["output_per_million"]))}</td>'
        "<td>used when a model is missing above</td>"
        "</tr>"
    )
    return f"""
<section id="prices">
  <p class="kicker"><span>05</span> Prices</p>
  <h2>Sample price table</h2>
  <p class="note">{esc(report["disclaimer"])}</p>
  <div class="table-wrap card">
    <table>
      <thead>
        <tr><th>Model</th><th>Input / 1M</th><th>Output / 1M</th><th>Source</th></tr>
      </thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div>
</section>
"""


def _replies(report: dict[str, object]) -> str:
    models = _models(report)
    grouped: dict[str, dict[str, dict[str, object]]] = {}
    titles: dict[str, str] = {}
    for trial in _rows(report["trials"]):
        task_id = str(trial["task_id"])
        grouped.setdefault(task_id, {})[str(trial["model"])] = trial
        titles[task_id] = str(trial["task_title"])
    blocks = []
    for task_id, by_model in grouped.items():
        articles = []
        for model in models:
            trial = by_model.get(model)
            if trial is None:
                continue
            if trial.get("error"):
                state = "Error"
                text = str(trial["error"])
            elif trial.get("passed"):
                state = "Pass"
                text = str(trial["response_text"])
            else:
                state = "Fail"
                text = str(trial["response_text"])
            reason = trial.get("failure_reason")
            reason_html = f'<p class="reason">{esc(reason)}</p>' if reason else ""
            articles.append(
                "<article>"
                f'<h3 class="sans">{esc(model)} 路 {state}</h3>'
                f"{reason_html}"
                f"<pre>{esc(text)}</pre>"
                "</article>"
            )
        blocks.append(
            "<details>"
            f"<summary>{esc(task_id)} 路 {esc(titles.get(task_id, task_id))}</summary>"
            f'<div class="reply-grid">{"".join(articles)}</div>'
            "</details>"
        )
    return f"""
<section id="replies">
  <p class="kicker"><span>06</span> Replies</p>
  <h2>What each model returned</h2>
  {"".join(blocks)}
</section>
"""


def _footer(report: dict[str, object]) -> str:
    return f"""
<footer>
  <p>Generated {esc(report["generated_at"])} 路 {esc(report["command"])}</p>
  <p>Harness wall time {esc(format_ms(_float(report["wall_time_ms"])))}
  with {esc(report["workers"])} workers. That clock is the evaluator, not a model latency.</p>
</footer>
"""


def _preset_card(name: str, decision: dict[str, object]) -> str:
    weights = _mapping(decision["weights"])
    label = f"{name} 路 default" if name == "balanced" else name
    if decision.get("ok"):
        title = esc(decision["chosen"])
        score = esc(format_score(_float(decision["score"])))
    else:
        title = "No eligible model"
        score = "n/a"
    weight_text = (
        f"quality {float(weights['quality']):.2f} 路 "
        f"cost {float(weights['cost']):.2f} 路 "
        f"latency {float(weights['latency']):.2f}"
    )
    default = " default" if name == "balanced" else ""
    return (
        f'<article class="preset{default}">'
        f'<p class="kicker"><span></span>{esc(label)}</p>'
        f"<h3>{title}</h3>"
        f'<p class="num preset-score">{score}</p>'
        f'<p class="note">{esc(weight_text)}</p>'
        "</article>"
    )


def _trial_cell(trial: dict[str, object] | None) -> str:
    if trial is None:
        return "<td>n/a</td>"
    if trial.get("error"):
        return (
            '<td class="fail"><span class="pill fail">Error</span>'
            f'<span class="reason">{esc(trial["error"])}</span></td>'
        )
    if trial.get("passed"):
        state = '<span class="pill pass">Pass</span>'
        klass = "pass"
        extra = ""
    else:
        state = '<span class="pill fail">Fail</span>'
        klass = "fail"
        extra = f'<span class="reason">{esc(trial.get("failure_reason") or "")}</span>'
    return (
        f'<td class="{klass}">{state}'
        f'<span class="latency num">{esc(format_ms(_float(trial["latency_ms"])))}</span>'
        f"{extra}</td>"
    )


def _bars(
    title: str,
    caption: str,
    rows: list[tuple[str, float, str]],
    *,
    scale: float,
    fmt,
) -> str:
    width = 420
    label_w = 118
    value_w = 96
    plot_w = width - label_w - value_w
    row_h = 30
    height = 12 + len(rows) * row_h
    safe_scale = scale if scale > 0 else 1
    shapes: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">'
    ]
    for index, (model, value, color) in enumerate(rows):
        y = 8 + index * row_h
        bar = plot_w * (value / safe_scale)
        shapes.append(
            f'<text x="0" y="{y + 14}" fill="#1c1915">{esc(model)}</text>'
            f'<rect x="{label_w}" y="{y}" width="{bar:.1f}" height="16" rx="2" fill="{color}"/>'
            f'<text x="{label_w + plot_w + 8}" y="{y + 14}" fill="#1c1915">{esc(fmt(value))}</text>'
        )
    shapes.append("</svg>")
    return (
        '<article class="chart card">'
        f"<h3>{esc(title)}</h3>"
        f"{''.join(shapes)}"
        f'<p class="note">{esc(caption)}</p>'
        "</article>"
    )


def _logo() -> str:
    return (
        '<svg class="logo" viewBox="0 0 36 36" aria-hidden="true">'
        '<rect width="36" height="36" rx="8" fill="#1c1915"/>'
        '<rect x="8" y="16" width="4" height="12" fill="#f4efe6"/>'
        '<rect x="16" y="8" width="4" height="20" fill="#d7efe3"/>'
        '<rect x="24" y="12" width="4" height="16" fill="#e7c7a4"/>'
        "</svg>"
    )


def _blurb(report: dict[str, object]) -> str:
    routing = _routing(report)
    pieces = []
    labels = (
        ("balanced", "the balanced weights select"),
        ("quality", "The quality preset selects"),
        ("frugal", "The frugal preset selects"),
    )
    for name, verb in labels:
        decision = _mapping(routing[name])
        if decision.get("ok"):
            pieces.append(f"{verb} {_nowrap(decision['chosen'])}")
        else:
            pieces.append(f"{verb} no model")
    return "On this suite " + ". ".join(pieces) + "."


def _category_note(rows: list[dict[str, object]], chosen: str) -> str:
    rates = {round(_float(row["pass_rate"]), 6) for row in rows}
    if len(rates) <= 1:
        return "Every model has the same pass rate, so cost and latency decide."
    return f"Pass rates differ. {chosen} wins under the balanced weights."


def _latency_note(report: dict[str, object]) -> str:
    sources = {str(trial["latency_source"]) for trial in _rows(report["trials"])}
    if sources == {"scripted"}:
        return "Latency and token counts in this run are scripted by the simulator."
    if sources == {"measured"}:
        return "Latency in this run is the measured time of each chat completion."
    return "This run mixes scripted and measured latencies."


def _sandbox_payload(report: dict[str, object]) -> dict[str, object]:
    def slim(rows: list[dict[str, object]]) -> list[dict[str, object]]:
        return [
            {
                "model": row["model"],
                "pass_rate": row["pass_rate"],
                "mean_cost_usd": row["mean_cost_usd"],
                "mean_latency_ms": row["mean_latency_ms"],
            }
            for row in rows
        ]

    groups: dict[str, object] = {"all": slim(_rows(report["aggregates"]))}
    for name, rows in _mapping(report["category_aggregates"]).items():
        groups[str(name)] = slim(_rows(rows))
    return {
        "presets": report["presets"],
        "groups": groups,
        "colors": _color_map(report),
    }


def _json_for_script(payload: dict[str, object]) -> str:
    raw = json.dumps(payload, separators=(",", ":"))
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _color_map(report: dict[str, object]) -> dict[str, str]:
    return {model: _COLORS[index % len(_COLORS)] for index, model in enumerate(_models(report))}


def _pass_label(aggregate: dict[str, object]) -> str:
    return (
        f"{format_pass(int(aggregate['passed']), int(aggregate['trials']))}"
        f" 路 {format_percent(_float(aggregate['pass_rate']))}"
    )


def _aggregate_for(report: dict[str, object], model: str) -> dict[str, object]:
    for row in _rows(report["aggregates"]):
        if row["model"] == model:
            return row
    return {
        "passed": 0,
        "trials": 0,
        "pass_rate": 0,
        "mean_cost_usd": None,
        "mean_latency_ms": None,
    }


def _models(report: dict[str, object]) -> list[str]:
    models = report.get("models")
    if not isinstance(models, list):
        return []
    return [str(model) for model in models]


def _routing(report: dict[str, object]) -> dict[str, object]:
    return _mapping(report["routing"])


def _mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    return value


def _rows(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict)]


def _float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def _optional_float(row: dict[str, object], key: str) -> float | None:
    value = row.get(key)
    if value is None or isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def format_rate(value: object) -> str:
    return f"${float(value):.2f}"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _nowrap(value: object) -> str:
    return f'<span class="nowrap">{esc(value)}</span>'


CSS = """
:root {
  --paper: #f3efe7;
  --ink: #1c1915;
  --muted: #5f584e;
  --line: #e4dccf;
  --card: #fffdf8;
  --green: #1c6b46;
  --green-soft: #e5f3eb;
  --rose: #8d3140;
  --rose-soft: #f8e8eb;
  --shadow: 0 1px 0 rgba(28, 25, 21, 0.04), 0 16px 40px rgba(28, 25, 21, 0.05);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  color: var(--ink);
  background:
    linear-gradient(180deg, rgba(28, 107, 70, 0.08), transparent 320px),
    var(--paper);
  font-family: "Liberation Serif", Georgia, "Times New Roman", serif;
  line-height: 1.45;
}
.stripe { height: 6px; background: linear-gradient(90deg, #1c1915 0 18%, #1c6b46 18% 62%, #8d4f24 62% 100%); }
.wrap { width: min(1120px, calc(100% - 32px)); margin: 0 auto; padding: 28px 0 64px; }
.sans, button, input, select, th, .badge, .kicker, .note, .task-meta, .pill, footer {
  font-family: Inter, "Liberation Sans", "DejaVu Sans", sans-serif;
}
.num, .formula, pre, code {
  font-family: "JetBrains Mono", "Cascadia Mono", ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}
.top { display: flex; justify-content: space-between; gap: 24px; align-items: center; }
.brand { display: flex; gap: 12px; align-items: center; }
.brand strong { display: block; font-size: 22px; font-weight: 600; letter-spacing: -0.02em; }
.brand span, .top-meta { color: var(--muted); font-size: 13px; }
.logo { width: 36px; height: 36px; }
.badge {
  display: inline-block;
  border-radius: 999px;
  padding: 4px 10px;
  margin-right: 8px;
  background: var(--ink);
  color: #f6f1e8;
  letter-spacing: 0.04em;
}
.badge.live { background: var(--green); }
.lede { max-width: 68ch; color: var(--muted); font-size: 18px; }
.kicker {
  margin: 0 0 8px;
  color: var(--muted);
  font-size: 12px;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}
.kicker span { color: var(--green); margin-right: 8px; }
h1 { margin: 0; font-size: 64px; line-height: 0.95; letter-spacing: -0.035em; font-weight: 600; }
h2 { margin: 0 0 12px; font-size: 32px; letter-spacing: -0.03em; font-weight: 600; }
h3 { margin: 0 0 8px; font-size: 22px; }
.hero, .card, .preset, details {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  box-shadow: var(--shadow);
}
.hero { margin-top: 8px; padding: 28px; }
.eyebrow { margin: 0; color: var(--green); font-size: 13px; letter-spacing: 0.08em; text-transform: uppercase; }
.blurb { max-width: 68ch; font-size: 18px; }
.hero-metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0 0; }
.hero-metrics div { border-top: 1px solid var(--line); padding-top: 10px; }
.hero-metrics dt { color: var(--muted); font-family: Inter, "Liberation Sans", sans-serif; font-size: 12px; letter-spacing: 0.06em; text-transform: uppercase; }
.hero-metrics dd { margin: 4px 0 0; font-size: 20px; }
.note { color: var(--muted); font-size: 14px; }
.stats, .charts, .preset-grid, .reply-grid { display: grid; gap: 14px; }
.stats { grid-template-columns: repeat(4, 1fr); margin: 14px 0 28px; }
.stat { padding: 16px 18px; background: transparent; border-top: 1px solid var(--line); }
.stat p { margin: 0; color: var(--muted); font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; }
.stat strong { display: block; margin-top: 6px; font-size: 32px; font-weight: 600; letter-spacing: -0.03em; }
.stat span { display: block; margin-top: 2px; color: var(--muted); font-size: 14px; }
section { margin: 28px 0; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td { text-align: left; padding: 12px 14px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; font-weight: 600; }
tr.chosen { background: var(--green-soft); }
.route-tag {
  margin-left: 8px;
  font-family: Inter, "Liberation Sans", sans-serif;
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--green);
}
.charts { grid-template-columns: repeat(3, 1fr); }
.chart { padding: 16px 16px 8px; }
.chart h3 { font-size: 18px; }
.chart svg { width: 100%; height: auto; }
.chart text { font-size: 12px; font-family: Inter, "Liberation Sans", sans-serif; }
.nowrap { white-space: nowrap; }
.matrix thead th:not(:first-child) {
  text-transform: none;
  letter-spacing: 0;
  font-size: 13px;
  color: var(--ink);
}
.matrix .task-title { display: block; font-family: "Liberation Serif", Georgia, serif; font-size: 16px; }
.task-meta { display: block; color: var(--muted); font-size: 12px; margin-top: 2px; }
.pill { display: inline-block; border-radius: 999px; padding: 2px 7px; font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; }
.pill.pass { background: var(--green-soft); color: var(--green); }
.pill.fail { background: var(--rose-soft); color: var(--rose); }
.latency, .reason { display: block; margin-top: 6px; }
.reason { color: var(--rose); font-size: 12px; max-width: 26ch; }
td.pass .latency { color: var(--muted); }
.formula {
  padding: 14px 16px;
  background: #1c1915;
  color: #f6f1e8;
  border-radius: 10px;
  overflow-x: auto;
  font-size: 13px;
}
.preset-grid { grid-template-columns: repeat(3, 1fr); margin: 14px 0 22px; }
.preset { padding: 16px 18px; }
.preset.default { border-color: #b7d8c6; }
.preset-score { font-size: 28px; margin: 8px 0; }
.sandbox { display: grid; grid-template-columns: 280px 1fr; gap: 24px; padding: 18px; }
.sandbox-controls { display: grid; gap: 12px; }
.sandbox label { display: grid; gap: 4px; font-size: 13px; }
input[type="range"] { width: 100%; accent-color: var(--green); }
select, button {
  border: 1px solid var(--line);
  background: white;
  border-radius: 8px;
  padding: 6px 10px;
  color: var(--ink);
}
.preset-buttons { display: flex; flex-wrap: wrap; gap: 8px; }
.sandbox-winner { font-size: 28px; margin: 0 0 8px; letter-spacing: -0.03em; }
#sandbox-ranking { list-style: none; padding: 0; margin: 0; }
#sandbox-ranking li { margin: 0 0 10px; }
#sandbox-ranking .bar { height: 8px; border-radius: 99px; background: var(--green); margin-top: 4px; }
#sandbox-ranking .meta { color: var(--muted); font-size: 12px; font-family: Inter, "Liberation Sans", sans-serif; }
details { padding: 0 16px; margin: 10px 0; }
summary { cursor: pointer; padding: 12px 0; font-family: Inter, "Liberation Sans", sans-serif; }
.reply-grid { grid-template-columns: repeat(3, 1fr); padding-bottom: 16px; }
pre {
  white-space: pre-wrap;
  word-break: break-word;
  background: #f7f3eb;
  border-radius: 8px;
  padding: 10px;
  font-size: 12px;
  line-height: 1.4;
}
footer { color: var(--muted); font-size: 13px; margin-top: 36px; }
@media (max-width: 900px) {
  h1 { font-size: 44px; }
  .stats, .charts, .preset-grid, .hero-metrics, .reply-grid, .sandbox {
    grid-template-columns: 1fr;
  }
}
"""


JS = """
const data = JSON.parse(document.getElementById("arena-data").textContent);

function ratioScores(values) {
  if (values.some((value) => value < 0)) return null;
  const lowest = Math.min(...values);
  if (lowest === 0) return values.map((value) => (value === 0 ? 1 : 0));
  return values.map((value) => lowest / value);
}

function rank(rows, weights) {
  const total = weights.quality + weights.cost + weights.latency;
  if (total <= 0) return null;
  const usable = rows.filter((row) => row.mean_cost_usd !== null && row.mean_latency_ms !== null);
  if (!usable.length) return { weights: null, rows: [] };
  const wq = weights.quality / total;
  const wc = weights.cost / total;
  const wl = weights.latency / total;
  const costScores = ratioScores(usable.map((row) => row.mean_cost_usd));
  const latencyScores = ratioScores(usable.map((row) => row.mean_latency_ms));
  const ranked = usable.map((row, index) => ({
    model: row.model,
    pass_rate: row.pass_rate,
    mean_cost_usd: row.mean_cost_usd,
    mean_latency_ms: row.mean_latency_ms,
    quality: row.pass_rate,
    cost: costScores[index],
    latency: latencyScores[index],
    score: wq * row.pass_rate + wc * costScores[index] + wl * latencyScores[index],
  }));
  ranked.sort((a, b) =>
    b.score - a.score ||
    b.pass_rate - a.pass_rate ||
    a.mean_cost_usd - b.mean_cost_usd ||
    a.mean_latency_ms - b.mean_latency_ms ||
    (a.model < b.model ? -1 : a.model > b.model ? 1 : 0)
  );
  return { weights: { quality: wq, cost: wc, latency: wl }, rows: ranked };
}

function readWeights() {
  return {
    quality: Number(document.getElementById("weight-quality").value),
    cost: Number(document.getElementById("weight-cost").value),
    latency: Number(document.getElementById("weight-latency").value),
  };
}

function setWeights(weights) {
  for (const key of ["quality", "cost", "latency"]) {
    document.getElementById("weight-" + key).value = weights[key];
  }
}

function render() {
  const weights = readWeights();
  for (const key of ["quality", "cost", "latency"]) {
    document.getElementById("label-" + key).textContent = weights[key].toFixed(2);
  }
  const category = document.getElementById("sandbox-category").value || "all";
  const result = rank(data.groups[category] || [], weights);
  const winner = document.getElementById("sandbox-winner");
  const list = document.getElementById("sandbox-ranking");
  const note = document.getElementById("sandbox-weights");
  list.replaceChildren();
  if (!result) {
    winner.textContent = "Set a weight above zero.";
    note.textContent = "";
    return;
  }
  const normalized = result.weights;
  note.textContent =
    "Normalized weights: quality " + normalized.quality.toFixed(2) +
    " 路 cost " + normalized.cost.toFixed(2) +
    " 路 latency " + normalized.latency.toFixed(2);
  if (!result.rows.length) {
    winner.textContent = "No model has a cost and a latency.";
    return;
  }
  winner.textContent = result.rows[0].model;
  for (const row of result.rows) {
    const item = document.createElement("li");
    const title = document.createElement("div");
    title.textContent = row.model + "  " + row.score.toFixed(3);
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent =
      "quality " + row.quality.toFixed(3) +
      " 路 cost " + row.cost.toFixed(3) +
      " 路 latency " + row.latency.toFixed(3);
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.width = Math.max(0, Math.min(100, row.score * 100)) + "%";
    bar.style.background = data.colors[row.model] || "#1c6b46";
    item.append(title, meta, bar);
    list.append(item);
  }
}

function init() {
  const select = document.getElementById("sandbox-category");
  for (const name of Object.keys(data.groups)) {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name === "all" ? "All tasks" : name;
    select.append(option);
  }
  document.querySelectorAll("[data-preset]").forEach((button) => {
    button.addEventListener("click", () => {
      setWeights(data.presets[button.dataset.preset]);
      render();
    });
  });
  for (const id of ["weight-quality", "weight-cost", "weight-latency", "sandbox-category"]) {
    document.getElementById(id).addEventListener("input", render);
  }
  render();
  if (location.hash) {
    const target = document.querySelector(location.hash);
    if (target) target.scrollIntoView();
  }
}

init();
"""
