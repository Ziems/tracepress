"""Writes provisioning/dashboards/live-eval.json, the "TracePress: live eval" Grafana dashboard.

    uv run python make_dashboard.py

Every panel reads Loki: each TracePress output arrives as log records named by
`gen_ai.evaluation.name` (trial_started, trial_result, early_warning, warning_outcome), with
the row's columns as structured metadata (`tracepress.model` becomes `tracepress_model`).
Counts run over a window longer than a replay, so "so far" means since the replay began.
"""

import json
from pathlib import Path

LOKI = {"type": "loki", "uid": "loki"}
BASE = '{service_name="tracepress"}'
SO_FAR = "1h"  # longer than any replay at the default speed: counts since it began


def source(name: str, extra: str = "") -> str:
    return f'{BASE} | gen_ai_evaluation_name="{name}" | tracepress_model=~"$model"{extra}'


STARTED, RESULT = source("trial_started"), source("trial_result")
WARNING, OUTCOME = source("early_warning"), source("warning_outcome")
PASSED = RESULT + ' | tracepress_passed="true"'
NEW_FLAG = WARNING + ' | tracepress_new_flag="true"'


def count(selector: str, by: str | None = None, window: str = SO_FAR) -> str:
    inner = f"count_over_time({selector} [{window}])"
    return f"sum by ({by}) ({inner})" if by else f"(sum({inner}) or vector(0))"


def total(selector: str, field: str, by: str | None = None, window: str = SO_FAR) -> str:
    inner = f'sum_over_time({selector} | {field}!="" | unwrap {field} [{window}])'
    return f"sum by ({by}) ({inner})" if by else f"(sum({inner}) or vector(0))"


panels: list[dict] = []


def panel(kind, title, grid, targets, **extra):
    p = {
        "id": len(panels) + 1,
        "type": kind,
        "title": title,
        "gridPos": dict(zip("xywh", grid)),
        "datasource": LOKI,
        "targets": [{"refId": chr(65 + i), "datasource": LOKI, **t} for i, t in enumerate(targets)],
        **extra,
    }
    panels.append(p)
    return p


def row(title, y):
    panels.append(
        {
            "id": len(panels) + 1,
            "type": "row",
            "title": title,
            "collapsed": False,
            "gridPos": {"x": 0, "y": y, "w": 24, "h": 1},
        }
    )


def instant(expr, **kw):
    return {"expr": expr, "queryType": "instant", **kw}


def series(expr, legend, **kw):
    return {"expr": expr, "queryType": "range", "legendFormat": legend, **kw}


def stat(title, grid, expr, desc, unit=None, color="text", decimals=None, thresholds=None):
    defaults = {"color": {"mode": "thresholds" if thresholds else "fixed", "fixedColor": color}, "noValue": "0"}
    if unit:
        defaults["unit"] = unit
    if decimals is not None:
        defaults["decimals"] = decimals
    if thresholds:
        defaults["thresholds"] = {"mode": "absolute", "steps": thresholds}
    return panel(
        "stat",
        title,
        grid,
        [instant(expr)],
        description=desc,
        fieldConfig={"defaults": defaults, "overrides": []},
        options={
            "reduceOptions": {"calcs": ["lastNotNull"], "values": False, "fields": ""},
            "graphMode": "none",
            "colorMode": "value",
            "textMode": "value",
            "justifyMode": "center",
        },
    )


def by_name(name, *props):
    return {"matcher": {"id": "byName", "options": name}, "properties": list(props)}


RATE = [{"color": "red", "value": None}, {"color": "orange", "value": 0.4}, {"color": "green", "value": 0.6}]
VERDICTS = {"caught": "green", "false alarm": "orange", "missed": "red", "clean pass": "blue"}

# --- The race -----------------------------------------------------------------------------------
row("The race: five models, one benchmark, launched together", 0)
stat("Trials launched", (0, 1, 4, 4), count(STARTED), "Trials whose first step has arrived.")
stat("Running now", (4, 1, 4, 4), f"{count(STARTED)} - {count(RESULT)}", "Launched and not yet finished.", color="blue")
stat("Finished", (8, 1, 4, 4), count(RESULT), "Trials with a result.")
stat(
    "Pass rate so far",
    (12, 1, 4, 4),
    f"{count(PASSED)} / {count(RESULT)}",
    "Passed / finished, all models.",
    unit="percentunit",
    decimals=0,
    thresholds=RATE,
)
stat(
    "Spent so far",
    (16, 1, 4, 4),
    total(RESULT, "tracepress_cost_usd"),
    "Agent cost of the finished trials (as reported by the harness).",
    unit="currencyUSD",
    decimals=0,
)
stat(
    "Early warnings",
    (20, 1, 4, 4),
    count(NEW_FLAG),
    "Trials the judge has flagged as stuck or failing.",
    color="orange",
)


def with_zeros(expr: str, base: str) -> str:
    """`expr` by model, with 0 for models that have rows in `base` but none in `expr`."""
    return f"({expr} or 0 * {base})"


BY_MODEL_RESULTS = count(RESULT, "tracepress_model")
BY_MODEL_STARTED = count(STARTED, "tracepress_model")
LEADERBOARD = {
    "tracepress_model": "Model",
    "Value #D": "Launched",
    "Running": "Running",
    "Value #A": "Finished",
    "Value #B": "Passed",
    "Pass rate": "Pass rate",
    "Value #E": "Early warnings",
    "Value #C": "Spent",
    "Per pass": "$ per pass",
}


def calc(alias: str, left: str, op: str, right: str) -> dict:
    return {
        "id": "calculateField",
        "options": {
            "mode": "binary",
            "alias": alias,
            "replaceFields": False,
            "binary": {"left": left, "operator": op, "right": right},
        },
    }


panel(
    "table",
    "Leaderboard (live)",
    (0, 5, 24, 7),
    [
        instant(BY_MODEL_RESULTS, format="table"),
        instant(with_zeros(count(PASSED, "tracepress_model"), BY_MODEL_RESULTS), format="table"),
        instant(with_zeros(total(RESULT, "tracepress_cost_usd", "tracepress_model"), BY_MODEL_RESULTS), format="table"),
        instant(BY_MODEL_STARTED, format="table"),
        instant(with_zeros(count(NEW_FLAG, "tracepress_model"), BY_MODEL_STARTED), format="table"),
    ],
    description="Each model's trials so far. Pass rate is over finished trials, so it moves as results land.",
    transformations=[
        {"id": "merge", "options": {}},
        calc("Pass rate", "Value #B", "/", "Value #A"),
        calc("Running", "Value #D", "-", "Value #A"),
        calc("Per pass", "Value #C", "/", "Value #B"),
        {
            "id": "organize",
            "options": {
                "includeByName": {k: True for k in LEADERBOARD},
                "renameByName": LEADERBOARD,
                "indexByName": {k: i for i, k in enumerate(LEADERBOARD)},
            },
        },
        {"id": "sortBy", "options": {"sort": [{"field": "Pass rate", "desc": True}]}},
    ],
    fieldConfig={
        "defaults": {"custom": {"align": "auto"}, "noValue": "0"},
        "overrides": [
            by_name(
                "Pass rate",
                {"id": "unit", "value": "percentunit"},
                {"id": "decimals", "value": 0},
                {"id": "custom.cellOptions", "value": {"type": "gauge", "mode": "basic", "valueDisplayMode": "text"}},
                {"id": "min", "value": 0},
                {"id": "max", "value": 1},
                {"id": "color", "value": {"mode": "thresholds"}},
                {"id": "thresholds", "value": {"mode": "absolute", "steps": RATE}},
                {"id": "custom.width", "value": 320},
            ),
            by_name("Spent", {"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 0}),
            by_name(
                "$ per pass",
                {"id": "unit", "value": "currencyUSD"},
                {"id": "decimals", "value": 2},
                {"id": "noValue", "value": "–"},
                {
                    "id": "mappings",
                    "value": [{"type": "special", "options": {"match": "nan", "result": {"text": "–"}}}],
                },
            ),
            by_name(
                "Running",
                {"id": "color", "value": {"mode": "fixed", "fixedColor": "blue"}},
                {"id": "custom.cellOptions", "value": {"type": "color-text"}},
            ),
            by_name(
                "Early warnings",
                {"id": "color", "value": {"mode": "fixed", "fixedColor": "orange"}},
                {"id": "custom.cellOptions", "value": {"type": "color-text"}},
            ),
            by_name("Model", {"id": "custom.width", "value": 170}),
        ],
    },
    options={"showHeader": True, "cellHeight": "md"},
)
TIMESERIES_OPTIONS = {
    "legend": {"displayMode": "list", "placement": "bottom"},
    "tooltip": {"mode": "multi", "sort": "desc"},
}
panel(
    "timeseries",
    "Passed so far, by model",
    (0, 12, 8, 9),
    [series(count(PASSED, "tracepress_model"), "{{tracepress_model}}", step="10s")],
    description="Each model's passing trials, accumulating as the race goes on.",
    fieldConfig={
        "defaults": {
            "custom": {"lineWidth": 2, "fillOpacity": 8, "showPoints": "never", "lineInterpolation": "stepAfter"},
            "min": 0,
            "decimals": 0,
        },
        "overrides": [],
    },
    options=TIMESERIES_OPTIONS,
)
panel(
    "timeseries",
    "Trials running, by model",
    (8, 12, 8, 9),
    [
        series(
            f"{BY_MODEL_STARTED} - {with_zeros(BY_MODEL_RESULTS, BY_MODEL_STARTED)}", "{{tracepress_model}}", step="10s"
        )
    ],
    description="Launched minus finished: the long tail shows which models take longest to finish.",
    fieldConfig={
        "defaults": {
            "custom": {"lineWidth": 1, "fillOpacity": 60, "showPoints": "never", "stacking": {"mode": "normal"}},
            "min": 0,
            "decimals": 0,
        },
        "overrides": [],
    },
    options=TIMESERIES_OPTIONS,
)
panel(
    "timeseries",
    "Spend, by model",
    (16, 12, 8, 9),
    [series(total(RESULT, "tracepress_cost_usd", "tracepress_model"), "{{tracepress_model}}", step="10s")],
    description="Cumulative agent cost of finished trials, as the harness reported it.",
    fieldConfig={
        "defaults": {
            "custom": {"lineWidth": 2, "fillOpacity": 0, "showPoints": "never", "lineInterpolation": "stepAfter"},
            "unit": "currencyUSD",
            "decimals": 0,
            "min": 0,
        },
        "overrides": [],
    },
    options=TIMESERIES_OPTIONS,
)

# --- Early warning ------------------------------------------------------------------------------
row("Early warning: an LM judge reading every step as it happens", 21)
CAUGHT = OUTCOME + ' | gen_ai_evaluation_score_label="caught"'
FALSE_ALARM = OUTCOME + ' | gen_ai_evaluation_score_label="false alarm"'
MISSED = OUTCOME + ' | gen_ai_evaluation_score_label="missed"'
CLEAN = OUTCOME + ' | gen_ai_evaluation_score_label="clean pass"'


def log_table(title, grid, expr, columns, desc, sort, overrides=(), numbers=()):
    return panel(
        "table",
        title,
        grid,
        [{"expr": expr, "queryType": "range", "maxLines": 500}],
        description=desc,
        transformations=[
            {"id": "extractFields", "options": {"source": "labels", "replace": False}},
            {
                "id": "organize",
                "options": {
                    "includeByName": {k: True for k in columns},
                    "renameByName": columns,
                    "indexByName": {k: i for i, k in enumerate(columns)},
                },
            },
            {
                "id": "convertFieldType",
                "options": {"conversions": [{"targetField": n, "destinationType": "number"} for n in numbers]},
            },
        ],
        fieldConfig={"defaults": {"custom": {"align": "auto", "filterable": True}}, "overrides": list(overrides)},
        options={"showHeader": True, "cellHeight": "sm", "sortBy": [{"displayName": sort, "desc": True}]},
    )


log_table(
    "Alerts, as they fire",
    (0, 22, 14, 12),
    NEW_FLAG,
    {
        "Time": "Flagged",
        "tracepress_model": "Model",
        "tracepress_key_task": "Task",
        "tracepress_steps_seen": "At step",
        "gen_ai_evaluation_explanation": "What the judge saw",
    },
    "The first time the judge flags a trial as stuck or heading for failure, while the trial is still running.",
    "Flagged",
    overrides=[
        by_name("Flagged", {"id": "custom.width", "value": 170}),
        by_name("Model", {"id": "custom.width", "value": 140}),
        by_name("Task", {"id": "custom.width", "value": 260}),
        by_name("At step", {"id": "custom.width", "value": 70}),
    ],
    numbers=("At step",),
)
stat(
    "Warnings that came true",
    (14, 22, 5, 4),
    f"{count(CAUGHT)} / ({count(CAUGHT)} + {count(FALSE_ALARM)})",
    "Of the finished trials the judge flagged, the share that failed (precision).",
    unit="percentunit",
    decimals=0,
    thresholds=RATE,
)
stat(
    "Failures flagged",
    (19, 22, 5, 4),
    f"{count(CAUGHT)} / ({count(CAUGHT)} + {count(MISSED)})",
    "Of the finished trials that failed, the share the judge flagged before the end (recall).",
    unit="percentunit",
    decimals=0,
    thresholds=RATE,
)
for i, (title, expr, color, desc) in enumerate(
    [
        ("Caught", CAUGHT, "green", "Flagged, and it failed."),
        ("False alarms", FALSE_ALARM, "orange", "Flagged, but it passed."),
        ("Missed", MISSED, "red", "Failed without a flag."),
        ("Clean passes", CLEAN, "blue", "Passed without a flag."),
    ]
):
    stat(title, (14 + 5 * (i % 2), 26 + 4 * (i // 2), 5, 4), count(expr), desc, color=color)
log_table(
    "Flagged trials and how they ended",
    (0, 34, 24, 9),
    OUTCOME + ' | tracepress_flagged="true"',
    {
        "Time": "Finished",
        "tracepress_model": "Model",
        "tracepress_key_task": "Task",
        "gen_ai_evaluation_score_label": "Verdict",
        "tracepress_outcome": "Outcome",
        "tracepress_first_flag_step": "Flagged at step",
        "tracepress_steps_seen": "Steps",
        "gen_ai_evaluation_explanation": "Why it was flagged",
    },
    "Every finished trial the judge flagged, with how it ended.",
    "Finished",
    overrides=[
        by_name(
            "Verdict",
            {"id": "custom.cellOptions", "value": {"type": "color-background", "mode": "basic"}},
            {
                "id": "mappings",
                "value": [
                    {
                        "type": "value",
                        "options": {v: {"color": c, "index": i} for i, (v, c) in enumerate(VERDICTS.items())},
                    }
                ],
            },
            {"id": "custom.width", "value": 110},
        ),
        by_name("Finished", {"id": "custom.width", "value": 170}),
        by_name("Model", {"id": "custom.width", "value": 140}),
        by_name("Task", {"id": "custom.width", "value": 260}),
        by_name("Outcome", {"id": "custom.width", "value": 90}),
        by_name("Flagged at step", {"id": "custom.width", "value": 120}),
        by_name("Steps", {"id": "custom.width", "value": 70}),
    ],
    numbers=("Flagged at step", "Steps"),
)

dashboard = {
    "uid": "tracepress-live-eval",
    "title": "TracePress: live eval",
    "tags": ["tracepress"],
    "timezone": "browser",
    "editable": True,
    "refresh": "5s",
    "time": {"from": "now-15m", "to": "now"},
    "schemaVersion": 39,
    "templating": {
        "list": [
            {  # from Tempo: Loki's structured metadata can't list its values
                "name": "model",
                "label": "Model",
                "type": "query",
                "datasource": {"type": "tempo", "uid": "tempo"},
                "refresh": 2,
                "sort": 1,
                "definition": "tracepress.model",
                "query": {
                    "refId": "TempoDatasourceVariableQueryEditor-VariableQuery",
                    "type": 1,
                    "label": "tracepress.model",
                },
                "includeAll": True,
                "multi": True,
                "allValue": ".*",
                "current": {"text": "All", "value": "$__all"},
            }
        ]
    },
    "panels": panels,
}
(Path(__file__).parent / "provisioning" / "dashboards" / "live-eval.json").write_text(
    json.dumps(dashboard, indent=2) + "\n"
)
print(f"wrote {len(panels)} panels")
