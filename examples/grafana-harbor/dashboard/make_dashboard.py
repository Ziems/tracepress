"""Writes provisioning/dashboards/live-eval.json, the "TracePress: live eval" Grafana dashboard.

    uv run python make_dashboard.py [models.json]   # default: ../../../example_harbor_jobs/models.json

Every panel reads Loki: each TracePress output in monitor.py (and extras.py) arrives as log records named by
`gen_ai.evaluation.name` (trial_started, trial_result, early_warning, ...), with the row's
columns as structured metadata (`tracepress.model` becomes `tracepress_model`).
Counts run over a window longer than a replay, so "so far" means since the replay began.
"""

import json
import re
import sys
from pathlib import Path

LOKI = {"type": "loki", "uid": "loki"}
BASE = '{service_name="tracepress"}'
SO_FAR = "$__range"  # counts over the time picker's range, like every other panel


def source(name: str, extra: str = "") -> str:
    return f'{BASE} | gen_ai_evaluation_name="{name}" | tracepress_model=~"$model"{extra}'


STARTED, RESULT = source("trial_started"), source("trial_result")
WARNING, OUTCOME = source("early_warning"), source("warning_outcome")
FAILURE, STORY = source("failure"), f'{BASE} | gen_ai_evaluation_name="task_story"'
SUMMARY = f'{BASE} | gen_ai_evaluation_name="task_summary"'
PASSED = RESULT + ' | tracepress_passed="true"'
FAILED = RESULT + ' | tracepress_passed="false"'
NEW_FLAG = WARNING + ' | tracepress_new_flag="true"'


def count(selector: str, by: str | None = None, window: str = SO_FAR) -> str:
    inner = f"count_over_time({selector} [{window}])"
    return f"sum by ({by}) ({inner})" if by else f"(sum({inner}) or vector(0))"


def total(selector: str, field: str, by: str | None = None, window: str = SO_FAR) -> str:
    inner = f'sum_over_time({selector} | {field}!="" | unwrap {field} [{window}])'
    return f"sum by ({by}) ({inner})" if by else f"(sum({inner}) or vector(0))"


models: list[str] = []
# The model picker (and the per-model pies) list the models in models.json; without one, whatever
# models Tempo has seen (Loki's structured metadata can't list its values).
MODELS_FILE = (
    Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parents[3] / "example_harbor_jobs" / "models.json"
)
if MODELS_FILE.exists():
    models = sorted(json.loads(MODELS_FILE.read_text()))
    MODEL_VARIABLE = {
        "name": "model",
        "label": "Model",
        "type": "custom",
        "query": ",".join(models),
        "options": [{"text": m, "value": m, "selected": False} for m in models],
        "includeAll": True,
        "multi": True,
        "allValue": ".*",
        "current": {"text": "All", "value": "$__all"},
    }
else:
    MODEL_VARIABLE = {
        "name": "model",
        "label": "Model",
        "type": "query",
        "datasource": {"type": "tempo", "uid": "tempo"},
        "refresh": 2,
        "sort": 1,
        "definition": "tracepress.model",
        "query": {"refId": "TempoDatasourceVariableQueryEditor-VariableQuery", "type": 1, "label": "tracepress.model"},
        "includeAll": True,
        "multi": True,
        "allValue": ".*",
        "current": {"text": "All", "value": "$__all"},
    }

PALETTE = ["green", "yellow", "blue", "orange", "purple", "red", "#8AB8FF", "#FF9830"]
MODEL_COLORS = dict(zip(models, PALETTE))


def model_colors(pattern="{}"):
    """Overrides giving each model the same color on every chart."""
    return [
        {
            "matcher": {"id": "byRegexp", "options": pattern.format(re.escape(m))},
            "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": c}}],
        }
        for m, c in MODEL_COLORS.items()
    ]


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


def by_pattern(pattern, *props):
    return {"matcher": {"id": "byRegexp", "options": pattern}, "properties": list(props)}


def by_name(name, *props):
    return {"matcher": {"id": "byName", "options": name}, "properties": list(props)}


RATE = [{"color": "red", "value": None}, {"color": "orange", "value": 0.4}, {"color": "green", "value": 0.6}]
VERDICTS = {"caught": "green", "false alarm": "orange", "missed": "red", "clean pass": "blue"}

TASK = "tracepress_key_task"
SHORT_TASK = {"type": "regex", "options": {"pattern": ".*/(.*)", "result": {"text": "$1"}}}
TASK_COLUMN = ({"id": "mappings", "value": [SHORT_TASK]}, {"id": "custom.width", "value": 230})


def with_zeros(expr: str, base: str) -> str:
    """`expr` by some labels, with 0 where `base` has rows but `expr` has none."""
    return f"({expr} or 0 * {base})"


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


def organize(columns: dict) -> dict:
    return {
        "id": "organize",
        "options": {
            "includeByName": {k: True for k in columns},
            "renameByName": columns,
            "indexByName": {k: i for i, k in enumerate(columns)},
        },
    }


# Rows newest first, so "first per key" is the latest. Loki sends them that way within a stream, but
# Grafana puts streams one after another, so a race split across streams would otherwise mix them.
NEWEST_FIRST = {"id": "sortBy", "options": {"sort": [{"field": "Time", "desc": True}]}}


def latest_by(key: str, columns) -> dict:
    """One row per `key`, with each column's newest value (rows come sorted by NEWEST_FIRST)."""
    fields = {key: {"operation": "groupby", "aggregations": []}}
    fields |= {c: {"operation": "aggregate", "aggregations": ["firstNotNull"]} for c in columns}
    return {"id": "groupBy", "options": {"fields": fields}}


def with_max(group_by: dict, column: str) -> dict:
    """`group_by` also taking the largest value of `column` per group."""
    group_by["options"]["fields"][column] = {"operation": "aggregate", "aggregations": ["max"]}
    return group_by


def latest(column: str) -> str:
    return f"{column} (firstNotNull)"


def gauge_cell(*extra) -> dict:
    return by_name(
        extra[0],
        {"id": "unit", "value": "percentunit"},
        {"id": "decimals", "value": 0},
        {"id": "custom.cellOptions", "value": {"type": "gauge", "mode": "basic", "valueDisplayMode": "text"}},
        {"id": "min", "value": 0},
        {"id": "max", "value": 1},
        {"id": "color", "value": {"mode": "thresholds"}},
        {"id": "thresholds", "value": {"mode": "absolute", "steps": RATE}},
        *extra[1:],
    )


def log_table(
    title, grid, expr, columns, desc, sort=None, overrides=(), numbers=(), between=(), after=(), max_lines=1000, **extra
):
    """A table of log records: their structured metadata as columns."""
    options = {"showHeader": True, "cellHeight": "sm"}
    if sort:
        options["sortBy"] = [{"displayName": sort, "desc": True}]
    return panel(
        "table",
        title,
        grid,
        [{"expr": expr + ' | line_format "."', "queryType": "range", "maxLines": max_lines}],
        description=desc,
        transformations=[
            {"id": "extractFields", "options": {"source": "labels", "replace": False}},
            NEWEST_FIRST,
            *between,
            organize(columns),
            {
                "id": "convertFieldType",
                "options": {"conversions": [{"targetField": n, "destinationType": "number"} for n in numbers]},
            },
            *after,
        ],
        fieldConfig={
            "defaults": {
                "custom": {"align": "auto", "filterable": True, "cellOptions": {"type": "auto", "wrapText": False}}
            },
            "overrides": list(overrides),
        },
        options=options,
        **extra,
    )


TIMESERIES_OPTIONS = {
    "legend": {"displayMode": "list", "placement": "bottom"},
    "tooltip": {"mode": "multi", "sort": "desc"},
}
BY_MODEL_RESULTS = count(RESULT, "tracepress_model")
RUNNING = f"(({count(STARTED)} - {count(RESULT)}) > 0 or vector(0))"
BY_MODEL_STARTED = count(STARTED, "tracepress_model")

# --- The race -----------------------------------------------------------------------------------
row("Leaderboard", 0)
stat("Trials launched", (0, 1, 4, 4), count(STARTED), "Trials whose first step has arrived.")
stat("Running now", (4, 1, 4, 4), RUNNING, "Launched and not yet finished.", color="blue")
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
    "Agent cost of the finished trials, as the harness reported it.",
    unit="currencyUSD",
    decimals=0,
)
stat(
    "Spent on failed runs",
    (20, 1, 4, 4),
    total(FAILED, "tracepress_cost_usd"),
    "Agent cost of the finished trials that failed.",
    unit="currencyUSD",
    decimals=0,
    color="red",
)
CALL_IT = {
    "tracepress_model": "Model",
    "Value #C": "Launched",
    "Value #A": "Finished",
    "Value #B": "Passed",
    "Pass rate": "Pass rate so far",
    "Worst case": "Worst case",
    "Best case": "Best case",
}
panel(
    "table",
    "Can you call it yet?",
    (8, 5, 16, 8),
    [
        instant(BY_MODEL_RESULTS, format="table"),
        instant(with_zeros(count(PASSED, "tracepress_model"), BY_MODEL_RESULTS), format="table"),
        instant(BY_MODEL_STARTED, format="table"),
    ],
    description="Pass rate so far is over finished trials, and fast trials finish first, so early on it misleads. "
    "The final score is always between the worst case (every unfinished trial fails) and the best case (every one "
    "passes); when two models' ranges stop overlapping, their order is settled.",
    transformations=[
        {"id": "merge", "options": {}},
        calc("Pass rate", "Value #B", "/", "Value #A"),
        calc("Worst case", "Value #B", "/", "Value #C"),
        calc("Failed", "Value #A", "-", "Value #B"),
        calc("Not failed", "Value #C", "-", "Failed"),
        calc("Best case", "Not failed", "/", "Value #C"),
        organize(CALL_IT),
        {"id": "sortBy", "options": {"sort": [{"field": "Worst case", "desc": True}]}},
    ],
    fieldConfig={
        "defaults": {"custom": {"align": "auto"}, "noValue": "0"},
        "overrides": [
            gauge_cell("Pass rate so far", {"id": "custom.width", "value": 170}),
            gauge_cell("Worst case", {"id": "custom.width", "value": 150}),
            gauge_cell("Best case", {"id": "custom.width", "value": 150}),
            by_name("Model", {"id": "custom.width", "value": 140}),
        ],
    },
    options={"showHeader": True, "cellHeight": "md"},
)
RESULTS_1H = count(RESULT, "tracepress_model", "1h")
panel(
    "timeseries",
    "Pass rate so far, by model",
    (0, 21, 8, 9),
    [
        series(
            f"{with_zeros(count(PASSED, 'tracepress_model', '1h'), RESULTS_1H)} / {RESULTS_1H}",
            "{{tracepress_model}}",
            step="10s",
        )
    ],
    description="Each model's pass rate over its finished trials, as the race goes on. The lead changes hands.",
    timeFrom="45m",  # about one race and its results; each point still counts the hour before it
    fieldConfig={
        "defaults": {
            "custom": {"lineWidth": 2, "fillOpacity": 0, "showPoints": "never", "lineInterpolation": "stepAfter"},
            "unit": "percentunit",
            "min": 0,
            "max": 1,
        },
        "overrides": model_colors(),
    },
    options=TIMESERIES_OPTIONS,
)


# --- Outcomes: one pie for everything, one per model ---------------------------------------------
OUTCOME_COLORS = {"Passed": "green", "Failed": "red", "Running": "blue"}


def outcome_pie(title, grid, legend="right", **extra):
    return panel(
        "piechart",
        title,
        grid,
        [
            instant(count(PASSED)),
            instant(count(FAILED)),
            instant(RUNNING),
        ],
        description="Trials passed, failed and still running.",
        fieldConfig={
            "defaults": {"decimals": 0, "color": {"mode": "fixed"}},
            "overrides": [
                {
                    "matcher": {"id": "byFrameRefID", "options": chr(65 + i)},
                    "properties": [
                        {"id": "displayName", "value": name},
                        {"id": "color", "value": {"mode": "fixed", "fixedColor": color}},
                    ],
                }
                for i, (name, color) in enumerate(OUTCOME_COLORS.items())
            ],
        },
        options={
            "pieType": "donut",
            "reduceOptions": {"calcs": ["lastNotNull"], "values": False, "fields": ""},
            "displayLabels": ["value"],
            "legend": {"displayMode": "list", "placement": legend, "values": ["value"], "showLegend": True},
            "tooltip": {"mode": "single"},
        },
        **extra,
    )


outcome_pie("All trials", (0, 5, 8, 8))
outcome_pie("$model", (0, 13, 4, 8), legend="bottom", repeat="model", repeatDirection="h", maxPerRow=6)


# --- Frontiers: pass rate against time and cost, moving as results land ---------------------------
FRONTIER = source("frontier")


def only(refid: str, transformation: dict) -> dict:
    """A transformation that applies to one query's frames."""
    return {**transformation, "filter": {"id": "byRefId", "options": refid}}


def frontier(title, grid, field, axis, flag, unit, desc, drop_zero=False):
    """Each model's latest point, and its Pareto frontier drawn as a line (both from extras.py's frontier)."""
    x, rate = latest(field), latest("tracepress_pass_rate")
    on = latest(flag)
    newest = latest_by("tracepress_model", [field, "tracepress_pass_rate", flag])
    numbers = {
        "id": "convertFieldType",
        "options": {"conversions": [{"targetField": f, "destinationType": "number"} for f in (x, rate)]},
    }

    def keep(field_name, condition):
        return {
            "id": "filterByValue",
            "options": {"type": "include", "match": "all", "filters": [{"fieldName": field_name, "config": condition}]},
        }

    def drop_zero_cost():
        return {
            "id": "filterByValue",
            "options": {
                "type": "exclude",
                "match": "any",
                "filters": [{"fieldName": x, "config": {"id": "lowerOrEqual", "options": {"value": 0}}}],
            },
        }

    query = {"expr": FRONTIER + ' | line_format "."', "queryType": "range", "maxLines": 2000}
    transformations = [
        {"id": "extractFields", "options": {"source": "labels", "replace": False}},
        NEWEST_FIRST,
        newest,
        numbers,
        *([drop_zero_cost()] if drop_zero else []),
        # B: the frontier, in order along the x axis, as one line
        only("B", keep(on, {"id": "equal", "options": {"value": "true"}})),
        only("B", {"id": "sortBy", "options": {"sort": [{"field": x}]}}),
        only("B", organize({x: axis, rate: "Frontier"})),
        # A: one point per model
        only("A", organize({"tracepress_model": "Model", x: axis, rate: "Pass rate"})),
        only(
            "A",
            {
                "id": "partitionByValues",
                "options": {"fields": ["Model"], "keepFields": False, "naming": {"asLabels": True}},
            },
        ),
    ]
    return panel(
        "xychart",
        title,
        grid,
        [query, query],
        description=desc,
        transformations=transformations,
        fieldConfig={
            "defaults": {
                "custom": {"show": "points", "pointSize": {"fixed": 14}, "pointShape": "circle", "fillOpacity": 70}
            },
            "overrides": [  # field names carry the model after partitioning: match by pattern
                by_pattern(
                    "Pass rate.*|Frontier",
                    {"id": "unit", "value": "percentunit"},
                    {"id": "decimals", "value": 0},
                    {"id": "min", "value": 0},
                    {"id": "max", "value": 1},
                ),
                by_pattern("Pass rate.*", {"id": "displayName", "value": "${__field.labels.Model}"}),
                by_pattern(
                    "Frontier",
                    {"id": "custom.show", "value": "lines"},
                    {"id": "custom.lineWidth", "value": 2},
                    {"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [10, 6]}},
                    {"id": "color", "value": {"mode": "fixed", "fixedColor": "text"}},
                ),
                by_pattern(
                    f"{axis}.*",
                    {"id": "unit", "value": unit},
                    {"id": "decimals", "value": 1},
                    {"id": "min", "value": 0},
                    {"id": "custom.axisLabel", "value": axis},
                ),
                *model_colors("^(Pass rate )?{}$"),
            ],
        },
        options={
            "mapping": "auto",
            "series": [],
            "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
            "tooltip": {"mode": "single"},
        },
    )


frontier(
    "Pareto frontier: pass rate vs time per trial",
    (8, 21, 8, 9),
    "tracepress_minutes_per_trial",
    "Minutes per trial",
    "tracepress_time_frontier",
    "m",
    "Each model's pass rate so far against its average agent time per finished trial. The dashed line is the "
    "Pareto frontier: models no other model beats on both. Up and to the left is better; it redraws as results land.",
)
frontier(
    "Pareto frontier: pass rate vs cost per trial",
    (16, 21, 8, 9),
    "tracepress_cost_per_trial",
    "Cost per trial",
    "tracepress_cost_frontier",
    "currencyUSD",
    "Each model's pass rate so far against its average cost per finished trial, as the harness reported it "
    "(models that report no cost are left out). The dashed line is the Pareto frontier.",
    drop_zero=True,
)

# --- Happening now ------------------------------------------------------------------------------
row("Running now", 30)
NOW = [
    "Time",
    "tracepress_model",
    TASK,
    "tracepress_steps_seen",
    "tracepress_elapsed_min",
    "gen_ai_evaluation_score_label",
    "tracepress_notes",
]
log_table(
    "Running trials",
    (0, 31, 24, 10),
    WARNING
    + " | keep "
    + ", ".join(["tracepress_key_trial", "tracepress_done", *NOW[1:]]),  # under Loki's 4 MB reply limit
    {
        latest("tracepress_model"): "Model",
        latest(TASK): "Task",
        latest("tracepress_elapsed_min"): "Running for",
        latest("tracepress_steps_seen"): "Steps",
        latest("gen_ai_evaluation_score_label"): "Judge",
        latest("tracepress_notes"): "The judge's notes so far",
    },
    "One row per running trial, with the judge's latest running note. Longest-running first: stragglers rise.",
    sort="Running for",
    between=[
        # a trial is done once any of its updates is final (its last two can share a timestamp)
        {
            "id": "convertFieldType",
            "options": {"conversions": [{"targetField": "tracepress_done", "destinationType": "number"}]},
        },
        with_max(latest_by("tracepress_key_trial", NOW), "tracepress_done"),
        {
            "id": "filterByValue",
            "options": {
                "type": "exclude",
                "match": "any",
                "filters": [
                    {"fieldName": "tracepress_done (max)", "config": {"id": "greaterOrEqual", "options": {"value": 1}}}
                ],
            },
        },
    ],
    numbers=("Running for", "Steps"),
    overrides=[
        by_name("Model", {"id": "custom.width", "value": 140}),
        by_name("Task", *TASK_COLUMN),
        by_name("Running for", {"id": "unit", "value": "m"}, {"id": "custom.width", "value": 100}),
        by_name("Steps", {"id": "custom.width", "value": 70}),
        by_name(
            "Judge",
            {"id": "custom.width", "value": 80},
            {"id": "custom.cellOptions", "value": {"type": "color-text"}},
            {
                "id": "mappings",
                "value": [
                    {
                        "type": "value",
                        "options": {"ok": {"color": "green", "index": 0}, "flagged": {"color": "orange", "index": 1}},
                    }
                ],
            },
        ),
    ],
    max_lines=4000,
    timeFrom="10m",  # recent updates only: a trial with none in 10m (2 agent-hours at 12x) is done
    hideTimeOverride=True,
)

# --- Tasks --------------------------------------------------------------------------------------
row("Tasks", 41)
BY_CELL = count(RESULT, f"{TASK}, tracepress_model")
panel(
    "table",
    "Task board: pass rate by model",
    (0, 42, 13, 12),
    [instant(f"{with_zeros(count(PASSED, f'{TASK}, tracepress_model'), BY_CELL)} / {BY_CELL}", format="table")],
    description="Each cell is a model's pass rate on a task so far; empty until one of its trials finishes.",
    transformations=[
        {
            "id": "groupingToMatrix",
            "options": {"columnField": "tracepress_model", "rowField": TASK, "valueField": "Value #A"},
        },
        {"id": "organize", "options": {"renameByName": {f"{TASK}\\tracepress_model": "Task"}}},
    ],
    fieldConfig={
        "defaults": {
            "unit": "percentunit",
            "decimals": 0,
            "color": {"mode": "thresholds"},
            "thresholds": {"mode": "absolute", "steps": RATE},
            "custom": {"align": "center", "width": 105, "cellOptions": {"type": "color-background", "mode": "basic"}},
        },
        "overrides": [
            by_name(
                "Task",
                *TASK_COLUMN,
                {"id": "custom.cellOptions", "value": {"type": "auto"}},
                {"id": "custom.align", "value": "left"},
                {"id": "custom.width", "value": 200},
            )
        ],
    },
    options={"showHeader": True, "cellHeight": "sm"},
)
log_table(
    "What each task asks",
    (13, 42, 11, 12),
    SUMMARY,
    {TASK: "Task", "gen_ai_evaluation_explanation": "What it asks"},
    "One line per task, written by an LM from the instructions the agent was given.",
    overrides=[by_name("Task", *TASK_COLUMN)],
    after=[{"id": "sortBy", "options": {"sort": [{"field": "Task"}]}}],
)
log_table(
    "How runs fail on each task (rewritten as failures land)",
    (0, 53, 24, 9),
    STORY,
    {TASK: "Task", latest("gen_ai_evaluation_explanation"): "How runs are failing"},
    "Per task, an LM's running summary of the failure diagnoses below, updated after each new failure.",
    between=[latest_by(TASK, ["gen_ai_evaluation_explanation"])],
    overrides=[by_name("Task", *TASK_COLUMN)],
    after=[{"id": "sortBy", "options": {"sort": [{"field": "Task"}]}}],
)

# --- Failure modes ------------------------------------------------------------------------------
row("Failure modes", 62)
panel(
    "barchart",
    "Failures by mode and model",
    (0, 63, 10, 11),
    [instant(count(FAILURE, "gen_ai_evaluation_score_label, tracepress_model"), format="table")],
    description="Each failed trial, diagnosed from the judge's notes, its last steps and its error.",
    transformations=[
        {
            "id": "groupingToMatrix",
            "options": {
                "columnField": "tracepress_model",
                "rowField": "gen_ai_evaluation_score_label",
                "valueField": "Value #A",
            },
        },
        {"id": "organize", "options": {"renameByName": {"gen_ai_evaluation_score_label\\tracepress_model": "Mode"}}},
        {"id": "sortBy", "options": {"sort": [{"field": "Mode"}]}},
    ],
    fieldConfig={
        "defaults": {"custom": {"fillOpacity": 85, "lineWidth": 0}, "decimals": 0, "min": 0},
        "overrides": model_colors(),
    },
    options={
        "orientation": "horizontal",
        "stacking": "normal",
        "xField": "Mode",
        "showValue": "never",
        "barWidth": 0.7,
        "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
        "tooltip": {"mode": "multi", "sort": "desc"},
    },
)
log_table(
    "Diagnoses, as failures land",
    (10, 63, 14, 11),
    FAILURE,
    {
        "Time": "Finished",
        "tracepress_model": "Model",
        TASK: "Task",
        "gen_ai_evaluation_score_label": "Mode",
        "gen_ai_evaluation_explanation": "What went wrong",
    },
    "One line per failed trial.",
    sort="Finished",
    overrides=[
        by_name("Finished", {"id": "custom.width", "value": 90}, {"id": "unit", "value": "time:HH:mm:ss"}),
        by_name("Model", {"id": "custom.width", "value": 130}),
        by_name("Task", *TASK_COLUMN[:1], {"id": "custom.width", "value": 190}),
        by_name("Mode", {"id": "custom.width", "value": 190}),
    ],
)

# --- Early warning ------------------------------------------------------------------------------
row("Early warning", 74)
CAUGHT = OUTCOME + ' | gen_ai_evaluation_score_label="caught"'
FALSE_ALARM = OUTCOME + ' | gen_ai_evaluation_score_label="false alarm"'
MISSED = OUTCOME + ' | gen_ai_evaluation_score_label="missed"'
log_table(
    "Alerts, as they fire",
    (0, 75, 14, 12),
    NEW_FLAG,
    {
        "Time": "Flagged",
        "tracepress_model": "Model",
        TASK: "Task",
        "tracepress_steps_seen": "At step",
        "gen_ai_evaluation_explanation": "What the judge saw",
    },
    "The first time the judge flags a trial as stuck or heading for failure, while the trial is still running.",
    sort="Flagged",
    overrides=[
        by_name("Flagged", {"id": "custom.width", "value": 90}, {"id": "unit", "value": "time:HH:mm:ss"}),
        by_name("Model", {"id": "custom.width", "value": 130}),
        by_name("Task", *TASK_COLUMN[:1], {"id": "custom.width", "value": 190}),
        by_name("At step", {"id": "custom.width", "value": 70}),
    ],
    numbers=("At step",),
)
stat(
    "Warnings that came true",
    (14, 75, 5, 4),
    f"{count(CAUGHT)} / ({count(CAUGHT)} + {count(FALSE_ALARM)})",
    "Of the finished trials the judge flagged, the share that failed (precision).",
    unit="percentunit",
    decimals=0,
    thresholds=RATE,
)
stat(
    "Failures flagged",
    (19, 75, 5, 4),
    f"{count(CAUGHT)} / ({count(CAUGHT)} + {count(MISSED)})",
    "Of the finished trials that failed, the share the judge flagged before the end (recall).",
    unit="percentunit",
    decimals=0,
    thresholds=RATE,
)
stat("Trials flagged", (14, 79, 5, 4), count(NEW_FLAG), "Trials the judge has flagged so far.", color="orange")
stat("Caught", (19, 79, 5, 4), count(CAUGHT), "Flagged, and it failed.", color="green")
stat("False alarms", (14, 83, 5, 4), count(FALSE_ALARM), "Flagged, but it passed.", color="orange")
stat("Failures missed", (19, 83, 5, 4), count(MISSED), "Failed without ever being flagged.", color="red")

# --- Notes: what the dashboard shows, in words ----------------------------------------------------

DOCS = "https://docs.tracepress.ai"


def note(text: str, y: int, h: int) -> None:
    """A full-width text note at row `y`, `h` rows tall; everything from `y` down moves down to fit."""
    for p in panels:
        if p["gridPos"]["y"] >= y:
            p["gridPos"]["y"] += h
    panels.append(
        {
            "id": len(panels) + 1,
            "type": "text",
            "title": "",
            "transparent": True,
            "gridPos": {"x": 0, "y": y, "w": 24, "h": h},
            "options": {"mode": "markdown", "content": text},
        }
    )


# Below the "Early warning" row's header (row 74), before its panels.
note(
    f"""\
**How well is the judge catching failures early?** Each alert fires while its run is still going. As
runs finish, the judge's calls are scored against how they ended: how often its warnings came true
(precision), how many failures it flagged (recall), and the failures it caught, missed or raised
false alarms on. Those outcomes are labels: [tune the judge's prompt with `optimize`]({DOCS}/cookbooks/optimize)
against them, and the next runs are watched by a judge that catches more failures, with fewer false
alarms, while they happen.""",
    75,
    3,
)

# Above everything.
note(
    f"""\
**Five coding agents on Terminal-Bench 4.1, monitored live.** We ran each model on a set of Harbor
tasks and replay those runs here, sped up, as if they all started together. As each run unfolds,
[TracePress](https://github.com/Ziems/tracepress) reads its trace step by step: an LM judge watches
for runs that look stuck or headed for failure, finished runs are scored and their failures
diagnosed, and every result streams into Grafana over OpenTelemetry as it happens.
[Docs]({DOCS}) · [This dashboard's code](https://github.com/Ziems/tracepress/tree/main/examples/grafana-harbor)""",
    0,
    3,
)

dashboard = {
    "uid": "tracepress-live-eval",
    "title": "TracePress: live eval",
    "tags": ["tracepress"],
    "timezone": "browser",
    "editable": True,
    "refresh": "10s",
    "time": {"from": "now-1h", "to": "now"},
    "schemaVersion": 39,
    "templating": {"list": [MODEL_VARIABLE]},
    "panels": panels,
}
(Path(__file__).parent.parent / "provisioning" / "dashboards" / "live-eval.json").write_text(
    json.dumps(dashboard, indent=2) + "\n"
)
print(f"wrote {len(panels)} panels")
