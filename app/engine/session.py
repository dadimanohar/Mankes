"""One working session: load -> clean -> prepare -> benchmark -> report.

The UI is a thin layer over this class, which is also what the automated tests drive.
"""
from __future__ import annotations

import json
import os

import pandas as pd

from . import charts
from .catalog import AUTO, NO_TARGET, get_algo, target_kind
from .clean import apply_clean_action
from .io import load_dataset
from .plan import describe, number, short_label, validate_plan
from .planner_local import gather_facts, plan_clean, plan_prepare
from .prepare import PreparePipeline
from .profiling import profile_df
from .quality import score_dataset, verify
from .recommend import run_benchmark


class Session:
    def __init__(self):
        self.reset()

    def reset(self):
        self.df_raw = self.df_clean = self.df_ready = None
        self._configured = False
        self.info: dict = {}
        self.task, self.target, self.algo_name = "Regression", None, AUTO
        self.pipeline: PreparePipeline | None = None
        self.logs = {"clean": [], "prepare": []}
        self.issues = {"clean": [], "prepare": []}
        self.plan_notes = {"clean": "", "prepare": ""}
        self.used_ai = {"clean": False, "prepare": False}
        self.scores: dict = {}
        self.bench: dict | None = None
        self.summary = ""

    # --------------------------------------------------------------- setup
    def load(self, path: str, progress=None):
        self.reset()
        self.df_raw, self.info = load_dataset(path, progress)
        return self.info

    def configure(self, task: str, target: str | None, algo_name: str | None):
        self.task = task
        self.target = None if (task in NO_TARGET or task == "Reinforcement Learning") else (target or None)
        self.algo_name = algo_name or AUTO
        self._configured = True
        self.scores, self.bench = {}, None

    def target_ready(self) -> bool:
        """True once the goal screen has been confirmed (setup validated)."""
        return self.df_raw is not None and getattr(self, "_configured", False)

    @property
    def ctx(self) -> dict:
        y = self.df_raw[self.target] if (self.df_raw is not None and self.target in self.df_raw.columns) else None
        done = {type(s).__name__ for s in (self.pipeline.steps if self.pipeline else [])}
        names = {"Scale": "scale", "LogTransform": "log_transform", "DropCorrelated": "drop_correlated"}
        return {"task": self.task, "target": self.target, "kind": target_kind(self.task, y),
                "algo": get_algo(self.task, self.algo_name), "done_ops": {names[d] for d in done if d in names}}

    def validate_setup(self) -> str | None:
        if self.df_raw is None:
            return "Load a dataset first."
        if self.task in ("Regression", "Classification", "Deep Learning", "NLP") and not self.target:
            return "Choose the target column (the value you want to predict)."
        if self.target and self.task == "Regression":
            from .profiling import column_kind
            if column_kind(self.df_raw[self.target]) not in ("numeric", "numeric_text"):
                return f"'{self.target}' is not numeric, so it cannot be a regression target. Try Classification."
        return None

    # ------------------------------------------------------------- stages
    def _source(self, stage: str) -> pd.DataFrame:
        if stage == "clean":
            return self.df_raw
        return self.df_clean if self.df_clean is not None else self.df_raw

    def propose(self, stage: str, ai=None, progress=None) -> dict:
        """Build a plan. With an AIPlanner the model proposes; local rules are the fallback."""
        from ..ai.planner_ai import findings_from_facts
        df, ctx = self._source(stage), self.ctx
        warns: list[str] = []
        if progress:
            progress(0.1, "Measuring the data")
        facts = gather_facts(df, ctx) if stage == "clean" else None
        local = plan_clean(df, ctx, facts) if stage == "clean" else plan_prepare(df, ctx)
        actions, notes, used_ai = local, "Rule-based plan (no AI used).", False
        if ai is not None:
            if progress:
                progress(0.4, "Asking the AI for a plan")
            try:
                prof = facts["profile"] if facts else profile_df(df, self.target)
                found = findings_from_facts(facts) if facts else None
                acts, notes, w = ai.propose(stage, ctx, prof, found, list(df.columns), self.issues[stage] or None)
                warns += w
                if acts:
                    actions, used_ai = number(acts, stage), True
                else:
                    warns.append("The AI returned no usable steps; showing the rule-based plan instead.")
            except Exception as e:  # noqa: BLE001
                warns.append(f"AI unavailable ({e}). Showing the rule-based plan instead.")
        for a in actions:
            a["title"] = describe(a)
        self.plan_notes[stage], self.used_ai[stage] = notes, used_ai
        if progress:
            progress(1.0, "Plan ready")
        return {"actions": actions, "notes": notes, "warnings": warns, "used_ai": used_ai}

    def apply(self, stage: str, actions: list[dict], progress=None) -> dict:
        """Run the approved actions locally, then re-check the result."""
        ctx = self.ctx
        df = self._source(stage).copy()
        if stage == "clean":
            self.logs["clean"] = []
        else:
            self.logs["prepare"], self.pipeline = [], PreparePipeline(self.target)
        valid, warns = validate_plan(actions, list(df.columns), stage, self.target, source="user")
        by_id = {a["id"]: a for a in actions}
        for i, a in enumerate(actions):
            if progress:
                progress(i / max(1, len(actions)), describe(a))
            va, _ = validate_plan([a], list(df.columns), stage, self.target, source=a.get("source", "local"))
            if not va:
                self.logs[stage].append({"op": a["op"], "title": describe(a), "detail": "skipped: no longer applicable",
                                         "source": a.get("source", ""), "rows_before": len(df), "rows_after": len(df),
                                         "cols_before": df.shape[1], "cols_after": df.shape[1]})
                continue
            va[0]["title"] = a.get("title") or describe(a)
            va[0]["source"] = a.get("source", "local")
            if stage == "clean":
                df, log = apply_clean_action(df, va[0], ctx)
            else:
                df, log = self.pipeline.apply(df, va[0])
            log["short"] = short_label(va[0])
            self.logs[stage].append(log)
        if stage == "clean":
            self.df_clean, self.df_ready = df, None
            self.pipeline, self.bench, self.scores = None, None, {}
        else:
            self.df_ready, self.bench = df, None
            self.scores.pop("after", None)
        self.issues[stage] = verify(df, self.ctx, stage)
        if progress:
            progress(1.0, "Re-check complete")
        return {"rows": len(df), "cols": df.shape[1], "issues": self.issues[stage], "logs": self.logs[stage]}

    def undo(self, stage: str):
        if stage == "clean":
            self.df_clean = self.df_ready = self.pipeline = None
            self.logs = {"clean": [], "prepare": []}
        else:
            self.df_ready = self.pipeline = None
            self.logs["prepare"] = []
        self.issues[stage] = []
        self.scores, self.bench = {}, None

    # ---------------------------------------------------- scoring/benchmark
    @property
    def final_df(self) -> pd.DataFrame | None:
        return self.df_ready if self.df_ready is not None else self.df_clean

    def compute_scores(self, progress=None) -> dict:
        ctx = self.ctx
        if progress:
            progress(0.1, "Scoring the original data")
        if "before" not in self.scores:
            self.scores["before"] = score_dataset(self.df_raw, ctx)
        if progress:
            progress(0.6, "Scoring the prepared data")
        self.scores["after"] = score_dataset(self.final_df, ctx)
        if progress:
            progress(1.0, "Scores ready")
        return self.scores

    def benchmark(self, progress=None) -> dict:
        ready = self.final_df
        self.bench = run_benchmark(ready, self.df_clean if self.df_clean is not None else self.df_raw,
                                   self.ctx, progress)
        return self.bench

    # ------------------------------------------------------------ narrative
    def facts_for_summary(self) -> dict:
        b, a = self.scores.get("before"), self.scores.get("after")
        changes = [{"step": l["title"], "result": l["detail"]} for st in ("clean", "prepare") for l in self.logs[st]
                   if "skipped" not in l["detail"]]
        return {"task": self.task, "target": self.target, "algorithm_selected": self.algo_name,
                "score_before": b and b["overall"], "score_after": a and a["overall"],
                "components_before": b and b["components"], "components_after": a and a["components"],
                "rows_before": len(self.df_raw), "rows_after": len(self.final_df),
                "columns_before": self.df_raw.shape[1], "columns_after": self.final_df.shape[1],
                "changes": changes[:25],
                "benchmark": [{"name": r["name"], "metric": r["metric"], "score": round(r["score"], 4)
                               if r["score"] == r["score"] and abs(r["score"]) != float("inf") else None,
                               "note": r["extra"]} for r in (self.bench or {}).get("results", [])],
                "best_algorithm": (self.bench or {}).get("best")}

    def local_summary(self) -> str:
        f = self.facts_for_summary()
        b, a = f["score_before"], f["score_after"]
        parts = [f"Data quality moved from {b:.0f} to {a:.0f} out of 100 for {self.task.lower()}"
                 + (f" (target: {self.target})." if self.target else ".")]
        comp_b, comp_a = f["components_before"], f["components_after"]
        gains = sorted(((comp_a[k] - comp_b[k], k) for k in comp_b), reverse=True)
        top = [f"{k.lower()} ({comp_b[k]:.0f} to {comp_a[k]:.0f})" for g, k in gains[:3] if g >= 1]
        if top:
            parts.append("The biggest gains came from " + ", ".join(top) + ".")
        dr = f["rows_before"] - f["rows_after"]
        parts.append(f"The dataset went from {f['rows_before']:,} rows and {f['columns_before']} columns to "
                     f"{f['rows_after']:,} rows and {f['columns_after']} columns"
                     + (f"; {dr:,} rows were removed (duplicates, empty targets and extreme outliers)." if dr > 0 else "."))
        if f["best_algorithm"]:
            top_r = next(r for r in self.bench["results"] if r["name"] == f["best_algorithm"])
            sc = f" with {top_r['metric']} {top_r['score']:.3f}" if top_r["score"] == top_r["score"] else ""
            parts.append(f"{f['best_algorithm']} looks like the best starting point{sc}. {self.bench['caveat']}")
        remaining = [i["message"] for st in ("clean", "prepare") for i in self.issues[st] if i["level"] == "error"]
        if remaining:
            parts.append("Unresolved checks: " + " ".join(remaining[:3]))
        return " ".join(parts)

    def make_summary(self, ai=None) -> str:
        text = ""
        if ai is not None:
            try:
                text = ai.narrate(self.facts_for_summary())
            except Exception:  # noqa: BLE001
                text = ""
        self.summary = text or self.local_summary()
        return self.summary

    # --------------------------------------------------------------- charts
    def figures(self) -> dict:
        b, a = self.scores["before"], self.scores["after"]
        logs = self.logs["clean"] + self.logs["prepare"]
        final = self.final_df
        figs = {"gauges": charts.score_gauges(b, a), "components": charts.component_bars(b, a),
                "missing": charts.missing_chart(self.df_raw, final),
                "distributions": charts.distributions(self._typed_raw(),
                                                      self.df_clean if self.df_clean is not None else final, self.target),
                "changes": charts.changes_chart(logs)}
        if self.bench and self.bench["results"]:
            figs["benchmark"] = charts.benchmark_chart(self.bench["results"])
        return figs

    def _typed_raw(self) -> pd.DataFrame:
        from .profiling import is_text, to_numeric_clean
        d = self.df_raw
        out = {}
        for c in d.columns:
            if is_text(d[c]):
                t = to_numeric_clean(d[c])
                out[c] = t if t.notna().mean() >= 0.95 else d[c]
            else:
                out[c] = d[c]
        return pd.DataFrame(out)

    # --------------------------------------------------------------- export
    def export(self, folder: str) -> list[str]:
        from .report import write_report
        os.makedirs(folder, exist_ok=True)
        paths = []
        if self.df_clean is not None:
            p = os.path.join(folder, "cleaned_dataset.csv")
            self.df_clean.to_csv(p, index=False)
            paths.append(p)
        if self.df_ready is not None:
            p = os.path.join(folder, "model_ready_dataset.csv")
            self.df_ready.to_csv(p, index=False)
            paths.append(p)
        if self.pipeline is not None:
            p = os.path.join(folder, "prepare_pipeline.pkl")
            self.pipeline.save(p)
            paths.append(p)
        p = os.path.join(folder, "change_log.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"task": self.task, "target": self.target, "algorithm": self.algo_name,
                       "clean": self.logs["clean"], "prepare": self.logs["prepare"],
                       "scores": self.scores}, f, indent=2, default=str)
        paths.append(p)
        p = os.path.join(folder, "quality_report.html")
        write_report(self, p)
        paths.append(p)
        return paths
