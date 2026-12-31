"""AI planner: the model proposes a plan of whitelisted operations; Python validates and executes it.
The model never receives the dataset, only column statistics (and sample values if the user opts in)."""
from __future__ import annotations

import json
import re

from ..engine.plan import DATETIME_PARTS, OPS, validate_plan
from ..engine.profiling import ai_summary
from .client import AIClient, AIError

SYSTEM = """You are a data-preparation planner inside a desktop app. You never write code.
You propose a plan using ONLY the operations listed below. A local Python engine will validate and
run the plan after the user approves each step.

Rules:
- Use exact column names from the data summary. Never touch the target column except where an operation allows it.
- Prefer the measured findings given to you (leakage suspects, id-like columns, duplicates) over guesses.
- Every action needs a short, plain-language "reason" (one sentence) a non-expert can understand.
- Mark risk "review" when the step could remove useful data or the evidence is uncertain, otherwise "low" or "medium".
- Keep the plan minimal and ordered: type fixes, duplicates, column drops, row drops, outliers, imputation (clean stage);
  target encoding, booleans, dates, text, categories, transforms, correlation, scaling (prepare stage).
- Respect what the chosen algorithm needs (numeric only? scaling? text kept as text?).
- Respond with ONE JSON object: {"actions":[{"op":"...","params":{...},"reason":"...","risk":"low|medium|review"}],"notes":"one or two sentences"}.
No markdown, no commentary outside the JSON."""


def _spec_text(stage: str) -> str:
    lines = []
    for op, spec in OPS[stage].items():
        ps = []
        for k, v in spec.items():
            if isinstance(v, list):
                ps.append(f'{k}: one of {v}')
            else:
                ps.append(f"{k}: {v}")
        lines.append(f'- {op}: {{{", ".join(ps)}}}')
    extra = f"\ndatetime_expand parts allowed: {DATETIME_PARTS}" if stage == "prepare" else ""
    if stage == "prepare":
        extra += '\nscale.columns may be "all_numeric".'
    return "\n".join(lines) + extra


def extract_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        return json.loads(t)
    except ValueError:
        pass
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except ValueError:
            pass
    raise AIError("The model did not return valid JSON.")


class AIPlanner:
    def __init__(self, client: AIClient, share_samples: bool = False):
        self.client, self.share = client, share_samples

    def propose(self, stage: str, ctx: dict, profile: dict, findings: dict | None, columns: list[str],
                issues: list[dict] | None = None) -> tuple[list[dict], str, list[str]]:
        algo = ctx["algo"]
        payload = {
            "stage": stage, "task": ctx["task"], "target": ctx.get("target"), "target_kind": ctx["kind"],
            "algorithm": {"name": algo.name, "numeric_only": algo.numeric_only, "scaling": algo.scale,
                          "handles_missing": algo.nan_ok, "text_handling": algo.text_mode, "note": algo.note},
            "data": ai_summary(profile, self.share),
        }
        if findings:
            payload["measured_findings"] = findings
        if issues:
            payload["remaining_issues_to_fix"] = [{"message": i["message"], "columns": i["columns"][:20]} for i in issues]
        user = (f"Available operations for the {stage} stage:\n{_spec_text(stage)}\n\n"
                f"Context:\n{json.dumps(payload, default=str)}\n\nReturn the JSON plan.")
        raw = self.client.chat(SYSTEM, user, json_mode=True)
        data = extract_json(raw)
        actions, warns = validate_plan(data.get("actions", []), columns, stage, ctx.get("target"), source="ai")
        return actions, str(data.get("notes", ""))[:400], warns

    def narrate(self, facts: dict) -> str:
        system = ("You write the closing summary of a data-preparation report for a non-expert. "
                  "Use only the numbers provided; do not invent any. 120-180 words, plain prose, "
                  "no headings or bullet points. Cover: how data quality changed and why, what the main fixes were, "
                  "which algorithm looks best and one caution.")
        return self.client.chat(system, json.dumps(facts, default=str), json_mode=False, max_tokens=700).strip()


def findings_from_facts(facts: dict) -> dict:
    return {
        "duplicate_rows_in_sample": facts["duplicate_rows"],
        "columns_over_missing_limit": facts["high_missing"],
        "constant_columns": facts["constant"],
        "id_like_columns": facts["id_like"],
        "duplicate_columns": facts["dup_columns"],
        "leakage_suspects": [{"column": r["column"], "single_column_score": r["score"], "risk": r["risk"],
                              "similar_name": r["name_match"]} for r in facts["leakage"]],
        "category_columns_with_spelling_variants": facts.get("case_variants", []),
        "numeric_text_columns": [c for c, k in facts["kinds"].items() if k == "numeric_text"],
        "date_text_columns": [c for c, k in facts["kinds"].items() if k == "datetime_text"],
    }
