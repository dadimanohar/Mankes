"""The five pages: Data, Setup, Clean, Prepare, Results."""
from __future__ import annotations

import os
import subprocess
import sys
from tkinter import filedialog

import customtkinter as ctk

from ..engine.catalog import AUTO, NO_TARGET, TASKS, algos_for, get_algo
from ..engine.quality import FORMULAS
from . import theme as T
from .widgets import FigureView, PlanView, Table, issue_list


class Page(ctk.CTkFrame):
    title = ""
    subtitle = ""

    def __init__(self, app):
        super().__init__(app.content, fg_color="transparent")
        self.app = app
        self.s = app.session
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=28, pady=(24, 10))
        T.label(head, self.title, 24, "bold").pack(anchor="w")
        T.label(head, self.subtitle, 13, color=T.MUTED, wraplength=760, justify="left").pack(anchor="w", pady=(2, 0))

    def on_show(self):
        pass


# --------------------------------------------------------------------------- 1 Data
class DataPage(Page):
    title = "1 · Load your data"
    subtitle = "CSV, TSV, Excel, Parquet or JSON, up to 1 GB. The file stays on this PC."

    def __init__(self, app):
        super().__init__(app)
        c = T.card(self)
        c.pack(fill="both", expand=True, padx=28, pady=(0, 20))
        bar = ctk.CTkFrame(c, fg_color="transparent")
        bar.pack(fill="x", padx=18, pady=16)
        T.primary(bar, "Open dataset…", self.open_file, width=160).pack(side="left")
        self.info = T.label(bar, "No file loaded yet.", 13, color=T.MUTED)
        self.info.pack(side="left", padx=16)
        self.table = Table(c, ["—"], height=16)
        self.table.pack(fill="both", expand=True, padx=18, pady=(0, 10))
        foot = ctk.CTkFrame(c, fg_color="transparent")
        foot.pack(fill="x", padx=18, pady=(0, 16))
        self.next_btn = T.primary(foot, "Continue  →", lambda: app.show("setup"), width=150)
        self.next_btn.pack(side="right")
        self.next_btn.configure(state="disabled")

    def open_file(self):
        if self.app.busy:
            return
        path = filedialog.askopenfilename(title="Choose a dataset", filetypes=[
            ("Datasets", "*.csv *.tsv *.txt *.xlsx *.xls *.xlsm *.parquet *.json"), ("All files", "*.*")])
        if not path:
            return
        self.app.run_bg(lambda prog: self.s.load(path, prog), self._loaded, "Reading file")

    def _loaded(self, info):
        df = self.s.df_raw
        self.info.configure(text=f"{os.path.basename(info['path'])}  ·  {info['rows']:,} rows × {info['cols']} columns  ·  "
                                 f"{info['size_mb']} MB", text_color=T.INK)
        head = df.head(200)
        t = self.table
        t.tree.configure(columns=list(df.columns))
        for col in df.columns:
            t.tree.heading(col, text=col)
            t.tree.column(col, width=max(80, min(170, 9 * len(col) + 30)), anchor="w", stretch=False)
        t.fill(head.values.tolist())
        self.next_btn.configure(state="normal")
        self.app.on_data_loaded()


# --------------------------------------------------------------------------- 2 Setup
class SetupPage(Page):
    title = "2 · What do you want to build?"
    subtitle = "Pick the kind of model and the algorithm. The app will shape the data to suit that algorithm."

    def __init__(self, app):
        super().__init__(app)
        c = T.card(self)
        c.pack(fill="x", padx=28, pady=(0, 14))
        self.task = ctk.StringVar(value=TASKS[0])
        self.target = ctk.StringVar(value="")
        self.algo = ctk.StringVar(value=AUTO)
        body = ctk.CTkFrame(c, fg_color="transparent")
        body.pack(fill="x", padx=22, pady=18)
        T.label(body, "Task", 12, "bold", color=T.MUTED).grid(row=0, column=0, sticky="w")
        T.menu(body, TASKS, self.task, self._task_changed, 300).grid(row=1, column=0, sticky="w", padx=(0, 24))
        T.label(body, "Target column (what to predict)", 12, "bold", color=T.MUTED).grid(row=0, column=1, sticky="w")
        self.target_menu = T.menu(body, [""], self.target, None, 300)
        self.target_menu.grid(row=1, column=1, sticky="w")
        T.label(body, "Algorithm", 12, "bold", color=T.MUTED).grid(row=2, column=0, sticky="w", pady=(16, 0))
        self.algo_menu = T.menu(body, [AUTO], self.algo, self._algo_changed, 624)
        self.algo_menu.grid(row=3, column=0, columnspan=2, sticky="w")
        self.note = T.label(c, "", 12, color=T.MUTED, wraplength=720, justify="left")
        self.note.pack(anchor="w", padx=22, pady=(0, 6))
        self.err = T.label(c, "", 12, "bold", color=T.BAD, wraplength=720, justify="left")
        self.err.pack(anchor="w", padx=22)
        foot = ctk.CTkFrame(c, fg_color="transparent")
        foot.pack(fill="x", padx=22, pady=16)
        T.primary(foot, "Continue  →", self._go, width=150).pack(side="right")
        self._task_changed(TASKS[0])

    def on_show(self):
        df = self.s.df_raw
        if df is None:
            return
        cols = list(df.columns)
        self.target_menu.configure(values=cols)
        if self.target.get() not in cols:
            self.target.set(cols[-1])
        self._task_changed(self.task.get())

    def _task_changed(self, task):
        names = [AUTO] + [a.name for a in algos_for(task)]
        self.algo_menu.configure(values=names)
        if self.algo.get() not in names:
            self.algo.set(AUTO)
        needs = task not in NO_TARGET and task != "Reinforcement Learning"
        self.target_menu.configure(state="normal" if needs else "disabled")
        self._algo_changed(self.algo.get())

    def _algo_changed(self, _):
        task = self.task.get()
        a = get_algo(task, self.algo.get())
        extra = ""
        if task in NO_TARGET:
            extra = "No target column is needed for this task.  "
        if task == "Reinforcement Learning":
            extra = "Use logged transitions: state columns plus action, reward, next state and done.  "
        self.note.configure(text=extra + (a.note or ""))

    def _go(self):
        if self.app.busy:
            return
        self.s.configure(self.task.get(), self.target.get(), self.algo.get())
        err = self.s.validate_setup()
        self.err.configure(text=err or "")
        if not err:
            self.app.refresh_steps()
            self.app.show("clean")


# --------------------------------------------------------------------------- 3 / 4 Stage
class StagePage(Page):
    stage = "clean"
    prev = "setup"
    nxt = "prepare"

    def __init__(self, app):
        super().__init__(app)
        c = T.card(self)
        c.pack(fill="both", expand=True, padx=28, pady=(0, 20))
        top = ctk.CTkFrame(c, fg_color="transparent")
        top.pack(fill="x", padx=18, pady=(16, 6))
        self.plan_btn = T.primary(top, self.plan_label, self.build_plan, width=190)
        self.plan_btn.pack(side="left")
        self.ai_note = T.label(top, "", 12, color=T.MUTED)
        self.ai_note.pack(side="left", padx=14)
        self.status = T.label(c, "", 12, color=T.MUTED, wraplength=760, justify="left")
        self.status.pack(anchor="w", padx=20)
        self.plan = PlanView(c, height=250)
        self.plan.pack(fill="both", expand=True, padx=12, pady=6)
        self.plan.set_plan([], self.empty_text)
        mid = ctk.CTkFrame(c, fg_color="transparent")
        mid.pack(fill="x", padx=18, pady=(4, 0))
        self.apply_btn = T.primary(mid, "Apply selected steps", self.apply, width=200)
        self.apply_btn.pack(side="left")
        self.apply_btn.configure(state="disabled")
        self.improve_btn = T.secondary(mid, "Ask AI to improve the plan", lambda: self.build_plan(fix=True), width=210)
        self.result = ctk.CTkFrame(c, fg_color="#f6f9fd", corner_radius=10)
        self.result.pack(fill="x", padx=18, pady=10)
        foot = ctk.CTkFrame(c, fg_color="transparent")
        foot.pack(fill="x", padx=18, pady=(0, 16))
        T.secondary(foot, "←  Back", lambda: app.show(self.prev), width=110).pack(side="left")
        self.next_btn = T.primary(foot, "Continue  →", lambda: app.show(self.nxt), width=150)
        self.next_btn.pack(side="right")
        self.next_btn.configure(state="disabled")

    def on_show(self):
        self.ai_note.configure(text="Planner: AI proposes, rules double-check" if self.app.ai_planner()
                               else "Planner: built-in rules (no AI connected)")

    def _source_ok(self) -> bool:
        return True

    def build_plan(self, fix=False):
        if self.app.busy or not self._source_ok():
            return
        ai = self.app.ai_planner()
        self.status.configure(text="", text_color=T.MUTED)
        self.app.run_bg(lambda prog: self.s.propose(self.stage, ai, prog), self._planned, "Building plan")

    def _planned(self, res):
        self.plan.set_plan(res["actions"], self.empty_text)
        msg = res["notes"] if res["used_ai"] else ""
        if res["warnings"]:
            msg = (msg + "   " if msg else "") + " ".join(res["warnings"][:3])
        self.status.configure(text=("AI notes: " if res["used_ai"] else "") + msg if msg else "",
                              text_color=T.WARN if res["warnings"] else T.MUTED)
        self.apply_btn.configure(state="normal")

    def apply(self):
        if self.app.busy:
            return
        chosen = self.plan.selected()
        if not chosen:
            self.status.configure(text="Tick at least one step, or press Continue to skip.", text_color=T.WARN)
            return
        self.app.run_bg(lambda prog: self.s.apply(self.stage, chosen, prog), self._applied, "Running steps locally")

    def _applied(self, res):
        for w in self.result.winfo_children():
            w.destroy()
        T.label(self.result, f"Result: {res['rows']:,} rows × {res['cols']} columns", 13, "bold").pack(
            anchor="w", padx=14, pady=(10, 4))
        issue_list(self.result, res["issues"])
        ctk.CTkFrame(self.result, height=8, fg_color="transparent").pack()
        errors = any(i["level"] == "error" for i in res["issues"])
        if errors and self.app.ai_planner():
            self.improve_btn.pack(side="left", padx=10)
        else:
            self.improve_btn.pack_forget()
        self.next_btn.configure(state="normal")
        self.app.refresh_steps()


class CleanPage(StagePage):
    stage = "clean"
    title = "3 · Clean the data"
    subtitle = ("Duplicates, missing values, outliers, wrong types and data leakage. The AI suggests, "
                "you approve, and Python runs it on this PC, then checks the result again.")
    plan_label = "Suggest cleaning steps"
    empty_text = "Press “Suggest cleaning steps” to build a plan."
    prev, nxt = "setup", "prepare"


class PreparePage(StagePage):
    stage = "prepare"
    title = "4 · Prepare for your algorithm"
    subtitle = ("Text, dates and categories are converted into numbers the chosen algorithm can use, "
                "with scaling where it helps.")
    plan_label = "Suggest preparation steps"
    empty_text = "Press “Suggest preparation steps” to build a plan."
    prev, nxt = "clean", "results"

    def _source_ok(self):
        if self.s.df_clean is None:
            self.status.configure(text="Run the cleaning step first.", text_color=T.WARN)
            return False
        return True

    def on_show(self):
        super().on_show()
        if self.s.df_clean is None:
            self.status.configure(text="Run the cleaning step first.", text_color=T.WARN)
        elif not self.plan.rows:
            self.build_plan()


# --------------------------------------------------------------------------- 5 Results
class ResultsPage(Page):
    title = "5 · Results"
    subtitle = "Data quality before and after, the algorithm that fits best, and a plain-language summary."

    def __init__(self, app):
        super().__init__(app)
        self.holder = T.card(self)
        self.holder.pack(fill="both", expand=True, padx=28, pady=(0, 20))
        self.start = ctk.CTkFrame(self.holder, fg_color="transparent")
        self.start.pack(expand=True)
        T.label(self.start, "Ready to measure the improvement and test algorithms.", 14).pack(pady=(0, 4))
        T.label(self.start, "This runs a quick cross-validated test on a sample of your data.", 12, color=T.MUTED).pack(
            pady=(0, 14))
        T.primary(self.start, "Run final check", self.run, width=190).pack()
        self.body = None

    def run(self):
        if self.app.busy:
            return
        if self.s.final_df is None:
            self.app.toast("Clean the data first.")
            return
        ai = self.app.ai_planner()

        def work(prog):
            self.s.compute_scores(lambda f, m: prog(f * 0.2, m))
            self.s.benchmark(lambda f, m: prog(0.2 + f * 0.7, m))
            prog(0.92, "Writing summary")
            self.s.make_summary(ai)
            return True
        self.app.run_bg(work, lambda _: self._show(), "Final check")

    def _show(self):
        self.start.pack_forget()
        if self.body is not None:
            self.body.destroy()
        s = self.s
        b, a = s.scores["before"], s.scores["after"]
        figs = s.figures()
        self.body = ctk.CTkFrame(self.holder, fg_color="transparent")
        self.body.pack(fill="both", expand=True, padx=12, pady=12)
        bar = ctk.CTkFrame(self.body, fg_color="transparent")
        bar.pack(fill="x", padx=6, pady=(0, 6))
        T.primary(bar, "Export results…", self.export, width=160).pack(side="right")
        T.secondary(bar, "Run again", self.run, width=110).pack(side="right", padx=8)
        tabs = ctk.CTkTabview(self.body, fg_color="transparent", segmented_button_selected_color=T.ACCENT,
                              segmented_button_selected_hover_color=T.ACCENT_HOVER,
                              segmented_button_unselected_color="#e8eff9", segmented_button_unselected_hover_color="#d9e6f6",
                              text_color=T.INK)
        tabs.pack(fill="both", expand=True)
        for name in ("Overview", "Score details", "Data changes", "Algorithms"):
            tabs.add(name)

        ov = tabs.tab("Overview")
        tiles = ctk.CTkFrame(ov, fg_color="transparent")
        tiles.pack(fill="x", pady=(4, 8))
        for i, (ttl, val, col) in enumerate([("Quality before", b["overall"], T.MUTED), ("Quality after", a["overall"], T.ACCENT),
                                             ("Change", a["overall"] - b["overall"], T.GOOD)]):
            t = T.card(tiles, fg_color="#f8fbff")
            t.grid(row=0, column=i, padx=6, sticky="ew")
            tiles.grid_columnconfigure(i, weight=1)
            T.label(t, ttl, 12, color=T.MUTED).pack(anchor="w", padx=16, pady=(12, 0))
            T.label(t, (f"{val:+.0f}" if i == 2 else f"{val:.0f}") + ("" if i == 2 else " / 100"), 28, "bold",
                    color=col).pack(anchor="w", padx=16, pady=(0, 12))
        FigureView(ov, figs["gauges"], height=200).pack(fill="x", padx=6, pady=4)
        box = ctk.CTkTextbox(ov, height=130, fg_color="#f8fbff", text_color=T.INK, font=T.f(13), wrap="word",
                             corner_radius=10, border_width=1, border_color=T.BORDER)
        box.pack(fill="x", padx=6, pady=6)
        box.insert("1.0", s.summary)
        box.configure(state="disabled")

        sd = tabs.tab("Score details")
        FigureView(sd, figs["components"], height=250).pack(fill="x", padx=6, pady=4)
        tb = Table(sd, ["Component", "Before", "After", "Why / how it is measured"], height=7,
                   widths={"Component": 110, "Before": 60, "After": 60, "Why / how it is measured": 520})
        tb.pack(fill="both", expand=True, padx=6, pady=6)
        tb.fill([[k, f"{b['components'][k]:.0f}", f"{a['components'][k]:.0f}", FORMULAS[k] + "  Now: " + a["notes"][k]]
                 for k in b["components"]])

        dc = ctk.CTkScrollableFrame(tabs.tab("Data changes"), fg_color="transparent")
        dc.pack(fill="both", expand=True)
        for k in ("missing", "distributions", "changes"):
            FigureView(dc, figs[k], height=300).pack(fill="x", padx=6, pady=6)

        al = tabs.tab("Algorithms")
        if "benchmark" in figs:
            FigureView(al, figs["benchmark"], height=240).pack(fill="x", padx=6, pady=4)
        tb = Table(al, ["Algorithm", "Metric", "Score", "Note"], height=7,
                   widths={"Algorithm": 230, "Metric": 140, "Score": 70, "Note": 330})
        tb.pack(fill="both", expand=True, padx=6, pady=6)
        rows = []
        for r in (s.bench or {}).get("results", []):
            sc = "" if (r["score"] != r["score"] or abs(r["score"]) == float("inf")) else f"{r['score']:.3f}"
            rows.append([r["name"] + ("  ★ best" if r["name"] == s.bench["best"] else ""), r["metric"], sc, r["extra"]])
        tb.fill(rows)
        notes = " ".join((s.bench or {}).get("notes", []) + [(s.bench or {}).get("caveat", "")])
        T.label(al, notes, 12, color=T.MUTED, wraplength=760, justify="left").pack(anchor="w", padx=8, pady=4)

    def export(self):
        folder = filedialog.askdirectory(title="Choose where to save the results")
        if not folder:
            return
        out = os.path.join(folder, "ManKes results")
        self.app.run_bg(lambda prog: self.s.export(out), lambda paths: self._exported(out), "Saving files")

    def _exported(self, folder):
        self.app.toast(f"Saved to {folder}")
        try:
            if sys.platform.startswith("win"):
                os.startfile(folder)  # noqa: S606
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
        except OSError:
            pass
