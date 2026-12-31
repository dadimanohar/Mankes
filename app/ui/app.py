"""Main window: sidebar steps, status bar, background task runner."""
from __future__ import annotations

import os
import queue
import sys
import threading

import customtkinter as ctk
from PIL import Image

from .. import __version__, config
from ..ai.client import PROVIDERS, AIClient
from ..ai.planner_ai import AIPlanner
from ..engine.session import Session
from . import theme as T
from .pages import CleanPage, DataPage, PreparePage, ResultsPage, SetupPage
from .settings_dialog import SettingsDialog

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")

STEPS = [("data", "Data"), ("setup", "Goal"), ("clean", "Clean"), ("prepare", "Prepare"), ("results", "Results")]


class App(ctk.CTk):
    def __init__(self):
        ctk.set_appearance_mode("light")
        super().__init__(fg_color=T.BG)
        self.title("ManKes")
        if sys.platform.startswith("win"):
            self.iconbitmap(os.path.join(ASSETS, "icon.ico"))
        self.geometry("1180x780")
        self.minsize(1000, 680)
        self.session = Session()
        self.cfg = config.load()
        self.busy = False
        self.current = "data"

        self.sidebar = ctk.CTkFrame(self, width=220, fg_color=T.SIDEBAR, corner_radius=0)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        logo = ctk.CTkImage(Image.open(os.path.join(ASSETS, "logo.png")), size=(39, 30))
        T.label(self.sidebar, "  ManKes", 18, "bold", image=logo, compound="left").pack(anchor="w", padx=22, pady=(26, 0))
        T.label(self.sidebar, "Clean · prepare · score", 12, color=T.MUTED).pack(anchor="w", padx=22, pady=(0, 24))
        self.step_btns = {}
        for i, (key, name) in enumerate(STEPS, 1):
            b = ctk.CTkButton(self.sidebar, text=f"{i}   {name}", anchor="w", height=40, corner_radius=10,
                              fg_color="transparent", hover_color=T.SOFT, text_color=T.INK, font=T.f(14),
                              command=lambda k=key: self.show(k))
            b.pack(fill="x", padx=12, pady=2)
            self.step_btns[key] = b
        ctk.CTkFrame(self.sidebar, fg_color="transparent").pack(fill="both", expand=True)
        self.ai_chip = T.label(self.sidebar, "", 12, color=T.MUTED, wraplength=190, justify="left")
        self.ai_chip.pack(anchor="w", padx=22, pady=(0, 6))
        T.secondary(self.sidebar, "AI connection", lambda: SettingsDialog(self), width=180).pack(padx=16, pady=(0, 6))
        T.label(self.sidebar, f"v{__version__}", 11, color=T.MUTED).pack(anchor="w", padx=22, pady=(4, 16))

        right = ctk.CTkFrame(self, fg_color="transparent")
        right.pack(side="left", fill="both", expand=True)
        self.content = ctk.CTkFrame(right, fg_color="transparent")
        self.content.pack(fill="both", expand=True)
        bar = ctk.CTkFrame(right, fg_color="transparent", height=34)
        bar.pack(fill="x", padx=28, pady=(0, 10))
        self.status = T.label(bar, "Ready", 12, color=T.MUTED)
        self.status.pack(side="left")
        self.progress = ctk.CTkProgressBar(bar, width=240, height=8, progress_color=T.ACCENT, fg_color="#d5e0ef")
        self.progress.set(0)

        self.pages = {"data": DataPage(self), "setup": SetupPage(self), "clean": CleanPage(self),
                      "prepare": PreparePage(self), "results": ResultsPage(self)}
        self.refresh_ai_status()
        self.refresh_steps()
        self.show("data")

    # ------------------------------------------------------------------ navigation
    def available(self, key: str) -> bool:
        s = self.session
        return {"data": True, "setup": s.df_raw is not None, "clean": s.df_raw is not None and s.target_ready(),
                "prepare": s.df_clean is not None, "results": s.final_df is not None}[key]

    def refresh_steps(self):
        for key, b in self.step_btns.items():
            ok = self.available(key)
            b.configure(state="normal" if ok else "disabled",
                        text_color=(T.ACCENT if key == self.current else T.INK) if ok else "#a3b1c6",
                        fg_color=T.SOFT if key == self.current else "transparent")

    def show(self, key: str):
        if self.busy or not self.available(key):
            return
        for p in self.pages.values():
            p.pack_forget()
        self.current = key
        self.pages[key].pack(fill="both", expand=True)
        self.pages[key].on_show()
        self.refresh_steps()

    def on_data_loaded(self):
        self.refresh_steps()

    # ------------------------------------------------------------------ AI
    def ai_planner(self):
        c = self.cfg
        if not c.get("use_ai") or not c.get("model") or not c.get("base_url"):
            return None
        wire, _, needs_key = PROVIDERS.get(c["provider"], ("openai", "", True))
        if needs_key and not c.get("api_key"):
            return None
        try:
            return AIPlanner(AIClient(c["base_url"], c["api_key"], c["model"], wire), bool(c.get("share_samples")))
        except Exception:  # noqa: BLE001
            return None

    def refresh_ai_status(self):
        on = self.ai_planner() is not None
        self.ai_chip.configure(text=("● AI connected: " + self.cfg["model"]) if on else "○ Using built-in rules\n  (connect an AI for smarter plans)",
                               text_color=T.GOOD if on else T.MUTED)

    # ------------------------------------------------------------------ background work
    def set_progress(self, frac, msg=None):
        if frac is None:
            self.progress.pack_forget()
            self.status.configure(text="Ready")
            return
        if not self.progress.winfo_ismapped():
            self.progress.pack(side="right")
        self.progress.set(max(0.0, min(1.0, frac)))
        if msg:
            self.status.configure(text=msg)

    def run_bg(self, work, done, label="Working"):
        if self.busy:
            return
        self.busy = True
        self.set_progress(0.02, label + "…")
        q: queue.Queue = queue.Queue()

        def target():
            try:
                q.put(("ok", work(lambda f, m=None: q.put(("p", (f, m))))))
            except Exception as e:  # noqa: BLE001
                q.put(("err", e))
        threading.Thread(target=target, daemon=True).start()

        def poll():
            try:
                while True:
                    kind, val = q.get_nowait()
                    if kind == "p":
                        self.set_progress(*val)
                        continue
                    self.busy = False
                    self.set_progress(None)
                    if kind == "ok":
                        try:
                            done(val)
                        except Exception as e:  # noqa: BLE001
                            self.error(e)
                    else:
                        self.error(val)
                    return
            except queue.Empty:
                pass
            self.after(80, poll)
        poll()

    # ------------------------------------------------------------------ messages
    def toast(self, text: str):
        self.status.configure(text=text, text_color=T.INK)
        self.after(6000, lambda: self.status.configure(text="Ready", text_color=T.MUTED))

    def error(self, exc: Exception):
        win = ctk.CTkToplevel(self)
        win.title("Something went wrong")
        win.geometry("520x220")
        win.configure(fg_color=T.BG)
        win.transient(self)
        c = T.card(win)
        c.pack(fill="both", expand=True, padx=16, pady=16)
        T.label(c, "That didn't work", 16, "bold").pack(anchor="w", padx=18, pady=(16, 4))
        T.label(c, str(exc) or exc.__class__.__name__, 12, color=T.MUTED, wraplength=470, justify="left").pack(
            anchor="w", padx=18)
        T.primary(c, "OK", win.destroy, width=90).pack(anchor="e", padx=18, pady=16)
        win.after(150, win.grab_set)


def run():
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass
    App().mainloop()
