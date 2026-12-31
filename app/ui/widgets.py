"""Reusable widgets: plan list, figure host, issue list, simple table."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from . import theme as T


class PlanView(ctk.CTkScrollableFrame):
    """Checklist of proposed steps. The user approves by ticking; nothing runs until Apply."""

    def __init__(self, master, **kw):
        super().__init__(master, fg_color="transparent", **kw)
        self.rows: list[tuple[ctk.BooleanVar, dict]] = []

    def set_plan(self, actions: list[dict], empty_text="Nothing to change here."):
        for w in self.winfo_children():
            w.destroy()
        self.rows = []
        if not actions:
            T.label(self, empty_text, color=T.MUTED).pack(anchor="w", padx=8, pady=12)
            return
        for a in actions:
            var = ctk.BooleanVar(value=bool(a.get("selected", True)))
            row = T.card(self, fg_color="#fbfdff")
            row.pack(fill="x", padx=2, pady=4)
            top = ctk.CTkFrame(row, fg_color="transparent")
            top.pack(fill="x", padx=12, pady=(10, 0))
            ctk.CTkCheckBox(top, text="", variable=var, width=24, checkbox_width=20, checkbox_height=20,
                            corner_radius=6, fg_color=T.ACCENT, hover_color=T.ACCENT_HOVER).pack(side="left")
            T.label(top, a.get("title", a["op"]), 13, "bold", wraplength=560, justify="left").pack(
                side="left", fill="x", expand=True, anchor="w")
            risk = a.get("risk", "low")
            chips = [("AI" if a.get("source") == "ai" else "Rules", T.ACCENT if a.get("source") == "ai" else T.MUTED)]
            if risk == "review":
                chips.append(("Review", T.WARN))
            elif risk == "medium":
                chips.append(("Check", T.WARN))
            for txt, col in chips[::-1]:
                T.label(top, txt, 11, "bold", color=col).pack(side="right", padx=(8, 0))
            if a.get("reason"):
                T.label(row, a["reason"], 12, color=T.MUTED, wraplength=640, justify="left").pack(
                    anchor="w", padx=(46, 12), pady=(2, 10))
            else:
                ctk.CTkFrame(row, height=8, fg_color="transparent").pack()
            self.rows.append((var, a))

    def selected(self) -> list[dict]:
        out = []
        for var, a in self.rows:
            a["selected"] = bool(var.get())
            if a["selected"]:
                out.append(a)
        return out

    def count(self) -> tuple[int, int]:
        return sum(1 for v, _ in self.rows if v.get()), len(self.rows)


class FigureView(ctk.CTkFrame):
    def __init__(self, master, fig, **kw):
        super().__init__(master, fg_color=T.CARD, corner_radius=10, **kw)
        fig.patch.set_facecolor(T.CARD)
        fig.patch.set_alpha(1.0)
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.get_tk_widget().configure(bg=T.CARD, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.draw_idle()


def issue_list(parent, issues: list[dict]):
    if not issues:
        T.label(parent, "Re-check passed: no remaining problems found.", 13, "bold", color=T.GOOD).pack(
            anchor="w", padx=14, pady=4)
        return
    for i in issues:
        col = T.BAD if i["level"] == "error" else T.WARN
        tag = "Fix needed" if i["level"] == "error" else "Advice"
        cols = (" — " + ", ".join(i["columns"][:6]) + (" …" if len(i["columns"]) > 6 else "")) if i["columns"] else ""
        T.label(parent, f"{tag}: {i['message']}{cols}", 12, color=col, wraplength=680, justify="left").pack(
            anchor="w", padx=14, pady=2)


def style_tree():
    st = ttk.Style()
    try:
        st.theme_use("clam")
    except tk.TclError:
        pass
    st.configure("DP.Treeview", background="white", fieldbackground="white", foreground=T.INK, rowheight=26,
                 borderwidth=0, font=(T.FONT, 10))
    st.configure("DP.Treeview.Heading", background="#eef3fa", foreground=T.MUTED, relief="flat",
                 font=(T.FONT, 10, "bold"))
    st.map("DP.Treeview", background=[("selected", T.SOFT)], foreground=[("selected", T.INK)])


class Table(ctk.CTkFrame):
    def __init__(self, master, columns: list[str], height=8, widths: dict | None = None, **kw):
        super().__init__(master, fg_color="transparent", **kw)
        style_tree()
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=height, style="DP.Treeview")
        for c in columns:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=(widths or {}).get(c, 110), anchor="w", stretch=True)
        sy = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        sx = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sy.grid(row=0, column=1, sticky="ns")
        sx.grid(row=1, column=0, sticky="ew")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

    def fill(self, rows: list[list]):
        self.tree.delete(*self.tree.get_children())
        for r in rows:
            self.tree.insert("", "end", values=[("" if v is None else str(v)) for v in r])
