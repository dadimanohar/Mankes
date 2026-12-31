"""Colours, fonts and small widget helpers shared by every page."""
import customtkinter as ctk

BG = "#e9eff7"
SIDEBAR = "#f6f9fd"
CARD = "#ffffff"
BORDER = "#d7e1ee"
INK = "#1e293b"
MUTED = "#64748b"
ACCENT = "#257de0"
ACCENT_HOVER = "#1b67bf"
SOFT = "#eaf2fd"
GOOD, WARN, BAD = "#2f9e44", "#d9730d", "#d63031"

FONT = "Segoe UI"


def f(size=13, weight="normal"):
    return ctk.CTkFont(family=FONT, size=size, weight=weight)


def card(parent, **kw):
    kw.setdefault("fg_color", CARD)
    return ctk.CTkFrame(parent, corner_radius=14, border_width=1, border_color=BORDER, **kw)


def label(parent, text, size=13, weight="normal", color=INK, **kw):
    return ctk.CTkLabel(parent, text=text, font=f(size, weight), text_color=color, **kw)


def primary(parent, text, command, width=170, **kw):
    return ctk.CTkButton(parent, text=text, command=command, width=width, height=36, corner_radius=10,
                         fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color="white", font=f(13, "bold"), **kw)


def secondary(parent, text, command, width=140, **kw):
    return ctk.CTkButton(parent, text=text, command=command, width=width, height=36, corner_radius=10,
                         fg_color=SOFT, hover_color="#d6e6fa", text_color=ACCENT, font=f(13, "bold"), **kw)


def menu(parent, values, variable=None, command=None, width=260):
    return ctk.CTkOptionMenu(parent, values=values or [""], variable=variable, command=command, width=width,
                             height=34, corner_radius=8, fg_color="#f3f7fc", button_color="#dbe7f6",
                             button_hover_color="#c8daf1", text_color=INK, dropdown_fg_color="white",
                             dropdown_text_color=INK, dropdown_hover_color=SOFT, font=f(13),
                             dropdown_font=f(13))
