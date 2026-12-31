"""AI connection dialog (bring your own key)."""
from __future__ import annotations

import threading

import customtkinter as ctk

from .. import config
from ..ai.client import PROVIDERS, AIClient, AIError
from . import theme as T


class SettingsDialog(ctk.CTkToplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("AI connection")
        self.geometry("560x600")
        self.configure(fg_color=T.BG)
        self.resizable(False, False)
        self.transient(app)
        self.after(150, self.grab_set)
        c = app.cfg

        body = T.card(self)
        body.pack(fill="both", expand=True, padx=18, pady=18)
        T.label(body, "Connect your AI", 18, "bold").pack(anchor="w", padx=20, pady=(18, 2))
        T.label(body, "Your key is sent only to the provider you choose. The app sends column statistics, "
                      "never the full dataset.", 12, color=T.MUTED, wraplength=490, justify="left").pack(
            anchor="w", padx=20, pady=(0, 10))

        self.provider = ctk.StringVar(value=c["provider"] if c["provider"] in PROVIDERS else "OpenAI-compatible (custom URL)")
        self.url = ctk.StringVar(value=c["base_url"])
        self.key = ctk.StringVar(value=c["api_key"])
        self.model = ctk.StringVar(value=c["model"])
        self.remember = ctk.BooleanVar(value=c["remember_key"])
        self.samples = ctk.BooleanVar(value=c["share_samples"])

        def row(title, widget):
            T.label(body, title, 12, "bold", color=T.MUTED).pack(anchor="w", padx=20, pady=(8, 2))
            widget.pack(anchor="w", padx=20)

        row("Provider", T.menu(body, list(PROVIDERS), self.provider, self._on_provider, width=500))
        row("API base URL", ctk.CTkEntry(body, textvariable=self.url, width=500, height=34))
        row("API key", ctk.CTkEntry(body, textvariable=self.key, show="•", width=500, height=34))
        row("Model name", ctk.CTkEntry(body, textvariable=self.model, width=500, height=34,
                                       placeholder_text="e.g. gpt-4o-mini, claude-sonnet-4-5, llama3.1"))
        ctk.CTkCheckBox(body, text="Also send a few sample values per column (better advice, less private)",
                        variable=self.samples, font=T.f(12), text_color=T.INK).pack(anchor="w", padx=20, pady=(14, 4))
        ctk.CTkCheckBox(body, text="Remember the key on this PC (saved as plain text in your user profile)",
                        variable=self.remember, font=T.f(12), text_color=T.INK).pack(anchor="w", padx=20, pady=4)

        self.msg = T.label(body, "", 12, color=T.MUTED, wraplength=490, justify="left")
        self.msg.pack(anchor="w", padx=20, pady=(10, 0))
        btns = ctk.CTkFrame(body, fg_color="transparent")
        btns.pack(anchor="w", padx=20, pady=14)
        T.secondary(btns, "Test connection", self._test).pack(side="left")
        T.primary(btns, "Save", self._save, width=110).pack(side="left", padx=10)
        T.secondary(btns, "Use without AI", self._disable, width=130).pack(side="left")

    def _on_provider(self, name):
        wire, url, _ = PROVIDERS[name]
        if url:
            self.url.set(url)

    def _client(self) -> AIClient:
        wire = PROVIDERS.get(self.provider.get(), ("openai", "", True))[0]
        return AIClient(self.url.get().strip(), self.key.get().strip(), self.model.get().strip(), wire)

    def _test(self):
        try:
            client = self._client()
        except AIError as e:
            self.msg.configure(text=str(e), text_color=T.BAD)
            return
        self.msg.configure(text="Testing…", text_color=T.MUTED)

        def work():
            try:
                client.test()
                res = ("Connected.", T.GOOD)
            except Exception as e:  # noqa: BLE001
                res = (str(e), T.BAD)
            self.after(0, lambda: self.msg.configure(text=res[0], text_color=res[1]))
        threading.Thread(target=work, daemon=True).start()

    def _save(self):
        self.app.cfg.update(provider=self.provider.get(), base_url=self.url.get().strip(),
                            api_key=self.key.get().strip(), model=self.model.get().strip(),
                            remember_key=bool(self.remember.get()), share_samples=bool(self.samples.get()),
                            use_ai=True)
        config.save(self.app.cfg)
        self.app.refresh_ai_status()
        self.destroy()

    def _disable(self):
        self.app.cfg["use_ai"] = False
        config.save(self.app.cfg)
        self.app.refresh_ai_status()
        self.destroy()
