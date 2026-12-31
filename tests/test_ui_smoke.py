"""Drives the real UI code against stub widgets (no display needed) to catch wiring errors.
It cannot judge how the window looks; run the app on Windows for that."""
import os, sys, types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))


class W:
    def __init__(self, *a, **k):
        self._kids = []
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: self
    def winfo_children(self): return []
    def winfo_ismapped(self): return False
    def get_tk_widget(self): return self
    def tab(self, name): return W()
    def get_children(self): return []
    def after(self, ms, fn=None, *a): return None
    def mainloop(self): pass


class Var:
    def __init__(self, value=None, **k): self.v = value
    def get(self): return self.v
    def set(self, v): self.v = v


def mod(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m

ctk = mod("customtkinter", StringVar=Var, BooleanVar=Var, set_appearance_mode=lambda *a: None)
for n in ["CTk", "CTkToplevel", "CTkFrame", "CTkLabel", "CTkButton", "CTkOptionMenu", "CTkEntry", "CTkCheckBox",
          "CTkScrollableFrame", "CTkProgressBar", "CTkTextbox", "CTkTabview", "CTkFont"]:
    setattr(ctk, n, type(n, (W,), {}))
tk = mod("tkinter", TclError=Exception, filedialog=W(), ttk=W())
sys.modules["tkinter.ttk"] = tk.ttk
sys.modules["tkinter.filedialog"] = tk.filedialog
tk.filedialog.askdirectory = lambda **k: ""
tk.filedialog.askopenfilename = lambda **k: ""
mod("matplotlib.backends.backend_tkagg", FigureCanvasTkAgg=lambda fig, master=None: W())

from app.ui.app import App  # noqa: E402
from app.ui import app as appmod  # noqa: E402
from make_sample_data import make_house_data  # noqa: E402
import tempfile  # noqa: E402

app = App()
def sync(work, done, label=""):
    done(work(lambda *a, **k: None))
app.run_bg = sync
for p in app.pages.values():
    p.app.run_bg = sync

path = os.path.join(tempfile.mkdtemp(), "h.csv")
make_house_data().to_csv(path, index=False)
os.environ["APPDATA"] = tempfile.mkdtemp()

app.session.load(path); app.pages["data"]._loaded(app.session.info)
app.show("setup")
st = app.pages["setup"]
st.task.set("Regression"); st.target.set("price"); st.algo.set("Linear / Ridge Regression")
st._go(); assert app.session.target_ready()
for stage in ("clean", "prepare"):
    pg = app.pages[stage]; app.current = stage
    pg.on_show(); pg.build_plan()
    assert pg.plan.rows, stage
    pg.apply()
res = app.pages["results"]; res.run(); res.export.__func__  # export dialog stubbed
assert app.session.scores["after"]["overall"] > app.session.scores["before"]["overall"]
for t in ["Classification", "Clustering", "Reinforcement Learning", "NLP"]:
    st.task.set(t); st._task_changed(t)
print("UI smoke test passed")
