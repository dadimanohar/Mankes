"""End-to-end checks of the engine (no GUI). Run: python tests/test_engine.py"""
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

from make_sample_data import make_house_data  # noqa: E402
from app.ai.client import AIClient  # noqa: E402
from app.ai.planner_ai import AIPlanner  # noqa: E402
from app.engine.prepare import PreparePipeline  # noqa: E402
from app.engine.session import Session  # noqa: E402

TMP = tempfile.mkdtemp()
PASSED = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""))
    PASSED.append(bool(cond))


def run_all(s, ai=None, bench=True):
    p = s.propose("clean", ai)
    s.apply("clean", [a for a in p["actions"] if a["selected"]])
    p = s.propose("prepare", ai)
    r = s.apply("prepare", [a for a in p["actions"] if a["selected"]])
    s.compute_scores()
    if bench:
        s.benchmark()
    return r


def save(df, name):
    path = os.path.join(TMP, name)
    df.to_csv(path, index=False)
    return path


# ------------------------------------------------------------ regression, linear
s = Session()
s.load(save(make_house_data(), "house.csv"))
s.configure("Regression", "price", "Linear / Ridge Regression")
r = run_all(s)
df = s.df_ready
check("regression: no errors after recheck", not [i for i in r["issues"] if i["level"] == "error"], str(r["issues"]))
check("regression: all columns numeric", all(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns))
check("regression: no missing values", int(df.isna().sum().sum()) == 0)
check("regression: leakage column removed", "price_in_thousands" not in df.columns)
check("regression: city and date became numbers",
      any(c.startswith("listing_date_") for c in df.columns) and "city" in df.columns)
b, a = s.scores["before"]["overall"], s.scores["after"]["overall"]
check("regression: quality score improves", a > b + 15, f"{b} -> {a}")
check("regression: benchmark returns results", bool(s.bench["results"]) and s.bench["best"], str(s.bench["best"]))
check("regression: best model decent R2", s.bench["results"][0]["score"] > 0.6, f"{s.bench['results'][0]['score']:.3f}")
print("   components before:", s.scores["before"]["components"])
print("   components after: ", s.scores["after"]["components"])

# pipeline replay on cleaned rows gives identical features
pipe_path = os.path.join(TMP, "pipe.pkl")
s.pipeline.save(pipe_path)
again = PreparePipeline.load(pipe_path).transform(s.df_clean)
check("pipeline replay matches training output (cols)", list(again.columns) == list(df.columns))
same = np.allclose(again.drop(columns="price").to_numpy(float), df.drop(columns="price").to_numpy(float),
                   rtol=1e-6, atol=1e-6, equal_nan=True)
# target encoding is out-of-fold on training data, so the 'city' column legitimately differs on replay
cols_same = [c for c in df.columns if c not in ("city", "price")]
same2 = np.allclose(again[cols_same].to_numpy(float), df[cols_same].to_numpy(float), rtol=1e-6, atol=1e-6)
check("pipeline replay matches training output (values, excl. OOF target-encoded col)", same2)

# charts + export
figs = s.figures()
check("charts built", len(figs) >= 5, ",".join(figs))
for k, f in figs.items():
    f.savefig(os.path.join(TMP, f"chart_{k}.png"), dpi=90)
s.make_summary()
paths = s.export(os.path.join(TMP, "out"))
check("export wrote files", all(os.path.exists(p) for p in paths), ", ".join(os.path.basename(p) for p in paths))
print("   summary:", s.summary[:300])

# ------------------------------------------------------------ regression, tree model (no scaling)
s2 = Session()
s2.load(save(make_house_data(), "house2.csv"))
s2.configure("Regression", "price", "Random Forest Regressor")
r = run_all(s2, bench=False)
ops = [l["title"] for l in s2.logs["prepare"]]
check("tree model: no scaling step", not any("Scale" in t for t in ops), str(ops))
check("tree model: ready", not [i for i in r["issues"] if i["level"] == "error"])

# ------------------------------------------------------------ classification
rng = np.random.RandomState(0)
n = 1500
cl = pd.DataFrame({"age": rng.randint(18, 80, n), "income": rng.lognormal(10, .6, n),
                   "plan": rng.choice(["basic", "pro", "team"], n), "country": rng.choice([f"C{i}" for i in range(25)], n),
                   "signup": pd.to_datetime("2022-01-01") + pd.to_timedelta(rng.randint(0, 700, n), unit="D")})
cl["churn"] = np.where((cl.income < 15000) ^ (rng.rand(n) < .15), "yes", "no")
cl["churn_flag"] = (cl["churn"] == "yes").astype(int)            # leak
cl.loc[rng.rand(n) < .05, "age"] = np.nan
s3 = Session()
s3.load(save(cl, "churn.csv"))
s3.configure("Classification", "churn", "Logistic Regression")
r = run_all(s3)
check("classification: leak removed", "churn_flag" not in s3.df_ready.columns)
check("classification: labels encoded", pd.api.types.is_numeric_dtype(s3.df_ready["churn"]))
check("classification: ready", not [i for i in r["issues"] if i["level"] == "error"], str(r["issues"]))
check("classification: sensible accuracy", s3.bench["results"][0]["score"] > 0.7, f"{s3.bench['results'][0]['score']:.3f}")

# ------------------------------------------------------------ clustering / dimensionality reduction
from sklearn.datasets import make_blobs  # noqa: E402
X, _ = make_blobs(1200, 5, centers=4, random_state=1)
cd = pd.DataFrame(X, columns=list("abcde"))
cd["segment"] = rng.choice(["x", "y", "z"], len(cd))
for task, alg in [("Clustering", "K-Means"), ("Dimensionality Reduction", "PCA")]:
    sx = Session()
    sx.load(save(cd, f"{task[:4]}.csv"))
    sx.configure(task, None, alg)
    r = run_all(sx)
    check(f"{task}: ready", not [i for i in r["issues"] if i["level"] == "error"], str(r["issues"]))
    check(f"{task}: benchmark", bool(sx.bench["results"]), f"{sx.bench['best']} {sx.bench['results'][0]['extra']}")

# ------------------------------------------------------------ NLP
pos = ["great product works well", "love it fantastic quality", "excellent value very happy", "amazing fast shipping"]
neg = ["terrible broke quickly", "awful waste of money", "very disappointed poor quality", "horrible slow refund"]
rows = []
for i in range(600):
    good = rng.rand() > .5
    rows.append((" ".join(rng.choice(pos if good else neg, 2)) + " " + " ".join(rng.choice(["item", "order", "box"], 3)),
                 "pos" if good else "neg", rng.randint(1, 100)))
nl = pd.DataFrame(rows, columns=["review", "sentiment", "length_hint"])
s5 = Session()
s5.load(save(nl, "nlp.csv"))
s5.configure("NLP", "sentiment", "TF-IDF + Linear model")
r = run_all(s5)
check("NLP: text turned into numeric features", all(pd.api.types.is_numeric_dtype(s5.df_ready[c]) for c in s5.df_ready.columns))
check("NLP: tf-idf benchmark", s5.bench["results"] and s5.bench["results"][0]["score"] > 0.9, str(s5.bench["results"][:1]))
s6 = Session()
s6.load(save(nl, "nlp2.csv"))
s6.configure("NLP", "sentiment", "Transformer fine-tuning (BERT family)")
run_all(s6, bench=False)
check("NLP transformer: text kept as text", "review" in s6.df_ready.columns and s6.df_ready["review"].dtype != float)

# ------------------------------------------------------------ RL
rl = pd.DataFrame({"s1": rng.randn(500), "s2": rng.randn(500), "action": rng.randint(0, 3, 500),
                   "reward": rng.randn(500), "next_s1": rng.randn(500), "next_s2": rng.randn(500),
                   "done": rng.choice([0, 1], 500)})
s7 = Session()
s7.load(save(rl, "rl.csv"))
s7.configure("Reinforcement Learning", None, "DQN (discrete actions)")
run_all(s7)
check("RL: role detection and recommendations", s7.bench["results"] and "DQN" in s7.bench["results"][0]["name"], str(s7.bench["notes"]))

# ------------------------------------------------------------ AI path against a fake OpenAI-compatible server
AI_PLAN = {"actions": [
    {"op": "fix_dtype", "params": {"columns": ["LOT_SIZE"], "to": "numeric"}, "reason": "numbers stored as text"},
    {"op": "fix_dtype", "params": {"columns": ["listing_date"], "to": "datetime"}, "reason": "dates"},
    {"op": "drop_columns", "params": {"columns": ["house_id", "price"], "kind": "id"}, "reason": "id (and tries to drop target)"},
    {"op": "hack_system", "params": {"cmd": "rm -rf /"}, "reason": "malicious"},
    {"op": "impute", "params": {"columns": ["nonexistent"], "strategy": "median"}, "reason": "bad column"},
    {"op": "impute", "params": {"columns": ["sqft"], "strategy": "median"}, "reason": "fill"}], "notes": "ai notes"}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.headers.get("authorization") == "Bearer sk-test"
        txt = "```json\n" + json.dumps(AI_PLAN) + "\n```" if "Available operations" in body["messages"][1]["content"] else "ok"
        out = json.dumps({"choices": [{"message": {"content": txt}}]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


srv = HTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
client = AIClient(f"http://127.0.0.1:{srv.server_port}/v1", "sk-test", "any-model")
check("AI: connection test", client.test() == "ok")
s8 = Session()
s8.load(save(make_house_data(), "house3.csv"))
s8.configure("Regression", "price", "Linear / Ridge Regression")
p = s8.propose("clean", AIPlanner(client))
ops = [a["op"] for a in p["actions"]]
check("AI: plan accepted and validated", p["used_ai"] and ops == ["fix_dtype", "fix_dtype", "drop_columns", "impute"], str(ops))
check("AI: target protected, unknown op and column rejected",
      "price" not in p["actions"][2]["params"]["columns"] and len(p["warnings"]) >= 2, str(p["warnings"]))
r = s8.apply("clean", p["actions"])
check("AI plan leaves problems that the recheck reports", any(i["level"] == "error" for i in r["issues"]),
      "; ".join(i["message"] for i in r["issues"]))
p2 = s8.propose("clean", None)
check("fallback to local rules when AI is off", not p2["used_ai"] and len(p2["actions"]) > 0)
bad = AIClient("http://127.0.0.1:9/v1", "k", "m")
p3 = s8.propose("clean", AIPlanner(bad))
check("AI failure falls back with a warning", not p3["used_ai"] and any("AI unavailable" in w for w in p3["warnings"]))
srv.shutdown()

print(f"\n{sum(PASSED)}/{len(PASSED)} checks passed; charts in {TMP}")
sys.exit(0 if all(PASSED) else 1)
