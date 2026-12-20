import base64
import csv
import dataclasses
import glob
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import thermopinn as tp
from thermopinn import materials, metrics, physics, reference
from thermopinn.case import Case
from thermopinn.model import export_weights_json
from thermopinn.physics import default_quad, total_loss
from thermopinn.train import TrainConfig, build_model, polish

STATIC = os.path.join(ROOT, "app", "static")
OUT = os.path.join(ROOT, "outputs")
RUNS = os.path.join(OUT, "app_runs")
CSV_PATH = os.path.join(ROOT, "data", "materials.csv")
KIND = {"fixed": "dirichlet", "insulated": "neumann", "convective": "robin"}
JOBS = {}
LOCK = threading.Lock()

materials.use_csv(CSV_PATH)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def presets_by_name():
    p = tp.presets()
    return p if isinstance(p, dict) else {c.name: c for c in p}


def make_case(d):
    pre = presets_by_name()
    name = d.get("preset")
    if name in pre:
        case = dataclasses.replace(pre[name], Bi=float(d["Bi"]))
    else:
        dim = int(d["dim"])
        bc = {s: (KIND[k], 0.0) for s, k in d["bc"].items()}
        case = Case(name="custom", dim=dim, bc=bc, ic=d["ic"], tau_end=float(d["tau_end"]), Bi=float(d["Bi"]))
    return case.check()


def grid_n(dim):
    return {1: 101, 2: 61, 3: 31}[dim]


def source_label(case):
    if case.name in ("rod_sine", "block_sine"):
        return "exact formula"
    if case.name == "block_center":
        return "exact series (python)"
    return "numerical solver (python, thermopinn.reference)"


def api_materials():
    table = materials.load_csv(CSV_PATH)
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        sources = {row["material"]: row.get("source", "").strip() for row in csv.DictReader(f)}
    return {"materials": [{"material": k, **v, "source": sources.get(k, "")} for k, v in table.items()],
            "file": "data/materials.csv"}


def api_cases():
    out = []
    for c in presets_by_name().values():
        saved = os.path.exists(os.path.join(OUT, c.name + "_weights.json")) and os.path.exists(os.path.join(OUT, c.name + "_fields.npz"))
        out.append({"name": c.name, "dim": c.dim, "tau_end": c.tau_end, "Bi": c.Bi, "description": c.description, "saved": saved})
    return {"cases": out}


def api_saved(name):
    wp, fp = os.path.join(OUT, name + "_weights.json"), os.path.join(OUT, name + "_fields.npz")
    if os.path.basename(name) != name or not (os.path.exists(wp) and os.path.exists(fp)):
        raise FileNotFoundError("no saved model for " + name)
    with open(wp) as f:
        w = json.load(f)
    z = np.load(fp)
    return {"w": w, "x": z["x"].tolist(), "tau": z["tau"].tolist(), "shape": list(z["network"].shape),
            "net": b64(z["network"]), "ref": b64(z["reference"])}


def api_solve(d):
    case = make_case(d)
    n = int(d.get("n", grid_n(case.dim)))
    ref = reference.reference_solution(case, n=n, n_out=int(d.get("n_out", 31)))
    return {"n": n, "tau": np.asarray(ref["tau"]).tolist(), "shape": list(ref["theta"].shape),
            "theta": b64(ref["theta"]), "src": source_label(case)}


def api_benchmark(case):
    files = sorted(glob.glob(os.path.join(ROOT, "benchmarks", "parallel_benchmark_*.csv")))
    names = [os.path.basename(f)[len("parallel_benchmark_"):-4] for f in files]
    path = os.path.join(ROOT, "benchmarks", "parallel_benchmark_" + os.path.basename(case) + ".csv")
    out = {"cores": os.cpu_count(), "available": names}
    if not os.path.exists(path):
        out["missing"] = True
        return out
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    out.update({"cols": rows[0], "rows": rows[1:], "file": "benchmarks/" + os.path.basename(path)})
    return out


def run_training(jid, d):
    job = JOBS[jid]
    try:
        case = make_case(d["case"])
        c = d.get("cfg", {})
        cfg = TrainConfig(steps=int(c.get("steps", 3000)), lr=float(c.get("lr", 3e-3)))
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        for k in ("n_pde", "lbfgs_steps", "time_power", "hidden", "layers"):
            if k in c:
                setattr(cfg, k, type(getattr(cfg, k))(c[k]))
        if "time_power" not in c and case.dim > 1:
            cfg.time_power = 2.0
        job["device"] = cfg.device
        if cfg.device == "cuda":
            job["gpu"] = torch.cuda.get_device_name(0)
        job["steps"] = cfg.steps
        physics.TIME_POWER = cfg.time_power
        torch.set_num_threads(1 if cfg.device == "cuda" else max(1, os.cpu_count() or 1))
        nr = 101 if case.dim < 3 else 41
        stride = {1: 1, 2: 2, 3: 4}[case.dim]
        eval_set = reference.make_eval_set(reference.reference_solution(case, n=nr, n_out=6), case, stride=stride)
        torch.manual_seed(cfg.seed)
        model = build_model(case, cfg).to(torch.device(cfg.device))
        torch.manual_seed(cfg.seed + 1)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, (cfg.lr_final / cfg.lr) ** (1.0 / max(cfg.steps, 1)))
        batch = {"n_pde": cfg.n_pde, "n_ic": cfg.n_ic, "n_bc": cfg.n_bc, "n_time": cfg.n_time, "n_quad": cfg.n_quad or default_quad(case)}
        every = max(1, cfg.steps // 60)
        t_train = 0.0
        for step in range(1, cfg.steps + 1):
            if job["stop"]:
                break
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss, parts = total_loss(model, case, batch, cfg.weights)
            loss.backward()
            opt.step()
            sched.step()
            if cfg.device == "cuda":
                torch.cuda.synchronize()
            t_train += time.perf_counter() - t0
            job["step"] = step
            if step == 1 or step % every == 0 or step == cfg.steps:
                rec = {"step": step, "train_time": t_train, "loss": float(loss.detach())}
                rec.update({"l_" + k: float(v) for k, v in parts.items()})
                rec["rel_l2"], rec["max_err"] = metrics.evaluate(model, *eval_set)
                job["history"].append(rec)
        if cfg.lbfgs_steps > 0 and not job["stop"]:
            job["status"] = "polishing"
            polish(model, case, cfg, eval_set, job["history"])
        os.makedirs(RUNS, exist_ok=True)
        wpath = os.path.join(RUNS, jid + "_weights.json")
        export_weights_json(model, wpath)
        with open(wpath) as f:
            w = json.load(f)
        n = grid_n(case.dim)
        ref = reference.reference_solution(case, n=n, n_out=31)
        net = metrics.predict_field(model, case, ref)
        rel = metrics.rel_l2(net.ravel(), np.asarray(ref["theta"]).ravel())
        job["result"] = {"w": w, "n": n, "tau": np.asarray(ref["tau"]).tolist(), "shape": list(net.shape), "net": b64(net),
                         "ref": b64(ref["theta"]), "ref_src": source_label(case), "rel_l2": rel, "train_time": t_train,
                         "device": cfg.device, "gpu": job.get("gpu"),
                         "weights_file": "outputs/app_runs/" + jid + "_weights.json"}
        job["status"] = "stopped" if job["stop"] else "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)


def api_train(d):
    jid = uuid.uuid4().hex[:10]
    with LOCK:
        if any(j["status"] in ("running", "polishing") for j in JOBS.values()):
            raise RuntimeError("a training job is already running")
        JOBS[jid] = {"status": "running", "step": 0, "steps": 0, "history": [], "stop": False,
                     "device": "cuda" if torch.cuda.is_available() else "cpu"}
    threading.Thread(target=run_training, args=(jid, d), daemon=True).start()
    return {"id": jid}


def api_job(jid):
    j = JOBS.get(jid)
    if not j:
        raise FileNotFoundError("unknown job")
    return {k: v for k, v in j.items() if k != "stop"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def route(self, method):
        u = urlparse(self.path)
        p, q = u.path, parse_qs(u.query)
        body = {}
        if method == "POST":
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
        if p == "/api/materials":
            return api_materials()
        if p == "/api/cases":
            return api_cases()
        if p.startswith("/api/saved/"):
            return api_saved(p.split("/")[-1])
        if p == "/api/solve" and method == "POST":
            return api_solve(body)
        if p == "/api/train" and method == "POST":
            return api_train(body)
        if p.startswith("/api/job/"):
            return api_job(p.split("/")[-1])
        if p.startswith("/api/stop/") and method == "POST":
            j = JOBS.get(p.split("/")[-1])
            if j:
                j["stop"] = True
            return {"ok": True}
        if p == "/api/benchmark":
            return api_benchmark(q.get("case", ["plate_spot"])[0])
        raise FileNotFoundError(p)

    def handle_any(self, method):
        p = urlparse(self.path).path
        if not p.startswith("/api/"):
            f = os.path.join(STATIC, "index.html" if p in ("/", "") else p.lstrip("/"))
            if os.path.commonpath([os.path.abspath(f), STATIC]) != STATIC or not os.path.isfile(f):
                return self.send(404, {"error": "not found"})
            with open(f, "rb") as fh:
                return self.send(200, fh.read(), "text/html; charset=utf-8" if f.endswith(".html") else "application/octet-stream")
        try:
            self.send(200, self.route(method))
        except FileNotFoundError as e:
            self.send(404, {"error": str(e)})
        except Exception as e:
            self.send(400, {"error": str(e)})

    def do_GET(self):
        self.handle_any("GET")

    def do_POST(self):
        self.handle_any("POST")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print("ThermoPINN Studio: http://127.0.0.1:%d" % port)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
