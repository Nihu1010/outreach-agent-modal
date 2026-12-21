"""Outreach Agent on Modal.

agent.py, evals.py and tracing.py are copied unchanged from the original Outreach Agent repo
(Streamlit version, separate). This file is the new Modal layer:

  draft          one contact, in its own container (Groq + Tavily keys from a Modal Secret)
  batch_job      all 30 sample contacts at once with .map(), timed against one-by-one
  eval_job       the 8 eval checks on every contact in parallel, saved to a Modal Volume
  serve_llm      an open-source model (Qwen3 30B) on a Modal GPU, used as the LLM judge
                 and, optionally, as the agent's own model
  web            a public web page: draft one contact live, run the batch, run the evals

Deployed by .github/workflows/deploy_modal.yml on every push to main.
Local use (optional):  modal run modal_app.py --contact-id C01
"""
import csv
import os
import time
from dataclasses import asdict
from pathlib import Path

import modal

APP_NAME = "outreach-agent"
app = modal.App(APP_NAME)

keys = modal.Secret.from_name("outreach-keys")  # GROQ_API_KEY, TAVILY_API_KEY, LLM_SERVER_KEY, DEMO_PASSWORD
eval_runs = modal.Volume.from_name("outreach-eval-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

SENDER = "Niharika Ahirekar"
TOPIC = "cleanroom operations"
EVAL_DIR = "/evals"

# ---------- Container image for the agent ----------

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .pip_install("fastapi[standard]")
    .add_local_python_source("agent", "tracing", "evals")
    .add_local_dir("data", remote_path="/root/data")
)

# ---------- Open-source LLM on a Modal GPU (vLLM, OpenAI-compatible API) ----------

LLM_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"  # open weights, non-thinking, strong at JSON
LLM_NAME = "qwen3-30b"                               # name the API serves it under
LLM_GPU = "L40S"  # 48 GB; fits the FP8 model. H100 needs a payment method on the Modal account
VLLM_PORT = 8000

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "huggingface_hub[hf_xet]")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)


@app.function(image=vllm_image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=60 * 60)
def download_model():
    """Download the model weights into a Volume once, so GPU cold starts skip the download.
    The deploy workflow runs this after every deploy; it returns fast when the weights are already there."""
    from huggingface_hub import snapshot_download

    snapshot_download(LLM_MODEL)
    hf_cache.commit()
    print("Model weights ready:", LLM_MODEL)


@app.function(
    image=vllm_image,
    gpu=LLM_GPU,
    secrets=[keys],
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    scaledown_window=5 * 60,  # GPU shuts down after 5 idle minutes, so it only costs while in use
    max_containers=1,
    timeout=60 * 60,
)
@modal.concurrent(max_inputs=64)  # one GPU answers many requests at once
@modal.web_server(port=VLLM_PORT, startup_timeout=15 * 60)
def serve_llm():
    import subprocess

    cmd = [
        "vllm", "serve", LLM_MODEL,
        "--served-model-name", LLM_NAME,
        "--host", "0.0.0.0", "--port", str(VLLM_PORT),
        "--max-model-len", "16384",
        "--api-key", os.environ["LLM_SERVER_KEY"],
    ]
    subprocess.Popen(cmd)


def wait_for_llm(timeout_s: int = 15 * 60) -> str:
    """Wake the GPU server and wait until it answers. Returns its base URL."""
    import requests

    url = serve_llm.get_web_url().rstrip("/")
    start = time.time()
    while time.time() - start < timeout_s:
        try:
            if requests.get(f"{url}/health", timeout=120).status_code == 200:
                return url
        except requests.RequestException:
            pass
        time.sleep(5)
    raise RuntimeError("The GPU model did not start within 15 minutes. Check the serve_llm logs on modal.com/apps.")


def use_model(choice: str, url: str = ""):
    """Point the unchanged agent at a model. 'groq' = Groq API (default). 'gpu' = our vLLM server.
    agent.py already supports any OpenAI-compatible API, so this only sets environment variables."""
    for k in ("LLM_PROVIDER", "OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"):
        os.environ.pop(k, None)
    if choice == "gpu":
        os.environ.update(LLM_PROVIDER="openai", OPENAI_BASE_URL=f"{url}/v1",
                          OPENAI_API_KEY=os.environ["LLM_SERVER_KEY"], OPENAI_MODEL=LLM_NAME)


# ---------- 1. One contact ----------

@app.function(image=image, secrets=[keys], timeout=300)
def draft(contact: dict, model: str = "groq", llm_url: str = "") -> dict:
    """Research one contact and draft the email, inside its own Modal container."""
    import agent

    use_model(model, llm_url)
    agent.last_model_used = ""
    start = time.time()
    try:
        out = asdict(agent.run_contact(contact, TOPIC, SENDER))
        out["error"] = ""
    except Exception as e:  # one bad contact should not stop a batch
        out = {"stage": agent.route(str(contact.get("call_notes") or "")), "subject": "", "body": "",
               "message": "", "warnings": [], "sources": [], "error": f"{type(e).__name__}: {str(e)[:300]}"}
    out.update(contact_id=contact.get("contact_id", ""), name=contact.get("name", ""), org=contact.get("org", ""),
               seconds=round(time.time() - start, 1),
               model_used=(LLM_NAME if model == "gpu" else (agent.last_model_used or agent.model())))
    return out


def sample_contacts() -> list[dict]:
    path = Path(__file__).parent / "data" / "contacts_sample.csv"
    with open(path, newline="") as f:
        return [{k: (v or "") for k, v in row.items()} for row in csv.DictReader(f)]


# ---------- 2. Batch: all contacts in parallel ----------

@app.function(image=image, secrets=[keys], timeout=30 * 60)
def batch_job(model: str = "groq") -> dict:
    contacts = sample_contacts()
    llm_url = wait_for_llm() if model == "gpu" else ""
    start = time.time()
    results = list(draft.map(contacts, kwargs={"model": model, "llm_url": llm_url}))  # one container per contact
    wall = time.time() - start
    one_by_one = sum(r["seconds"] for r in results)  # each contact's own run time, added up
    return {
        "model": model,
        "contacts": len(results),
        "parallel_seconds": round(wall, 1),
        "one_by_one_seconds": round(one_by_one, 1),
        "speedup": round(one_by_one / wall, 1) if wall else 0,
        "drafted": sum(1 for r in results if r["body"]),
        "refused": sum(1 for r in results if r["message"]),
        "errors": sum(1 for r in results if r["error"]),
        "results": results,
    }


# ---------- 3. Evals: the 8 checks from evals.py, one container per contact ----------

def api_judge(base_url: str, api_key: str, model: str):
    """Replacement for evals.judge that asks a given OpenAI-compatible API (our GPU server, or Groq).
    Same prompts, same verdict handling, same rate-limit retries as evals.judge."""
    import json
    import re

    import evals
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=300)

    def ask(prompt: str, content: str) -> dict:
        resp = client.chat.completions.create(
            model=model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": content}])
        text = resp.choices[0].message.content or ""
        match = re.search(r"\{.*\}", text, re.S)
        return json.loads(match.group(0) if match else text)

    def judge(prompt: str, content: str) -> dict:
        out = evals.with_retry(ask, prompt, content)
        out["verdict"] = str(out.get("verdict", "fail")).lower().strip()
        return out

    return judge


@app.function(image=image, secrets=[keys], timeout=15 * 60)
def eval_one(contact: dict, model: str = "groq", judge: str = "gpu", llm_url: str = "") -> list[dict]:
    """Run evals.run_evals on a single contact. evals.py is unchanged: we point it at a one-row CSV."""
    import pandas as pd

    import evals

    use_model(model, llm_url)
    if not hasattr(evals, "original_judge"):
        evals.original_judge = evals.judge  # containers are reused, so keep the original to switch back
    if judge == "gpu":
        evals.judge = api_judge(f"{llm_url}/v1", os.environ["LLM_SERVER_KEY"], LLM_NAME)
    elif model == "gpu":  # agent on our GPU, judge still on Groq
        evals.judge = api_judge("https://api.groq.com/openai/v1", os.environ["GROQ_API_KEY"], "openai/gpt-oss-20b")
    else:
        evals.judge = evals.original_judge
    one = Path(f"/tmp/{contact['contact_id']}.csv")
    pd.DataFrame([contact]).to_csv(one, index=False)
    evals.SAMPLE = one
    try:
        return evals.run_evals(sender=SENDER).to_dict("records")
    except Exception as e:  # e.g. Groq daily limit: record it instead of losing the whole run
        return [{"contact_id": contact["contact_id"], "name": contact["name"], "eval": "Agent error",
                 "result": "fail", "detail": f"{type(e).__name__}: {str(e)[:300]}", "judge": "code"}]


@app.function(image=image, secrets=[keys], volumes={EVAL_DIR: eval_runs}, timeout=60 * 60)
def eval_job(model: str = "groq", judge: str = "gpu") -> dict:
    import json

    import pandas as pd

    import evals

    contacts = sample_contacts()
    llm_url = wait_for_llm() if "gpu" in (model, judge) else ""
    start = time.time()
    rows = [r for rs in eval_one.map(contacts, kwargs={"model": model, "judge": judge, "llm_url": llm_url})
            for r in rs]
    wall = time.time() - start
    df = pd.DataFrame(rows)
    summary = evals.summarize(df)

    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    judge_name = LLM_NAME if judge == "gpu" else "openai/gpt-oss-20b"
    meta = {"run": stamp, "agent_model": model, "judge_model": judge_name, "seconds": round(wall, 1),
            "contacts": len(contacts)}
    Path(EVAL_DIR).mkdir(exist_ok=True)
    summary_rows = json.loads(summary.to_json(orient="records"))  # plain JSON types, NaN -> null
    failures = json.loads(df[df["result"] == "fail"].drop(columns=["draft"], errors="ignore").to_json(orient="records"))
    df.to_csv(f"{EVAL_DIR}/{stamp}_results.csv", index=False)
    Path(f"{EVAL_DIR}/{stamp}_summary.json").write_text(json.dumps({**meta, "summary": summary_rows}, indent=1))
    eval_runs.commit()  # make the files visible to other containers and to `modal volume get`
    return {**meta, "summary": summary_rows, "failures": failures}


@app.function(image=image, volumes={EVAL_DIR: eval_runs})
def eval_history() -> list[dict]:
    import json

    eval_runs.reload()
    files = sorted(Path(EVAL_DIR).glob("*_summary.json"), reverse=True) if Path(EVAL_DIR).exists() else []
    return [json.loads(p.read_text()) for p in files[:20]]


# ---------- 4. Web page with a public URL ----------

@app.function(image=image, secrets=[keys], max_containers=1, timeout=10 * 60)
@modal.concurrent(max_inputs=20)
@modal.asgi_app(label="outreach-agent")
def web():
    import hmac

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse

    api = FastAPI(title="Outreach Agent on Modal")
    contacts = {c["contact_id"]: c for c in sample_contacts()}

    def check_password(req: dict):
        expected = os.getenv("DEMO_PASSWORD", "")
        if expected and not hmac.compare_digest(str(req.get("password", "")), expected):
            raise HTTPException(403, "Wrong password. Batch and eval runs use paid GPU time and API quota.")

    @api.get("/", response_class=HTMLResponse)
    def home():
        options = "".join(f'<option value="{c["contact_id"]}">{c["contact_id"]} · {c["name"]}, {c["role"]} at '
                          f'{c["org"]} ({"follow-up" if c["call_notes"].strip() else "first touch"})</option>'
                          for c in contacts.values())
        return PAGE.replace("{{OPTIONS}}", options).replace(
            "{{LOCKED}}", "true" if os.getenv("DEMO_PASSWORD") else "false")

    @api.get("/api/contacts")
    def list_contacts():
        return list(contacts.values())

    @api.post("/api/draft")
    async def draft_one(request: Request):
        req = await request.json()
        model = "gpu" if req.get("model") == "gpu" else "groq"
        if req.get("contact_id") in contacts:
            contact = contacts[req["contact_id"]]
        else:
            contact = {k: str(req.get(k, "")).strip()[:2000] for k in ("name", "role", "org", "call_notes")}
            if len(contact["name"].split()) < 2 or not contact["role"] or not contact["org"]:
                raise HTTPException(400, "Give a full name, a role and a company.")
            contact["contact_id"] = "custom"
        if model == "gpu":
            check_password(req)
        llm_url = (await wait_for_llm_remote.remote.aio()) if model == "gpu" else ""
        return await draft.remote.aio(contact, model, llm_url)

    @api.post("/api/batch")
    async def start_batch(request: Request):
        req = await request.json()
        check_password(req)
        call = await batch_job.spawn.aio("gpu" if req.get("model") == "gpu" else "groq")
        return {"call_id": call.object_id}

    @api.post("/api/evals")
    async def start_evals(request: Request):
        req = await request.json()
        check_password(req)
        call = await eval_job.spawn.aio("gpu" if req.get("model") == "gpu" else "groq",
                                        "groq" if req.get("judge") == "groq" else "gpu")
        return {"call_id": call.object_id}

    @api.get("/api/result/{call_id}")
    async def result(call_id: str):
        call = modal.FunctionCall.from_id(call_id)
        try:
            return {"done": True, "result": await call.get.aio(timeout=0)}
        except (TimeoutError, modal.exception.TimeoutError):
            return {"done": False}
        except Exception as e:  # the job itself failed: show why instead of polling forever
            return {"done": True, "detail": f"The run failed: {type(e).__name__}: {str(e)[:300]}"}

    @api.get("/api/eval-history")
    async def history():
        return await eval_history.remote.aio()

    return api


@app.function(image=image, timeout=20 * 60)
def wait_for_llm_remote() -> str:
    return wait_for_llm()


# ---------- Command line (optional; the web page does the same) ----------

@app.local_entrypoint()
def main(contact_id: str = "C01", batch: bool = False, run_evals: bool = False, model: str = "groq"):
    if batch:
        out = batch_job.remote(model)
        print(f"{out['contacts']} contacts: parallel {out['parallel_seconds']}s vs one-by-one "
              f"{out['one_by_one_seconds']}s ({out['speedup']}x)")
        return
    if run_evals:
        out = eval_job.remote(model)
        for row in out["summary"]:
            print(f"{row['eval']:<26} {row['pass_rate_%']:>4}%  ({row['passed']}/{row['cases']})")
        return
    contact = {c["contact_id"]: c for c in sample_contacts()}[contact_id]
    llm_url = wait_for_llm_remote.remote() if model == "gpu" else ""
    result = draft.remote(contact, model, llm_url)
    if result["error"]:
        print("Error:", result["error"])
    elif result["message"]:
        print("Agent stopped:", result["message"])
    else:
        print("Subject:", result["subject"])
        print(result["body"])
    if result["warnings"]:
        print("Rule warnings:", result["warnings"])


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Outreach Agent on Modal</title>
<style>
 body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:980px;margin:32px auto;padding:0 20px;color:#1d1d1f;line-height:1.5}
 h1{margin-bottom:4px} .sub{color:#666;margin-top:0}
 section{border:1px solid #e3e3e3;border-radius:10px;padding:18px 20px;margin:18px 0}
 h2{margin-top:0;font-size:1.15rem}
 select,input,textarea{font:inherit;padding:6px 8px;border:1px solid #ccc;border-radius:6px;width:100%;box-sizing:border-box}
 textarea{min-height:70px} label{font-size:.9rem;color:#444;display:block;margin-top:8px}
 button{font:inherit;background:#111;color:#fff;border:0;border-radius:6px;padding:8px 16px;margin-top:12px;cursor:pointer}
 button:disabled{background:#999;cursor:wait}
 .row{display:flex;gap:12px;flex-wrap:wrap} .row>div{flex:1;min-width:200px}
 pre{white-space:pre-wrap;background:#f6f6f6;padding:12px;border-radius:8px;font-family:inherit}
 table{border-collapse:collapse;width:100%;font-size:.9rem} td,th{border-bottom:1px solid #eee;padding:5px 6px;text-align:left;vertical-align:top}
 .big{font-size:1.6rem;font-weight:600} .stat{display:inline-block;margin-right:28px} .muted{color:#777;font-size:.85rem}
 .pass{color:#137333} .fail{color:#b3261e} details{margin-top:8px}
</style></head><body>
<h1>Outreach Agent on Modal</h1>
<p class="sub">Researches a contact and drafts a customer-discovery email. Every run below happens in Modal containers.</p>

<section>
 <div class="row">
  <div><label>Agent model</label><select id="model">
   <option value="groq">gpt-oss-120b via Groq API (the model the evals were tuned on)</option>
   <option value="gpu">Qwen3 30B on a Modal L40S (self-hosted, no rate limits)</option></select></div>
  <div id="pwbox"><label>Password (needed for GPU, batch and eval runs)</label><input id="pw" type="password"></div>
 </div>
</section>

<section>
 <h2>1. Draft one email, live</h2>
 <label>Sample contact</label><select id="cid">{{OPTIONS}}<option value="custom">Custom contact...</option></select>
 <div id="custom" style="display:none">
  <div class="row"><div><label>Full name</label><input id="c_name"></div><div><label>Role</label><input id="c_role"></div>
  <div><label>Company</label><input id="c_org"></div></div>
  <label>Call notes (leave empty for a first-touch email)</label><textarea id="c_notes"></textarea>
 </div>
 <button id="b_draft" onclick="runDraft()">Draft email</button>
 <div id="out_draft"></div>
</section>

<section>
 <h2>2. Batch: all 30 sample contacts in parallel</h2>
 <p class="muted">Modal's <code>.map()</code> starts one container per contact. "One-by-one" adds up each contact's own run time.</p>
 <button id="b_batch" onclick="startJob('batch')">Run batch</button>
 <div id="out_batch"></div>
</section>

<section>
 <h2>3. Evals: 8 checks on every draft</h2>
 <p class="muted">6 code checks plus 2 LLM-judge checks (grounding, quality). Results are saved to a Modal Volume.</p>
 <label>Judge model</label><select id="judge" style="max-width:480px">
  <option value="gpu">Qwen3 30B on a Modal L40S</option><option value="groq">gpt-oss-20b via Groq API</option></select>
 <button id="b_evals" onclick="startJob('evals')">Run evals</button>
 <div id="out_evals"></div>
 <details><summary>Past eval runs</summary><div id="hist">Loading...</div></details>
</section>

<script>
const locked = {{LOCKED}};
if (!locked) document.getElementById('pwbox').style.display = 'none';
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
$('cid').onchange = () => $('custom').style.display = $('cid').value === 'custom' ? 'block' : 'none';

async function post(path, body) {
  const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({...body, model: $('model').value, password: $('pw').value})});
  const j = await r.json();
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}

function timer(el, label) {
  const t0 = Date.now();
  const id = setInterval(() => el.innerHTML = `<p class="muted">${label} ${Math.round((Date.now()-t0)/1000)}s</p>`, 500);
  return () => clearInterval(id);
}

async function runDraft() {
  const b = $('b_draft'), out = $('out_draft'); b.disabled = true;
  const stop = timer(out, $('model').value === 'gpu' ? 'Starting GPU if needed, then drafting...' : 'Researching and drafting...');
  try {
    const body = $('cid').value === 'custom'
      ? {name: $('c_name').value, role: $('c_role').value, org: $('c_org').value, call_notes: $('c_notes').value}
      : {contact_id: $('cid').value};
    const r = await post('/api/draft', body); stop();
    let h = `<p class="muted">${esc(r.stage)} · ${r.seconds}s in a Modal container · model ${esc(r.model_used)}</p>`;
    if (r.error) h += `<p class="fail">Error: ${esc(r.error)}</p>`;
    else if (r.message) h += `<p><b>Agent stopped:</b> ${esc(r.message)}</p>`;
    else h += `<pre><b>Subject:</b> ${esc(r.subject)}\\n\\n${esc(r.body)}</pre>`;
    if (r.warnings && r.warnings.length) h += `<p class="fail">Warnings: ${esc(r.warnings.join(' '))}</p>`;
    if (r.sources && r.sources.length) h += '<details><summary>Sources used</summary><ul>' +
      r.sources.map(s => `<li><a href="${esc(s.url)}" target="_blank">${esc(s.title)}</a></li>`).join('') + '</ul></details>';
    if (r.pain_points && r.pain_points.length) h += '<details><summary>Pain points from the notes</summary><ul>' +
      r.pain_points.map(p => `<li>${esc(p.pain_point)} <span class="muted">("${esc(p.source_quote)}")</span></li>`).join('') + '</ul></details>';
    out.innerHTML = h;
  } catch (e) { stop(); out.innerHTML = `<p class="fail">${esc(e.message)}</p>`; }
  b.disabled = false;
}

async function startJob(kind) {
  const b = $('b_' + kind), out = $('out_' + kind); b.disabled = true;
  const stop = timer(out, kind === 'batch' ? 'Running 30 contacts in parallel...' : 'Running evals on 30 contacts in parallel...');
  try {
    const {call_id} = await post('/api/' + kind, kind === 'evals' ? {judge: $('judge').value} : {});
    let r;
    while (true) {
      await new Promise(res => setTimeout(res, 3000));
      r = await (await fetch('/api/result/' + call_id)).json();
      if (r.done || r.detail) break;
    }
    stop();
    if (r.detail) throw new Error(r.detail);
    out.innerHTML = kind === 'batch' ? showBatch(r.result) : showEvals(r.result);
    if (kind === 'evals') loadHistory();
  } catch (e) { stop(); out.innerHTML = `<p class="fail">${esc(e.message)}</p>`; }
  b.disabled = false;
}

function showBatch(r) {
  let h = `<p><span class="stat"><span class="big">${r.parallel_seconds}s</span><br>in parallel on Modal</span>
    <span class="stat"><span class="big">${r.one_by_one_seconds}s</span><br>one-by-one</span>
    <span class="stat"><span class="big">${r.speedup}x</span><br>faster</span></p>
    <p class="muted">${r.contacts} contacts: ${r.drafted} drafted, ${r.refused} refused (by design, e.g. thin notes), ${r.errors} errors.</p>
    <table><tr><th>Contact</th><th>Stage</th><th>Time</th><th>Model</th><th>Result</th></tr>`;
  for (const x of r.results) h += `<tr><td>${esc(x.contact_id)} ${esc(x.name)}<br><span class="muted">${esc(x.org)}</span></td>
    <td>${esc(x.stage)}</td><td>${x.seconds}s</td><td>${esc(x.model_used)}</td>
    <td>${x.error ? '<span class="fail">' + esc(x.error) + '</span>' : x.message ? esc(x.message)
      : '<details><summary>' + esc(x.subject) + '</summary><pre>' + esc(x.body) + '</pre></details>'}</td></tr>`;
  return h + '</table>';
}

function summaryTable(rows) {
  let h = '<table><tr><th>Eval</th><th>Pass rate</th><th>Target</th><th>Cases</th><th>Status</th></tr>';
  for (const s of rows) h += `<tr><td>${esc(s.eval)}</td><td>${s['pass_rate_%']}%</td><td>${s['target_%'] ?? ''}${s['target_%'] != null ? '%' : ''}</td>
    <td>${s.passed}/${s.cases}</td><td class="${s.status === 'meets target' ? 'pass' : 'fail'}">${esc(s.status)}</td></tr>`;
  return h + '</table>';
}

function showEvals(r) {
  let h = `<p class="muted">Run ${esc(r.run)} · agent ${esc(r.agent_model)} · judge ${esc(r.judge_model)} · ${r.seconds}s for ${r.contacts} contacts · saved to the Modal Volume</p>`
    + summaryTable(r.summary);
  if (r.failures.length) h += '<details><summary>Failed checks (' + r.failures.length + ')</summary><table>' +
    r.failures.map(f => `<tr><td>${esc(f.contact_id)}</td><td>${esc(f.eval)}</td><td>${esc(f.detail)}</td></tr>`).join('') + '</table></details>';
  return h;
}

async function loadHistory() {
  try {
    const runs = await (await fetch('/api/eval-history')).json();
    $('hist').innerHTML = runs.length ? runs.map(r => `<p><b>${esc(r.run)}</b> · agent ${esc(r.agent_model)} · judge ${esc(r.judge_model)} · ${r.seconds}s</p>` + summaryTable(r.summary)).join('')
      : '<p class="muted">No runs yet.</p>';
  } catch (e) { $('hist').innerHTML = '<p class="fail">Could not load history.</p>'; }
}
loadHistory();
</script></body></html>"""
