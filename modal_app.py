"""Outreach Agent on Modal.

agent.py, evals.py and tracing.py are copied unchanged from the original Outreach Agent repo
(Streamlit version, separate). This file is the new Modal layer:

  draft          one contact, in its own container (Groq + Tavily keys from a Modal Secret)
  batch_job      all 30 sample contacts at once with .map(), timed against one-by-one
  eval_job       the 8 eval checks on every contact in parallel, saved to a Modal Volume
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

keys = modal.Secret.from_name("outreach-keys")  # GROQ_API_KEY, TAVILY_API_KEY, DEMO_PASSWORD
eval_runs = modal.Volume.from_name("outreach-eval-runs", create_if_missing=True)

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

# ---------- Groq free-tier rate limits ----------
# Free Groq allows about 10 requests a minute per model. When 30 containers start at once they share that
# limit, so a call that gets "429 rate limit" waits the time Groq asks for (plus a random extra, so the
# containers don't all retry in the same second) and tries again. Daily limits are not retried.

rate_wait = {"seconds": 0.0}  # time this container spent waiting on rate limits for the current contact


def wait_on_rate_limits(max_tries: int = 12):
    """Wrap agent.llm_json (used by the agent and the judges) with rate-limit retries. agent.py is unchanged."""
    import random
    import re

    import agent

    if getattr(agent.llm_json, "retries_rate_limits", False):
        return
    if agent.provider() == "groq" and "groq" not in agent._clients:
        # The OpenAI SDK quietly retries a 429 twice, sleeping as long as Groq asks. That hid rate-limit waits
        # inside run times. Turn it off so every wait goes through the counted retry below.
        from openai import OpenAI
        agent._clients["groq"] = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1",
                                        max_retries=0)
    original = agent.llm_json

    def llm_json(*args, **kwargs):
        for attempt in range(max_tries):
            try:
                return original(*args, **kwargs)
            except Exception as e:
                msg = str(e).lower()
                daily = "per day" in msg or "(tpd)" in msg or "(rpd)" in msg
                if not ("429" in msg or "rate limit" in msg) or daily or attempt == max_tries - 1:
                    raise
                m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", msg)
                wait = 10.0
                if m:
                    wait = float(m.group(1) or 0) * 60 + float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)
                wait = min(wait, 60) + random.uniform(1, 8)
                rate_wait["seconds"] += wait
                time.sleep(wait)

    llm_json.retries_rate_limits = True
    agent.llm_json = llm_json


# ---------- 1. One contact ----------

@app.function(image=image, secrets=[keys], timeout=15 * 60)
def draft(contact: dict) -> dict:
    """Research one contact and draft the email, inside its own Modal container."""
    import agent

    wait_on_rate_limits()
    rate_wait["seconds"] = 0.0
    agent.last_model_used = ""
    start = time.time()
    try:
        out = asdict(agent.run_contact(contact, TOPIC, SENDER))
        out["error"] = ""
    except Exception as e:  # one bad contact should not stop a batch
        out = {"stage": agent.route(str(contact.get("call_notes") or "")), "subject": "", "body": "",
               "message": "", "warnings": [], "sources": [], "error": f"{type(e).__name__}: {str(e)[:300]}"}
    out.update(contact_id=contact.get("contact_id", ""), name=contact.get("name", ""), org=contact.get("org", ""),
               seconds=round(time.time() - start, 1), waited=round(rate_wait["seconds"], 1),
               model_used=agent.last_model_used or agent.model())
    return out


def sample_contacts() -> list[dict]:
    path = Path(__file__).parent / "data" / "contacts_sample.csv"
    with open(path, newline="") as f:
        return [{k: (v or "") for k, v in row.items()} for row in csv.DictReader(f)]


# ---------- 2. Batch: all contacts in parallel ----------

@app.function(image=image, secrets=[keys], timeout=30 * 60)
def batch_job(limit: int = 30, measure_one_by_one: bool = False) -> dict:
    contacts = sample_contacts()[:limit]
    start = time.time()
    results = list(draft.map(contacts))  # one container per contact
    wall = time.time() - start
    if measure_one_by_one:
        # Real measurement: the same contacts again, one at a time, waits included.
        time.sleep(60)  # let the per-minute rate limit reset so the parallel run doesn't slow this one
        start = time.time()
        for c in contacts:
            draft.remote(c)
        one_by_one, measured = time.time() - start, True
    else:
        # Estimate: each contact's own run time added up, minus time spent waiting on rate limits.
        one_by_one, measured = sum(r["seconds"] - r["waited"] for r in results), False
    return {
        "contacts": len(results),
        "rate_limit_waits": round(sum(r["waited"] for r in results), 1),
        "parallel_seconds": round(wall, 1),
        "one_by_one_seconds": round(one_by_one, 1),
        "one_by_one_measured": measured,
        "speedup": round(one_by_one / wall, 1) if wall else 0,
        "drafted": sum(1 for r in results if r["body"]),
        "refused": sum(1 for r in results if r["message"]),
        "errors": sum(1 for r in results if r["error"]),
        "results": results,
    }


# ---------- 3. Evals: the 8 checks from evals.py, one container per contact ----------

@app.function(image=image, secrets=[keys], timeout=15 * 60)
def eval_one(contact: dict) -> list[dict]:
    """Run evals.run_evals on a single contact. evals.py is unchanged: we point it at a one-row CSV."""
    import pandas as pd

    import evals

    wait_on_rate_limits()
    one = Path(f"/tmp/{contact['contact_id']}.csv")
    pd.DataFrame([contact]).to_csv(one, index=False)
    evals.SAMPLE = one
    try:
        return evals.run_evals(sender=SENDER).to_dict("records")
    except Exception as e:  # e.g. Groq daily limit: record it instead of losing the whole run
        return [{"contact_id": contact["contact_id"], "name": contact["name"], "eval": "Agent error",
                 "result": "fail", "detail": f"{type(e).__name__}: {str(e)[:300]}", "judge": "code"}]


@app.function(image=image, secrets=[keys], volumes={EVAL_DIR: eval_runs}, timeout=60 * 60)
def eval_job() -> dict:
    import json

    import pandas as pd

    import agent
    import evals

    contacts = sample_contacts()
    start = time.time()
    rows = [r for rs in eval_one.map(contacts)
            for r in rs]
    wall = time.time() - start
    df = pd.DataFrame(rows)
    summary = evals.summarize(df)

    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    meta = {"run": stamp, "agent_model": agent.model(), "judge_model": evals.judge_model(), "seconds": round(wall, 1),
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
            raise HTTPException(403, "Wrong password. Batch and eval runs use a lot of the daily API quota.")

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
        if req.get("contact_id") in contacts:
            contact = contacts[req["contact_id"]]
        else:
            contact = {k: str(req.get(k, "")).strip()[:2000] for k in ("name", "role", "org", "call_notes")}
            if len(contact["name"].split()) < 2 or not contact["role"] or not contact["org"]:
                raise HTTPException(400, "Give a full name, a role and a company.")
            contact["contact_id"] = "custom"
        return await draft.remote.aio(contact)

    @api.post("/api/batch")
    async def start_batch(request: Request):
        req = await request.json()
        check_password(req)
        call = await batch_job.spawn.aio(10 if str(req.get("size")) == "10" else 30, bool(req.get("measure")))
        return {"call_id": call.object_id}

    @api.post("/api/evals")
    async def start_evals(request: Request):
        req = await request.json()
        check_password(req)
        call = await eval_job.spawn.aio()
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


# ---------- Command line (optional; the web page does the same) ----------

@app.local_entrypoint()
def main(contact_id: str = "C01", batch: bool = False, run_evals: bool = False, size: int = 30):
    if batch:
        out = batch_job.remote(size)
        print(f"{out['contacts']} contacts: parallel {out['parallel_seconds']}s vs one-by-one "
              f"{out['one_by_one_seconds']}s ({out['speedup']}x)")
        return
    if run_evals:
        out = eval_job.remote()
        for row in out["summary"]:
            print(f"{row['eval']:<26} {row['pass_rate_%']:>4}%  ({row['passed']}/{row['cases']})")
        return
    contact = {c["contact_id"]: c for c in sample_contacts()}[contact_id]
    result = draft.remote(contact)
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

<section id="pwbox">
 <label>Password (needed for batch and eval runs)</label><input id="pw" type="password" style="max-width:320px">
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
 <h2>2. Batch: sample contacts in parallel</h2>
 <p class="muted">Modal's <code>.map()</code> starts one container per contact. Tick the box to also run the same contacts
 one at a time and measure that for real; otherwise one-by-one is estimated from each contact's own run time,
 without time spent waiting on the free Groq plan's per-minute limit.</p>
 <label>Contacts</label><select id="size" style="max-width:240px"><option value="10">First 10 (about 1 minute)</option>
  <option value="30">All 30 (a few minutes)</option></select>
 <label><input type="checkbox" id="measure" style="width:auto"> Also measure one-by-one for real (takes longer, uses twice the API quota)</label>
 <button id="b_batch" onclick="startJob('batch')">Run batch</button>
 <div id="out_batch"></div>
</section>

<section>
 <h2>3. Evals: 8 checks on every draft</h2>
 <p class="muted">6 code checks plus 2 LLM-judge checks (grounding, quality) on a separate judge model. Results are saved to a Modal Volume.</p>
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
    body: JSON.stringify({...body, password: $('pw').value})});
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
  const stop = timer(out, 'Researching and drafting...');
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
  const stop = timer(out, kind === 'batch' ? `Running ${$('size').value} contacts in parallel${$('measure').checked ? ', then one by one' : ''}...` : 'Running evals on 30 contacts in parallel...');
  try {
    const {call_id} = await post('/api/' + kind, kind === 'batch' ? {size: $('size').value, measure: $('measure').checked} : {});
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
    <span class="stat"><span class="big">${r.one_by_one_seconds}s</span><br>one-by-one (${r.one_by_one_measured ? 'measured' : 'estimated'})</span>
    <span class="stat"><span class="big">${r.speedup}x</span><br>faster</span></p>
    <p class="muted">${r.contacts} contacts: ${r.drafted} drafted, ${r.refused} refused (by design, e.g. thin notes), ${r.errors} errors.
    Waited ${r.rate_limit_waits}s in total on Groq's free-plan rate limit.</p>
    <table><tr><th>Contact</th><th>Stage</th><th>Time</th><th>Rate-limit wait</th><th>Model</th><th>Result</th></tr>`;
  for (const x of r.results) h += `<tr><td>${esc(x.contact_id)} ${esc(x.name)}<br><span class="muted">${esc(x.org)}</span></td>
    <td>${esc(x.stage)}</td><td>${x.seconds}s</td><td>${x.waited}s</td><td>${esc(x.model_used)}</td>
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
