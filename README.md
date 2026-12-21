# Outreach Agent on Modal

A Modal take-home: my existing Outreach Agent (researches a contact, drafts a customer-discovery email, scored by 8 evals) rebuilt to run on [Modal](https://modal.com).

The agent logic (`agent.py`, `evals.py`, `tracing.py`) is copied unchanged from the original Streamlit project, which lives in a separate repo. Everything Modal-specific is new and in `modal_app.py`.

## What runs on Modal

| Part | Modal feature |
| --- | --- |
| Draft one contact | `@app.function` container; Groq and Tavily keys come from a Modal Secret |
| Batch of 30 contacts | `.map()`: one container per contact, timed against running them one by one |
| Evals | The 8 checks run per contact in parallel; results saved to a Modal Volume |
| LLM judge | Qwen3 30B (open weights) served with vLLM on an H100; scales to zero after 5 idle minutes |
| Model weights | Downloaded once into a Volume, so GPU cold starts skip the download |
| Web page | FastAPI `@modal.asgi_app` with a public URL; long runs use `spawn()` and polling |

The agent can run on Groq (gpt-oss-120b, the model the evals were tuned on) or on the self-hosted GPU model, picked on the page.

## Deploy

`.github/workflows/deploy_modal.yml` runs `modal deploy` on every push to `main`. It needs these repository secrets:

- `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`
- `GROQ_API_KEY`, `TAVILY_API_KEY`
- `DEMO_PASSWORD` (optional): locks GPU, batch and eval runs on the public page

The workflow's run summary shows the page link.

## Files

| File | What it is |
| --- | --- |
| `modal_app.py` | The Modal app: functions, GPU server, web page |
| `agent.py` | The agent: router, web research, drafting, rule checks |
| `evals.py` | The 8 eval checks and LLM-judge prompts |
| `data/` | 30 synthetic sample contacts, answer key, email templates, past eval rounds |
