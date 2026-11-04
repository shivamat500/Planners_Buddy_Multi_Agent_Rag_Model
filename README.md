# Gemini RAG Agent

A document Q&A chatbot: LangGraph agent, local FAISS retrieval (fastembed
embeddings), Google Gemini for answers, optional Tavily web fallback, guardrails,
per-visitor memory, rate limiting, and a small web UI. Deployed on Render.

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env            # then put your GEMINI_API_KEY in .env
# put your PDFs / .txt / .md files in ./docs  (delete docs/SAMPLE_replace_me.txt)
python ingest.py ./docs         # builds ./faiss_index

pytest                          # unit tests, no API key needed
python main.py                  # CLI chat
uvicorn app:app --reload        # web UI at http://127.0.0.1:8000
```

No API key yet? Set `OFFLINE_MODE=true` to try retrieval without any Gemini call.

## Multi-agent design (documents + spreadsheets)

A LangGraph graph with specialist agents and a supervisor:

| Agent | Job | Tools |
|---|---|---|
| **Supervisor** | Reads the question, picks a specialist (numbers in a table -> data, otherwise -> documents). Defaults to documents when unsure. | none (one Gemini call) |
| **Data agent** | Writes SQL, runs it, reads any error and fixes its own query (up to 3 tries). | SQL guard + **DuckDB** over `data/*.csv, *.xlsx` |
| **Document agent** | Searches the PDFs/text, falls back to web search, writes the answer. | FAISS, Tavily, Gemini |
| **Critic agent** | Scores document answers against the source text and corrects weak ones. | Gemini |

Ask things like *"AMAZON 202506 total Sales_offtake_eaches/offtake_forecast_eaches for Red Label"*:
the data agent never sees rows, only column names and allowed values. DuckDB does the
arithmetic, so totals are exact, and every answer shows the SQL used so a planner can verify it.
If the data agent decides a question is really about the documents, it hands it over.

**SQL safety.** The SQL is written by an LLM, so it passes two defences: a strict guard
(`SELECT`/`WITH` only, one statement, no file, network or admin functions) and a locked-down
engine (DuckDB with external access off and config locked). Nothing the model writes is ever
`exec`'d as Python.

- `data/sample_forecast.csv` is **synthetic demo data** (regenerate with
  `python make_sample_data.py`). Delete it and add your own file.
- If DuckDB is not installed the app falls back to SQLite (Python 3.12+); the answers are
  the same, the SQL dialect is slightly smaller.
- Cost per question: 1 supervisor call, then either 1-3 data-agent calls, or the document
  agent's answer call plus the critic call.
- Needs Gemini, so it is off in `OFFLINE_MODE`. Disable with `ENABLE_DATA_AGENT=false`.
- **Do not commit confidential company data to a public repo or a personal Render
  deploy.** Use your organisation's approved environment for real data.

## User feedback (thumbs up / down)

Every answer gets 👍 / 👎 buttons; 👎 opens an optional "what was wrong?" box. The
server remembers what was asked and answered, so the browser only sends back an
answer id, a rating and a comment: nobody can rate another visitor's answer or
attach a made-up question. Comments are PII-redacted and capped at 500 characters.

To read the feedback, set `FEEDBACK_ADMIN_TOKEN` (a long random string) and call:

```bash
curl -H "X-Admin-Token: <token>" https://<your-app>.onrender.com/api/feedback/summary
curl -H "X-Admin-Token: <token>" https://<your-app>.onrender.com/api/feedback/export -o feedback.csv
```

Without the token both URLs return 404. `summary` gives totals, the approval rate and
a split between spreadsheet and document answers. Review the 👎 rows to find missing
documents, confusing column names or wrong queries.

**Render's free plan wipes the disk on every deploy/restart**, so feedback is lost
unless you download the CSV first (or attach a paid persistent disk mounted at
`feedback_store`). Feedback contains the questions and answers, so for company data
store it in your organisation's approved environment.

## Deploy: GitHub, then Render

1. **Add your documents** to `docs/` and delete `docs/SAMPLE_replace_me.txt`.
   The index is built from this folder during every Render build, so commit the
   documents (keep them small enough for GitHub, and only if they may be public
   in your repo).
2. **Push to GitHub**
   ```bash
   git init && git add . && git commit -m "RAG agent"
   git branch -M main
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```
   `.env` is git-ignored, so your key is not uploaded.
3. **On render.com**: *New +* then *Blueprint*, choose the repo. Render reads
   `render.yaml`. When prompted, paste `GEMINI_API_KEY` (and optionally
   `TAVILY_API_KEY`). Deploy.
   - Manual alternative: *New +* then *Web Service*, Runtime *Python 3*,
     Build `pip install -r requirements.txt && python ingest.py ./docs`,
     Start `uvicorn app:app --host 0.0.0.0 --port $PORT`,
     Health check path `/healthz`, plus the env vars above and `PYTHON_VERSION=3.12.8`.
4. Open the `onrender.com` URL. The first build takes several minutes (it
   downloads the embedding model); the free plan sleeps when idle, so the first
   request after a pause is slow.

To change the documents later: edit `docs/`, commit, push. Render rebuilds the index.

## Notes

- **Free-tier quotas.** Each question makes 2 Gemini calls (answer + self-critique).
  Set `ENABLE_SELF_CRITIQUE=false` to make it 1.
- **Memory.** Chat history is stored per visitor in `memory_store/`, which is
  wiped on every Render deploy/restart (free plan has no persistent disk).
- **Retrieval threshold.** If good questions return "could not find", lower
  `RETRIEVAL_MIN_SCORE` (default 0.35); if unrelated chunks come back, raise it.
- **Locking versions.** Once `pip install -r requirements.txt` works for you,
  run `pip freeze > requirements.lock` and keep it for reproducible rebuilds.
