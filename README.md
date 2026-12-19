# Social Media Sentiment and Emotion Analysis Using LLMs

Python project for the NLP Applications Assignment 1 (PS-2). It cleans a CSV of social-media posts, asks a selected LLM API to classify sentiment/emotion/theme, analyzes the assignment's challenge post, and creates JSON/CSV/Markdown reports and charts.

> **Assignment dataset:** `data/posts.csv` contains 200 real, filtered Airbnb guest reviews from an Inside Airbnb snapshot licensed under CC BY 4.0. Provenance and filtering details are in `docs/DATASET.md`. `data/example_posts.csv` contains only five fabricated smoke-test rows and must not be used as assignment evidence.

## What the application produces

For each post: `post_id`, `sentiment` (Positive/Negative/Neutral), `emotion`, `topic`, `evidence`, and `confidence` (0–1). It also produces:

- `reports/analysis_results.json` and `analysis_results.csv`
- `reports/representative_examples.json` (up to five real input examples, selected across sentiment labels when available)
- `reports/aggregate_summary.json` and `reports/report.md`
- `reports/challenge_analysis.json` with aspect-level sentiments
- `reports/prompts_and_responses.jsonl` with prompts and raw model responses
- `reports/charts/` with sentiment, emotion, theme and sentiment-by-theme PNG charts
- `reports/evaluation.json` (agreement with `--gold` hand labels) and `stress_test_results.json` (from `--stress-input`)

`report.md` is fully generated: dataset provenance, cleaning counts, the exact prompt, per-example raw model JSON, key observations, hand-label agreement, the challenge analysis (with its prompt and JSON), and a sarcasm/slang/emoji/context discussion with an optional stress test.

**Method notes.** Each post gets exactly one theme from a fixed taxonomy (`DEFAULT_THEMES`, or your own via `--themes-file`), so counts are comparable. Emotions outside the allowed list are rejected and retried, not silently remapped. Each result carries `evidence_verified` (whether the quote is verbatim in the post). HTML tags such as `<br/>` are stripped during cleaning.

Posts may include an optional ISO-8601 `created_at` value. Potentially emerging topics are compared across the earlier/later halves only when at least 20 posts have parseable timestamps; otherwise the report clearly says temporal analysis is unavailable.

## 1. Set up Python

Use Python 3.10 or later. In a terminal at the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For Windows PowerShell, create the environment with `py -m venv .venv`, activate it with `.venv\Scripts\Activate.ps1`, then run the same `python -m pip` commands.

## 2. Configure an LLM API

**Recommended first try: Google Gemini Developer API via Google AI Studio, using `gemini-3.5-flash-lite` if it remains available on your account.** Google's model page currently lists it as a stable model with free-tier input/output tokens and structured-output support. For 100 posts, the default 25-post batches require four classification requests plus one challenge request. This is a small workload, but no provider promises enough quota or uninterrupted service for every account. Limits depend on model, project, account status, and change over time. Check the active rate limits in AI Studio immediately before the lab run.

1. Create a key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` (`cp .env.example .env` on macOS/Linux; `Copy-Item .env.example .env` in PowerShell).
3. Add the key to `GEMINI_API_KEY` in `.env`; keep the file private and never commit or paste the key into a notebook/report.
4. Choose a currently available free-tier model in AI Studio and update `GEMINI_MODEL` if `gemini-3.5-flash-lite` is unavailable to your project.

The Gemini free tier's terms say submitted content may be used to improve Google's products. Do not send private, sensitive, or disallowed posts; confirm the dataset license and course rules allow third-party processing.

**Optional alternative: Groq.** Create an API key in the [Groq Console](https://console.groq.com/keys), set `GROQ_API_KEY` in `.env`, and confirm a currently available model and your organization's rate limits in the console. Switch explicitly with `--provider groq`; the program never silently changes provider. Free limits are account/model-specific and can change. If one provider is out of quota, wait for reset and resume, or explicitly switch to another configured provider.

See the official current provider limits and terms: [Gemini model information](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite), [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), [Gemini pricing/free-tier details](https://ai.google.dev/gemini-api/docs/pricing), and [Groq rate limits](https://console.groq.com/docs/rate-limits). API access requires the Prayogshala environment to have outbound access to the selected API.

## 3. Collect and prepare the assignment dataset

1. Select one topic (for example, a product, service, brand, or campaign) and keep it consistent.
2. Obtain at least 100 **relevant, permitted** short posts from a public dataset whose terms/license allow your use, or prepare a dataset manually under the relevant platform rules. Dataset discovery sites such as Hugging Face Datasets or Kaggle are starting points, not proof of permission: inspect the individual dataset card/license and collection method. Generic sentiment data is not automatically relevant to your selected product.
3. Do not scrape platforms or bypass access controls. Check the dataset's terms and the LLM provider's data terms before sending posts to an API. Record the source URL, author/maintainer, license, collection date/method, topic, and any filtering in your assignment report.
4. Copy `data/posts_template.csv` to `data/posts.csv` and fill it with `post_id,created_at,text`. `post_id` may be left blank (the application assigns an ID); `created_at` is optional and should be ISO-8601 if included. The `text` column is required.
5. Keep the CSV UTF-8 encoded. Do not put credentials in the CSV. The cleaner drops blank rows and duplicate cleaned text, removes URLs and @mentions, and preserves hashtags and emojis.
6. Confirm at least 100 unique usable rows remain after cleaning. The normal assignment run enforces this automatically.

## 4. Run a small API smoke test

With one provider key configured and the virtual environment active:

```bash
python -m social_analysis \
  --input data/example_posts.csv \
  --topic "Example mobile app" \
  --allow-small \
  --output-dir reports/demo
```

This makes one request for the five demo posts and one for the challenge analysis. It requires a working API key and still consumes provider quota. Inspect `reports/demo/report.md`, the JSON/CSV files, charts, and prompt/response log. Remove the `--allow-small` option for the actual assignment.

## 5. Run the full assignment

```bash
python -m social_analysis \
  --input data/posts.csv \
  --topic "Airbnb guest stays" \
  --provider gemini \
  --batch-size 25 \
  --themes-file data/themes_airbnb.txt \
  --gold data/gold_labels.csv \
  --stress-input data/stress_posts.csv --stress-gold data/stress_gold.csv \
  --dataset-notes docs/DATASET.md \
  --output-dir reports/final
```

`data/gold_labels.csv` holds 32 hand labels (sentiment/emotion/theme) drafted for validation, and `data/stress_posts.csv` holds 14 purpose-written hard posts (sarcasm, emoji, hashtags, slang, abbreviations, negation, mentions/URLs) with expected labels in `data/stress_gold.csv`. **Review and correct these labels yourself before submitting**; they are a starting point, not ground truth. Remove the three optional flags if you do not want them.

**Free-tier rate limits.** Every API request (including retries, the challenge call and the stress batch) is spaced at least `--min-interval` seconds apart (default 6 s, about 10 requests/minute; also settable via `LLM_MIN_INTERVAL`). On HTTP 429/5xx the program waits 15 s, 30 s, 60 s, ... and retries up to 5 times. If you still hit 429, rerun with e.g. `--min-interval 15 --resume`; completed batches are not repeated. A full run is about 10 requests, so expect roughly one to two minutes of waiting.

**Important:** results already in `reports/final/` were produced by the earlier prompt (free-text themes) and must be regenerated with the command above; the new prompt, taxonomy and report only take effect on a fresh run. Use `--provider groq` only if you configured and checked that provider. A batch size of 25 means about four post-classification calls plus one challenge call for 100 posts. Smaller batches use more calls and may help if the model returns malformed/truncated JSON. The application retries transient quota/server errors a few times, saves completed batches in `run_state.json`, and reports the error if it cannot proceed. After a temporary failure/reset, rerun with the same input/topic/provider/model and `--resume`. To switch providers, start a new output directory; a resume cannot mix provider/model results:

```bash
python -m social_analysis \
  --input data/posts.csv \
  --topic "Airbnb guest stays" \
  --provider gemini \
  --batch-size 25 \
  --themes-file data/themes_airbnb.txt \
  --output-dir reports/final \
  --resume
```

Resume is allowed only when topic, provider/model, and post IDs match the saved run. To start over, omit `--resume`; the output directory's run state/transcript will be replaced.

## 6. Run on Prayogshala Virtual Lab

1. Sign in through the course's Prayogshala portal with your own student account. Confirm the lab has outbound network access to your selected API endpoint and allows installing the listed packages. If it does not, do not bypass lab restrictions; ask the course instructor/lab support how to proceed.
2. Upload/clone this project into your permitted lab workspace and upload the licensed `data/posts.csv` there. Do not put API keys in source files or shared notebooks.
3. In the lab terminal, create/activate a virtual environment if permitted, install the project with `python -m pip install -e .`, and configure the provider key using the environment-variable mechanism permitted by the lab. Keep the key out of notebook cells, screenshots, and reports.
4. Run the smoke test once, then the full command above. If a batch fails for quota, follow the error, wait for reset or explicitly select a configured alternative, and use `--resume`.
5. Open `reports/final/report.md`, check the output counts and representative posts, and verify all three PNG charts exist. Review `prompts_and_responses.jsonl` and the JSON results for malformed or unsupported classifications.
6. Capture the required Prayogshala portal screenshots showing your own account and the completed run. **Crop out the browser address bar before saving or committing them**: it contains a live session token. Save them under `docs/evidence/` and embed them with `--evidence-image` (see below).
7. Download the report files and charts and assemble the final submission using [the team/report checklist](docs/TEAM_AND_REPORT.md).

### Rebuild the report and PDF without calling the API

```bash
python -m social_analysis --report-only --input data/posts.csv --topic "Airbnb guest stays" \
  --themes-file data/themes_airbnb.txt --gold data/gold_labels.csv \
  --stress-input data/stress_posts.csv --stress-gold data/stress_gold.csv \
  --dataset-notes docs/DATASET.md --output-dir reports/final \
  --evidence-image docs/evidence/prayogshala_command_and_run.png \
  --evidence-image docs/evidence/prayogshala_run_complete.png
python scripts/build_pdf.py reports/final      # needs pandoc + xelatex
```

`--report-only` regenerates `report.md` and the charts from the saved JSON results (no API call). `scripts/build_pdf.py` writes `reports/final/report.pdf` with the charts and screenshots embedded; emoji are shown as text labels in the PDF only.

## 7. Run tests without an API key

```bash
python -m unittest discover -s tests -v
```

The tests mock the LLM and check cleaning (including HTML tags), strict validation (themes, emotions, evidence), challenge output, hand-label evaluation, aggregation, and chart/report creation; they do not call either provider.

## Limitations

LLMs may misread sarcasm, slang, abbreviations, emojis, negation, or missing conversation context. The prompt asks for evidence and a confidence score, but model confidence is not a calibrated probability. Review at least five representative classifications manually, document errors/bias and prompt/model details, and do not present generated sentiment labels as objective ground truth.
