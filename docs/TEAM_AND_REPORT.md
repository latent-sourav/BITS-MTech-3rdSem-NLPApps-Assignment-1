# Four-student division and report checklist

The application code handles most of the repetitive analysis. Assign each member a distinct contribution, keep a shared change log, and review the final outputs together.

## Suggested division

1. **Student 1 — Dataset and preprocessing:** choose the product/topic; locate and verify a permitted, topic-relevant dataset; prepare 100+ unique posts in `data/posts.csv`; document source/license, collection date/method, filters, and cleaning counts.
2. **Student 2 — LLM integration and prompts:** review the provider/model available to the team, configure the API key privately in the lab, run the analysis, inspect `prompts_and_responses.jsonl`, and record model, prompt, and quota details.
3. **Student 3 — Aggregate analysis and visualizations:** validate `aggregate_summary.json`, `report.md`, and all three charts; explain sentiment/emotion percentages, recurring concerns/themes, and timestamp limits on emerging-topic claims.
4. **Student 4 — Challenge, evaluation, and submission assembly:** verify `challenge_analysis.json` against the challenge post, manually review at least five representative outputs, discuss sarcasm/slang/abbreviations/emojis/context and errors, gather each required Prayogshala proof screenshot, and assemble/cross-check the submission.

All four students should understand the findings and be ready to explain their part. The assignments above are suggested ownership, not a substitute for team review or any instructor-specific division.

## Report contents

Use generated `reports/final/report.md` as the results draft, then add:

- **Dataset:** selected product/service, source and license/permission, collection date/method, number collected and number retained after missing/duplicate removal, and known sampling bias.
- **Method:** preprocessing rules, selected provider/model, prompt design, batch size, API setup (never the key), and how the team handled rate limits.
- **Examples:** include at least five actual input posts and their structured outputs from `representative_examples.json` or `analysis_results.csv`. Explain whether each classification is reasonable.
- **Aggregate results:** sentiment percentages, emotion distribution, recurring themes/concerns, all three charts, and appropriately qualified emerging topics.
- **Challenge task:** include the complete challenge JSON/output, aspect-level sentiments, confidence, and why the negative app/payment/support experience outweighs the positive interface comment.
- **Limitations and reflection:** discuss sarcasm, slang, abbreviations, emojis, missing context, model bias, confidence calibration, and any errors found through manual review.
- **Evidence and references:** required Prayogshala portal screenshot(s), dataset citation/license, and official model/provider documentation as needed by the instructor.

The program creates draft report files but cannot collect the team's real posts, validate dataset rights, capture student credentials in the lab portal, or author the team's empirical interpretation. Never include API keys in the submission. Check whether the instructor expects the credential screenshot in a private submission rather than a public repository.
