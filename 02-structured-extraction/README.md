# Structured output: three ways to get JSON you can trust

Level: intermediate

Most LLM features at work end up as "read this messy text and give me fields I can put in a database". This project compares three ways of doing that on 10 job postings I wrote to be realistically messy: salaries as "28k-34k", "7,000-9,500 per month" and "70.000 - 85.000 EUR brutto", remote policies buried mid-sentence, a recruiter's casual LinkedIn post.

## The three methods

| method | how it works | what can go wrong |
|---|---|---|
| `prompt_json` | ask for JSON in the prompt, validate with Pydantic, and on failure send the validation error back and ask again (up to 2 retries) | code fences, missing keys, wrong types. Retries fix most of it but cost extra calls |
| `json_schema` | structured outputs: the API constrains the reply to my JSON schema | the JSON is always valid, but the values can still be wrong |
| `strict_tool` | a `save_job_posting` tool with `strict: true`, so the arguments must match the schema | the model has to decide to call the tool. Forcing a specific tool isn't supported on the newest models, so the prompt has to ask for it |

All three share the same extraction rules (annual salaries, ISO currency codes, what counts as hybrid) and the same Pydantic model, so the only difference is the mechanism.

## Scoring

Every field is scored against hand-written gold labels in `postings.jsonl`:

- exact match for numbers, currency and work mode
- location only needs the main city or region right ("Manchester" counts for "Manchester, UK")
- skills use overlap (intersection over union), so getting 3 of 4 skills right scores 0.75 instead of 0

## Run it

```bash
export ANTHROPIC_API_KEY=...
python extract.py   # writes results.md with per-method and per-field scores
pytest              # offline
```

## Things I learned while building it

- Valid JSON and correct JSON are different problems. Schemas fix the first. Only clear rules and an eval set fix the second.
- The hardest fields were the ones that need a decision, not reading: is "remote-first but we meet in Lisbon once a quarter" remote or hybrid? Is SGD 7,000 a month 84,000 a year? Writing the rule down in the prompt mattered more than the extraction method.
- Writing gold labels made me realise my own labels were ambiguous in places. That is normal, and it's why an eval set needs a short written spec next to it.
- Retrying with the validation error is a cheap trick worth keeping for any API or model that doesn't support schemas.
