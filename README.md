# prompt_cost

CLI that prices recorded Claude usage or estimates request costs, including prompt caching, on the Claude API or
Google Cloud Vertex AI. Prices are transcribed in `prompt_cost/pricing.py` with an as-of date for each source.

- Claude API: the [Anthropic pricing page](https://platform.claude.com/docs/en/about-claude/pricing)
- Vertex AI: the
  [Vertex pricing page](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing#anthropics-claude-models)

```bash
uv sync
uv run prompt-cost <command> ...     # or: uv run python -m prompt_cost <command> ...
```

Development: `uv run pytest`, `uv run ruff check .`, `uv run mypy`.

| Command | Use it for | Accuracy |
|---|---|---|
| `transcript [path\|session-id\|latest]` | A real Claude Code session. Prices each recorded billing attempt. | Recorded usage at the selected list-price snapshot; warnings identify assumptions |
| `estimate` | One request built from its parts: prompt, AGENTS.md/CLAUDE.md, tools, other inputs, output, timing | API-assisted or character-based token estimates |
| `session scenario.yaml` | A timed multi-request conversation, simulating when cache entries expire | Same as `estimate` |
| `models` | Print the price table (`--platform vertex --endpoint us` for Vertex) | — |

## Claude API or Vertex AI

Nothing in a request or transcript says which platform served it, so pass it on every command:

- `--platform anthropic` is the default (Claude API list prices).
- `--platform vertex --endpoint <name>` uses Google's price list. The endpoint names are `global`, `us`, `eu`,
  `us-east5`, `europe-west1`, `asia-southeast1` and `asia-east1`.

On Vertex:

- **Endpoint pricing:** `global` costs the same as the Claude API. Every regional and multi-region endpoint
  is 1.1x, including batch and cache.
- **Long context:** Sonnet 4.5 is the only model with a long-context tier. If input is 200K tokens or more,
  every token in the request is billed at $6 / $22.50 (cache prices scale from the $6).
- **Not available:** fast mode and `inference_geo`. Passing either is an error; pick `--endpoint us` instead of
  `--geo us`.
- **Missing models:** a model that isn't on Vertex's price list (Mythos, Opus 4.1/4, Sonnet 4, Haiku 3.5) is an
  error. A model priced but not offered at the chosen endpoint gets a warning.
- **Opus 5.5 global batch:** Google lists $2.50 / $12.50, but its other batch rows and the US tab imply
  $2 / $10. The tool uses the published figure and warns on batch runs that hit it.
- **Web search:** Vertex's price table lists web search for Haiku 4.5, Sonnet 4.5/4.6, Sonnet 4 and Opus
  4/4.5/4.6 only. Searches on other models are still priced at $10/1k, with a warning.
- **Page errata:** the 2026-09-23 Vertex snapshot was checked against the tool (575 cells, both tiers, all 7 endpoints).
  The only mismatches were stray, duplicated or mislabelled rows on Google's page; see the comment in
  `pricing.py`. Two judgment calls:
  - The long-context threshold is ≥ 200K. The footnote says ≥; the column header says >.
  - Long-context batch requests get 50% off the long-context rates. The page prints no batch rates for that
    tier.
- **Sonnet 5.5:** added from the 2026-09-30 pricing pages at $2 / $10 globally and 1.1x on `us`/`eu`.
- **Token counting** on Vertex is free per Google's docs, with a default quota of 2,000 requests/minute.

## What goes into the cost

- **Input by type:** uncached input at the base rate, 5m cache writes at 1.25x, 1h cache writes at 2x, and cache
  reads at 0.1x (0.05x on Opus 5.5, 0.025x on Fable/Mythos 5.1).
- **Output:** thinking tokens are billed as output. On models that keep prior-turn thinking blocks (Opus 4.5+,
  Sonnet 4.6+, Fable/Mythos), those thinking tokens are billed again as input on later turns. Earlier models
  retain thinking through tool-result continuations; ordinary user input then removes all prior thinking
  and invalidates the cached prefix after the first removed block.
- **Tools:** the tool definitions plus the hidden tool-use system prompt (286–804 tokens depending on the model
  and `tool_choice`), and the Anthropic-defined bash (+244/325) and text-editor (+700) tools.
- **Modifiers, stacked the way the docs describe:** fast mode base rates first, then cache multipliers, then
  `inference_geo=us` (1.1x) and Batch (0.5x). Web search costs $10 per 1,000 searches.
- **Timing, which decides what caching costs.** A cache entry lives 5m or 1h from the *start* of the request
  that wrote or last read it, so generation time counts against the TTL. Reading an entry refreshes it for free.
  If the gap outlives the TTL, the whole prefix is written again. Prefixes below the model's minimum cacheable
  length (512–4,096 tokens) never cache.

`estimate` and `session` also print the same traffic under other policies: no caching, 5m TTL, 1h TTL, and batch.
Each alternative retains its own warnings. Batch comparisons reuse the scenario's supplied timings, so their
cache hits are an optimistic scheduling assumption. They also show the cost if every request misses cache,
including the selected cache-write premium; asynchronous batch execution can run concurrently and out of order.

## Token counts

`--tokenizer auto` (the default) picks the first backend that's available:

1. `count_tokens` on the Claude API, if `ANTHROPIC_API_KEY` is set
2. `count_tokens` on Vertex, if `--vertex-project` or `ANTHROPIC_VERTEX_PROJECT_ID` is set (uses GCP ADC)
3. A character estimate otherwise: about 4 chars per token, x1.3 on the Claude 4.7+ tokenizer. The report
   labels this as ESTIMATED.

`count_tokens` is free and returns an estimate. This tool counts text segments independently, so it does not
measure a complete structured request. Tool definitions use the endpoint's estimate of the hidden tool-use
system prompt. Built-in tool constants and image dimensions remain local estimates even with an API backend.
Reports identify those sources, and simulation JSON always sets `exact_tokens` to `false`.

Images use the [documented resizing and 28x28 patch rules](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates):
standard models have a 1568-pixel edge limit and 1568 visual-token budget; Claude 4.7+ models have limits of
2576 pixels and 4784 visual tokens. Dimensions estimate token cost without validating image bytes or uploads.

```bash
uv run prompt-cost estimate --tokenizer vertex --vertex-project YOUR_GCP_PROJECT \
  --claude-md AGENTS.md --builtin-tool bash --prompt prompt.txt \
  --output response.txt --thinking-tokens 2500 --duration 40s --prior-gap 7m
```

Text arguments take a file path, `-` for stdin, or literal text. `--prior-gap` is the time since an earlier
request with the same stable context finished; leave it out for a cold cache.

## Scenario files

See `examples/coding_session.yaml`. Each request takes:

- `user`, `tool_results`, `attachments`: new input
- `output` or `output_tokens`, plus `thinking_tokens`
- `duration`, and either `gap` (time after the previous response finished) or an absolute `at`
- `web_searches`
- `new_conversation: true`: keeps the stable context and drops the history

A content source is literal text, `{file: path}`, `{tokens: N}`, `{image: "WxH"}`, or a list of these.
Literal/file identities follow their content. Token counts and image dimensions do not identify content:
each occurrence gets a distinct identity by default. Supply an `id`, such as `{tokens: 5000, id: manual}`,
only when repeated sources represent the same content and should share cache entries. Known output content
also follows its content; labels are display metadata and never affect cache hits. Count-only output and
thinking get distinct identities because their content is unspecified.

## Transcript completeness and JSON output

Transcript reports retain one record per billed attempt, including its model, token counts, modifiers, and
cost. Per-model totals and the no-cache comparison use those attempt records. Nonempty `usage.iterations`
is authoritative even when it has one entry; cumulative streaming snapshots are deduplicated without
adding repeated usage counters.

Unpriced billable attempts make the report incomplete. Both text and JSON show that status, and the CLI
returns exit code `2` after printing the partial report. JSON includes `complete`, `status`, `skipped`,
and `warnings`; `complete` describes coverage, while warnings can still identify pricing assumptions in
a complete report. A missing cache-write TTL split, for example, is priced as 5m with a warning.

Simulation JSON keeps the numeric `what_if` totals and adds `what_if_details` with each alternative's
`total`, `warnings`, and optional `cold_cache_total`. `token_provenance` records the counting backend and
local approximation sources. `--no-what-if` sets both comparison fields to `null`.

The scenario-level `platform` defaults to `anthropic`. Set `platform: vertex` and choose a Vertex `endpoint`
(`global`, `us`, `eu`, `us-east5`, `europe-west1`, `asia-southeast1`, or `asia-east1`) to use Google's prices.
The example keeps `endpoint: global` so it can be switched without adding another scenario file.

## How the model was checked

Tested against about 49k pairs of consecutive requests in real Claude Code transcripts:

- In about 98% of pairs, the next request read exactly the previous request's cache reads plus writes. That
  confirms reads cover the whole prior prompt and writes cover only the new part.
- Prompt growth always included the previous turn's thinking tokens: 1,038 cases consistent with thinking being
  carried forward, 0 inconsistent.

Transcripts that went through a server-side refusal fallback are priced per attempt from `usage.iterations`:

- An attempt declined before any output isn't billed.
- An attempt declined mid-stream is billed as reported. The docs only confirm that its output is billed, so a
  warning says its input may be over-counted.

## claude-code-action output

`transcript` also accepts the `claude-execution-output.json` that claude-code-action saves: one JSON array of
Claude Code stream-json messages rather than JSONL. Its assistant `usage` blocks are mid-stream snapshots
(`stop_reason` is null and `output_tokens` is usually under 50 per message), so pricing them as recorded
understates output badly. The file ends with a `result` record holding the session totals, and output is
reconciled from it:

- **Input stays as recorded.** Uncached input, 5m/1h cache writes and cache reads match the session totals, so
  each request keeps them. `modelUsage` has no 5m/1h split, so it is not used to re-derive input.
- **Output is topped up per model.** A model's `modelUsage.outputTokens` minus the output summed over its
  requests is priced as one `reconciliation` row. Web searches and thinking tokens are topped up the same way.
- **Side calls are added.** A model that appears only in `modelUsage` (a Haiku call, say) is priced from its
  token counts as a `side-calls` row. Its cache writes are priced as 5m, since there is no split.
- **Cross-check.** The report shows Claude Code's own `total_cost_usd` next to the calculator's total, and warns
  that per-request output figures are snapshots. `--json` has both as `claude_code`, `warnings` and
  `reconciliation`. Claude Code's total is Claude API list price, so compare it with `--platform anthropic`.

The per-request rows, the most-expensive list and `--per-request` still show the snapshot output. On six real
runs the total was 7–25% low before reconciliation and equalled `total_cost_usd` after. Local session files
(`~/.claude/projects`) carry final usage and no `result` record, so they are priced as before.

## Not modeled

- The few uncached tokens (typically 2) after the last cache breakpoint of each real request
- The 20-block cache lookback window
- Per-workspace cache isolation
- Parallel requests. A cache entry is readable only once its writer starts streaming; overlapping requests
  get a warning.
- Code-execution container hours and Managed Agents runtime ($0.08/session-hour)
- Amazon Bedrock prices
- Sonnet 4.5 / Sonnet 4 first-party requests over 200K tokens made under the old 1M-context beta. That beta
  charged a premium the current pricing page no longer lists; the transcript report warns on such rows.

Transcript costs use the selected platform's list price. A Claude subscription doesn't bill per token.
