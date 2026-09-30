# prompt_cost

CLI that works out what Claude requests actually cost, including prompt caching, on the Claude API or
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
| `transcript [path\|session-id\|latest]` | A real Claude Code session. Prices each request's recorded `usage` block. | Exact tokens at the selected platform's list price |
| `estimate` | One request built from its parts: prompt, AGENTS.md/CLAUDE.md, tools, other inputs, output, timing | Exact tokens with `--tokenizer vertex/api`, otherwise estimated |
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
- **Page errata:** every Vertex cell was checked against the tool (575 cells, both tiers, all 7 endpoints).
  The only mismatches were stray, duplicated or mislabelled rows on Google's page; see the comment in
  `pricing.py`. Two judgment calls:
  - The long-context threshold is ≥ 200K. The footnote says ≥; the column header says >.
  - Long-context batch requests get 50% off the long-context rates. The page prints no batch rates for that
    tier.
- **Token counting** on Vertex is free per Google's docs, with a default quota of 2,000 requests/minute.

## What goes into the cost

- **Input by type:** uncached input at the base rate, 5m cache writes at 1.25x, 1h cache writes at 2x, and cache
  reads at 0.1x (0.05x on Opus 5.5, 0.025x on Fable/Mythos 5.1).
- **Output:** thinking tokens are billed as output. On models that keep prior-turn thinking blocks (Opus 4.5+,
  Sonnet 4.6+, Fable/Mythos), those thinking tokens are billed again as input on later turns.
- **Tools:** the tool definitions plus the hidden tool-use system prompt (286–804 tokens depending on the model
  and `tool_choice`), and the Anthropic-defined bash (+244/325) and text-editor (+700) tools.
- **Modifiers, stacked the way the docs describe:** fast mode base rates first, then cache multipliers, then
  `inference_geo=us` (1.1x) and Batch (0.5x). Web search costs $10 per 1,000 searches.
- **Timing, which decides what caching costs.** A cache entry lives 5m or 1h from the *start* of the request
  that wrote or last read it, so generation time counts against the TTL. Reading an entry refreshes it for free.
  If the gap outlives the TTL, the whole prefix is written again. Prefixes below the model's minimum cacheable
  length (512–4,096 tokens) never cache.

`estimate` and `session` also print the same traffic under other policies: no caching, 5m TTL, 1h TTL, and batch.

## Token counts

`--tokenizer auto` (the default) picks the first backend that's available:

1. `count_tokens` on the Claude API, if `ANTHROPIC_API_KEY` is set
2. `count_tokens` on Vertex, if `--vertex-project` or `ANTHROPIC_VERTEX_PROJECT_ID` is set (uses GCP ADC)
3. A character estimate otherwise: about 4 chars per token, x1.3 on the Claude 4.7+ tokenizer. The report
   labels this as ESTIMATED.

`count_tokens` is free. For tool definitions it also measures the hidden tool-use system prompt exactly.
Checked on Vertex: counts for separate segments add up to the combined count within 1 token.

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
