# Maintaining prices, billing rules, and model support

This guide is the operating procedure for an agent updating this calculator. Use it for a full
price-book refresh, a provider rate change, or a new model. Read the current code and fetch fresh
official documentation on every update; the examples and implementation details below describe
the repository as of 2026-09-30.

The calculator uses static USD list-price snapshots. It does not select historical prices from a
request timestamp or retrieve prices at runtime. Updating a rate changes the price used to
recalculate older usage. Preserve separately priced snapshot IDs, and disclose this behavior in
the update report. Historical date-based pricing would require a separate implementation.

## 1. Establish the scope and branch

Read applicable `AGENTS.md` instructions, inspect the worktree, and fetch the remote before editing:

```bash
git status --short --branch
git fetch origin
git log -5 --oneline
```

Create a fresh `codex/` branch from the agreed base. Normally that is `origin/main`; when pricing
work depends on an unmerged feature branch, use its latest remote commit and state the dependency.
Preserve existing local changes. Set up the environment with `uv sync` and record the baseline
results of `uv run pytest`, `uv run ruff check .`, and `uv run mypy`.

For a full refresh, audit every existing model and priced combination across `anthropic`, `vertex`,
`openai`, and `bedrock`, including unchanged rows. Also inspect newly published models. For a scoped
update, state the provider, models, routes, regions, and tiers being checked. Keep unaudited areas
explicit in the report.

Adding a model does not require changing `default_model()`. Change defaults only when requested.
Model retirement also needs a deliberate decision: retaining a known price can support old usage,
while current inference availability may have ended.

## 2. Collect official evidence before changing tables

Use the billing provider's own prices and its availability documentation. Start with these sources
and follow their current model-specific links:

| Platform | Price source | Additional evidence |
| --- | --- | --- |
| Claude API | [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing) | [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [refusals and fallback](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback), model IDs, tools, thinking, and vision documentation |
| Vertex AI | [Google Cloud Claude pricing](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing#anthropics-claude-models) | Google's endpoint availability and partner-model documentation; inspect every relevant endpoint and tier tab |
| OpenAI API | [Official OpenAI documentation: pricing](https://developers.openai.com/api/docs/pricing) | [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching), model pages, tier documentation, and the usage schema for each supported API |
| Amazon Bedrock | [AWS Bedrock pricing](https://aws.amazon.com/bedrock/pricing/) | [Model cards](https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html), [prompt caching](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html), and [Converse API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html) |

AWS's public price-page placeholders have also been resolved against these published USD files:

- [Bedrock foundation-model metered prices](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/bedrockfoundationmodels/USD/current/bedrockfoundationmodels.json)
- [Bedrock metered prices](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/bedrock/USD/current/bedrock.json)

These `current` URLs are mutable. Save the retrieval time, publication metadata when present, relevant
SKU dimensions, and a checksum of the downloaded file in your evidence. Inspect its unit, currency,
model, location, route, and inference tier before mapping a price. A rate per 1,000 tokens must be
multiplied by 1,000 to obtain USD per million tokens. Page tabs, footnotes, and model cards may expose
dimensions missing from a search snippet or rendered price page.

Fetch the actual pages. Search results, another provider's prices, model-family similarity, and an
agent's memory are insufficient evidence. If HTML appears stale or omits a table, check the official
Markdown representation or structured pricing data where available. Compare conflicting sources,
record their dates and scope, and leave unresolved combinations unpriced. Document any retained
repository assumptions and the warnings that expose them.

### Create an audit record

For a full refresh, save a Markdown record such as `docs/pricing-audits/YYYY-MM-DD.md`. For a small
change, the same information can fit in the commit description and source comments. Avoid committing
large copies of vendor pages; record relevant facts and links. Use this template:

```markdown
# Pricing audit: YYYY-MM-DD

- Base commit:
- Checked at (UTC):
- Scope checked:
- Scope not checked:
- Source publication/effective dates and promotional expiry dates:
- Saved source checksums or structured-data identifiers:

| Platform | Exact model ID | Route / endpoint | Source region | Tier | Context band | Uncached input | Cache read | Generic write | 5m write | 1h write | Output | Unit | Evidence URL / section / SKU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Capabilities and billing semantics

Record cache minimum, TTLs, simulation support, context threshold/comparison,
whole-request versus marginal pricing, modifier order, ID aliases, usage schema,
reasoning/thinking treatment, tool overhead, and availability restrictions.
Distinguish a published zero, unsupported capability, and unknown price.

## Changes and unresolved questions

Record old -> new values, added/retired models, source disagreements, assumptions,
and combinations intentionally rejected. List unchanged rows that were rechecked.

## Validation

Record independent expected costs, boundary/negative cases, commands and results.
```

The `*_PRICING_AS_OF` constants are dates of verification of the represented snapshot. Advance a
provider-wide date after auditing its full represented scope. For a partial update, keep that
aggregate date unchanged and record the changed rows' verification dates and checked scope in the
audit and source comments. If reports need mixed per-row dates, implement and test that support.
Track effective dates separately; do not apply an announced future rate before its effective date.
Record temporary promotions and their expiry without guessing a replacement rate. Schedule no
future refresh unless requested.

## 3. Map evidence to the implementation

Most price data lives in [`prompt_cost/pricing.py`](../prompt_cost/pricing.py), but billing behavior
also depends on the following paths:

| Change | Primary implementation | Follow-through |
| --- | --- | --- |
| Claude base/Fast prices and capabilities | `ModelPrice`, Claude entries in `MODELS` | `sim.price_usage()`, `Settings.validate()`, token/tool estimates, transcript and usage billing |
| Claude shared modifiers and ancillary fees | `CACHE_WRITE_MULT`, `BATCH_MULT`, `US_GEO_MULT`, `WEB_SEARCH_USD` | Arithmetic, what-if comparisons, reports, README; some runtime-fee constants are currently unused |
| Vertex prices and endpoint rules | `VERTEX_ENDPOINT_MULT`, `VERTEX_AVAILABILITY`, `VERTEX_LONG_CONTEXT`, `VERTEX_LONG_CONTEXT_THRESHOLD`, `VERTEX_BATCH_OVERRIDES`, `VERTEX_WEB_SEARCH_MODELS` | `sim.price_usage()`, `platform_problems()`, warnings and model listing |
| OpenAI prices | `_OPENAI_STANDARD`, `_OPENAI_BATCH`, `_OPENAI_FAST`, and their `_LONG` tables | Generated `OPENAI_MODELS`, `provider_rates()`, `cache_policy()`, usage and simulation |
| Bedrock prices and availability | `_BEDROCK_CLAUDE_GLOBAL`, `_BEDROCK_CLAUDE_GEO`, `_BEDROCK_OPENAI`, `_BEDROCK_OSS`, `BEDROCK_AVAILABILITY`, `BEDROCK_REGIONS`, `BEDROCK_ENDPOINTS`, Batch/long-context sets | `provider_rates()`, `cache_policy()`, profile routing, usage and CLI |
| Model spellings and defaults | `_ALIASES`, `resolve_model()`, `model_endpoint()`, `default_model()`, `platform_models()` | `scenario.py`, `usage.py`, `transcript.py`, CLI defaults and examples |
| Cache behavior and new TTLs | `CachePolicy`, `cache_policy()`, `TTL_SECONDS`, `CACHE_WRITE_MULT` | `sim.py`, scenario loading, CLI argument choices, usage write counters, reports and what-if alternatives |
| Tokenization, images, tool overhead, retained thinking | `ModelPrice` metadata, [`tokens.py`](../prompt_cost/tokens.py), [`scenario.py`](../prompt_cost/scenario.py), [`sim.py`](../prompt_cost/sim.py) | Estimated-token provenance, identity/cache invalidation, provider-specific restrictions |
| Recorded counters, tier metadata, or refusal billing | [`usage.py`](../prompt_cost/usage.py), [`transcript.py`](../prompt_cost/transcript.py), `ANTHROPIC_BILLED_REFUSAL_CATEGORIES` | Deduplication, per-attempt costs, completeness, reconciliation and warnings |
| Output contracts and source dates | [`cli.py`](../prompt_cost/cli.py), [`report.py`](../prompt_cost/report.py), `pricing_source()` | Text/JSON reports, [`README.md`](../README.md), [`examples/`](../examples/) |

`provider_rates()` resolves OpenAI and Bedrock prices. Anthropic and Vertex arithmetic is handled
separately by `sim.price_usage()`. Validate both paths when shared metadata or modifiers change.
`models` prints short-context rates; it cannot establish long-context correctness.

### Claude API and Vertex AI

For a new Claude model, add an explicit `ModelPrice` entry and audit every relevant field:

- `input`, `output`, `cache_read_mult`, `fast_input`, and `fast_output`.
- `geo_supported`, `min_cacheable`, `new_tokenizer`, and `keeps_prior_thinking`.
- `long_context_threshold`, `long_input`, and `long_output` for a first-party prompt-length tier
  (Claude Haiku 5.5 over 100K input tokens); the threshold is strict and counts every input category.
- `tool_prompt_auto`, `tool_prompt_any`, `bash_tool_tokens`, `provider`, and `notes`.

Several dataclass defaults enable behavior. Copying an entry or accepting defaults without evidence
can introduce incorrect cache thresholds, residency support, image resizing, or thinking retention.
Unknown tool overhead needs an explicit assumption and estimate provenance. If the new model cannot
be represented safely, extend validation or disable the unsupported estimation path.

The Claude path derives cache writes and reads from input prices and shared multipliers. A new
exception may need a per-model field or explicit rate representation. Updating a shared multiplier
affects every model using it; check the full affected catalog. `ModelPrice.cache_write()` uses
`CACHE_WRITE_MULT`, while current CLI/report/billing paths compute Claude and Vertex writes through
literal `1.25` and `2.0` factors in `sim.price_usage()`. Updating only `CACHE_WRITE_MULT` therefore
leaves displayed and billed rates unchanged. Update both paths or consolidate the factors, then
verify model-helper, displayed, and charged rates agree.

Claude web-search fees are separate from token charges and do not receive token discounts or
residency/Fast multipliers. Preserve that distinction when updating ancillary fees.

Vertex currently derives most rates from Claude prices and endpoint multipliers, with explicit
long-context and Batch exceptions. Confirm every resulting cell against Google's table when either
the shared Claude rates or Google's prices change. If the tables diverge further, add a provider
override or independent table. Preserve published exceptions and documented page errata until new
evidence resolves them.

Vertex validation currently warns and still prices some unavailable endpoints and unsupported web
search combinations. Bedrock validation rejects unaudited route/region combinations. Preserve these
existing contracts unless changing them is part of the update, and test any changed warning/error
behavior.

### OpenAI API

Add the canonical model to `_OPENAI_STANDARD`; `OPENAI_MODELS` is generated from that table. Add
entries to each other tier/context table only where published. The table helper takes arguments in
the order **input, cached input, cache write, output**, while `ProviderRates` fields start **input,
output, cache read, cache write**. Check the order when transcribing cells.

Keep explicit tier cells, including provider rounding. A universal Batch or Fast multiplier cannot
represent every existing model. A tier without a verified table entry must remain an error.

Long-context selection currently requires membership in `_OPENAI_STANDARD_LONG`, even for Batch
or Fast requests. Adding only a Batch/Fast long row leaves it unused; without a Standard long row,
the resolver keeps short-context rates above the threshold. Check coherence among all long tables
and the eligibility rule for every addition. Extend that rule if a provider publishes different
context thresholds or tier-specific eligibility.

For the optional cache fields in `ProviderRates`, `None` means the dimension is unavailable in the
audited price book. Audit evidence must distinguish an unsupported capability from an
unknown/unpublished rate. Both must remain `None` through scaling and reject positive usage in
that category. The `input` and `output` fields require numeric rates; when either is unverified,
omit or explicitly reject the affected model/tier/route instead of inserting `None`. A numeric
zero means a published free rate. An unknown rate must not become zero or a guessed family rate.
Claude/Vertex derived cache rates also need explicit validation or a representation change when
a billing dimension is unavailable.

`cache_policy()` currently infers modern OpenAI cache simulation from a non-`None` standard write
rate, uses a 1,024-token minimum and a 30-minute TTL, and has Bedrock exceptions. Review this coupling
for each future model. Published cached-input rates alone do not establish simulated cache behavior.
A model can support recorded cache-read pricing while estimates remain uncached.

### Amazon Bedrock

Add the model identity to `MODELS` through the appropriate Claude/OpenAI construction, then add
AWS rate data and exact route/source-region availability. Current audited routes are `global`,
`us`, and `regional`; regions are `us-east-1`, `us-east-2`, and `us-west-2`. New routes or regions need
their own price and availability audit before widening those sets.

Claude rows contain **input, output, 5m write, 1h write, read**. Global and geographic rows are
independent. Regional Claude requests currently reuse the geographic row only for explicitly
allowed models/regions. Check that reuse for any addition.

Closed OpenAI models currently reuse the OpenAI Standard/long-context tables with a route
multiplier, based on the audited AWS cards. A first-party OpenAI price change therefore also changes
those Bedrock results. Recheck AWS before retaining that relationship; introduce independent AWS
rates if it no longer holds. The resolver currently indexes a long-context row for every model in
`_BEDROCK_OPENAI` above 272,000 input tokens. Adding a model without such a row requires handling
that case explicitly, including a test that prevents an accidental `KeyError`.

Open-weight OSS identities and rates exist in both the `OPENAI_MODELS` construction and
`_BEDROCK_OSS`. Keep them consistent. Their presence in `MODELS` does not make them available on
the OpenAI API. Batch/Priority support, prompt caching, and context restrictions require separate
verification; current Bedrock Batch rates disable cache categories.

Keep route extraction ahead of ID normalization. `us.` and `global.` profile IDs retain their
route; bare `anthropic.` and `openai.` IDs imply `regional`. Unsupported profile prefixes must remain
visible to validation. An explicit conflicting route/platform is an error. Do not strip an
unaudited route and then price it as the default route.

### Model identifiers and evolving billing features

Test canonical IDs, published dated snapshots, Vertex `@` versions, AWS profile/provider prefixes
and version suffixes, and supported Claude Code suffixes. `resolve_model()` checks exact IDs before
stripping dates so separately priced snapshots retain their own rates. Add aliases only for
documented equivalent identities; keep unknown models unpriced.

A new service tier, TTL, modality, or billed tool may require a schema change. The current settings
use `batch`/`fast` booleans and a fixed set of cache-write counters. Extending a price table alone
cannot establish how to select or normalize a new dimension. Update settings, input validation,
parsers, arithmetic, reports, and tests together. Runtime/container fees, provisioned throughput,
commitments, discounts, and audio/video/image-generation pricing are outside current report scope;
unused fee constants do not mean those charges are calculated. Parsers do not generally reject
every unknown JSON field. When a provider introduces a billable field, audit whether it would be
silently ignored. Implement its accounting, reject affected inputs, or mark the report's unsupported
coverage as estimated/incomplete with a warning according to that command's contract.

## 4. Preserve token-accounting and completeness contracts

Normalize recorded usage into disjoint billable categories before multiplying by rates:

| Recorded schema | Input accounting |
| --- | --- |
| OpenAI Responses / Chat Completions, including Bedrock OpenAI Responses | Input total includes cache reads/writes; subtract those subsets once to find uncached input |
| Anthropic Messages | `input_tokens` excludes cache reads/writes; add those categories to obtain total input |
| Bedrock Converse | `inputTokens` excludes cache reads/writes under the currently supported schemas |

Reasoning tokens are a subset of recorded output, so adding them again overcharges. In simulated
conversations, visible output and retained thinking need the model/provider's own replay rules.
Long-context eligibility uses the full input, including cache categories. Apply full-request or
marginal rates according to the provider's documented rule.

Preserve these behaviors when models, schemas, or billing rules change:

- Authoritative `usage.iterations` entries are priced once per attempt/model. Top-level duplicate
  totals and cumulative streaming snapshots are not additional usage.
- Zero-output refusals require category evidence; an output count of zero alone does not prove an
  attempt is free. Audit the documented billing categories and parser decisions together.
- Preserve request-wide geography and service-tier metadata across iterations. An earlier
  fast-capable fallback model requires its own speed evidence; returned serving-model speed does
  not establish that earlier rate. The `usage` command rejects conflicting metadata and selected
  flags. Audit transcript validation separately before assuming the same guarantee.
- Missing cache counters/TTL details retain assumptions, warnings, and the applicable estimated
  status. Unknown billable transcript attempts retain incomplete coverage.
- Claude Code result reconciliation adds only missing output/side-call usage per model and avoids
  adding input twice. No-cache comparisons retain each attempt's model and modifiers.
- Text and JSON retain source/date, pricing scope, token provenance, warnings, and completeness.
  `usage` can exit successfully with an estimated report; incomplete `transcript` reports exit `2`.

Reports can cover all known usage and still carry a documented pricing assumption. Preserve the
distinction between coverage and assumptions, and test each command's existing status contract.

There is a current validation gap: transcript extraction can combine recorded `speed: fast` and
`service_tier: batch` for Claude without marking coverage incomplete or warning, although this
combination is rejected by `Settings.validate()` and the `usage` command. A pricing update must
check the transcript path explicitly and address affected unsupported combinations; passing the
simulation or recorded-usage checks does not establish transcript validation parity.

## 5. Validate independently

Write expected values from the audit evidence before editing tests. Compute costs independently:

```text
token_cost = (uncached * input_rate
            + cache_read * read_rate
            + generic_write * generic_write_rate
            + write_5m * write_5m_rate
            + write_1h * write_1h_rate
            + output * output_rate) / 1_000_000
```

Use only the categories supported by that provider/tier. Select the correct context band and
modifiers first; add separately billed tool fees only where implemented. Compare each component
and the total. Expected results must be literal source-backed values or independently derived
arithmetic, rather than a second call to the production price resolver.

### Tests to extend for the affected behavior

| Coverage | Test files |
| --- | --- |
| Base prices, provider tiers, aliases, availability, cache policy | [`test_provider_pricing.py`](../tests/test_provider_pricing.py), [`test_prompt_cost.py`](../tests/test_prompt_cost.py) |
| Recorded usage, counters, TTLs, tier/geo metadata, iterations and refusals | [`test_provider_usage.py`](../tests/test_provider_usage.py), [`test_transcript_regressions.py`](../tests/test_transcript_regressions.py) |
| Cache timing, modifier arithmetic, history and what-if comparisons | [`test_sim_regressions.py`](../tests/test_sim_regressions.py), [`test_prompt_cost.py`](../tests/test_prompt_cost.py) |
| Token estimates, tools, images and provenance | [`test_provider_tokens.py`](../tests/test_provider_tokens.py), [`test_token_regressions.py`](../tests/test_token_regressions.py) |
| CLI selection, complete/estimated/incomplete reports and JSON | [`test_provider_integration.py`](../tests/test_provider_integration.py), [`test_cli_regressions.py`](../tests/test_cli_regressions.py) |

For each changed rule, cover its valid combinations and representative rejected combinations.
For each added model, verify platform listing, ID resolution, supported rates and capabilities,
and a recorded-usage cost through the CLI. If simulation is supported, also verify a cold write,
warm read, and expiry with known token counts. Include these boundaries where relevant:

- Context threshold minus one, exactly at the threshold, and plus one, including a threshold
  crossed primarily by cache tokens. Current OpenAI long rates use `> 272_000`; Vertex uses
  `>= 200_000`; Bedrock's unaudited legacy long-context rejection uses `> 200_000`.
- Minimum cacheable prefix minus one, at minimum, and plus one; TTL equality/expiry and time spent
  generating a response. Verify the documented semantics before changing timing behavior.
- Each supported tier and route; unavailable tiers, unaudited regions, contradictory profile IDs,
  and nonzero cache usage where rates are `None`.
- Malformed/negative/fractional counters, optional null fields, alias conflicts, reasoning subsets,
  and cache categories that must not be charged twice.

Use fixtures or mocks for provider schemas. No paid inference request is required to update this
price book. For deterministic estimation checks, choose `--tokenizer estimate` or measured
`{tokens: N}` scenario inputs.

### Run checks and exercise the CLI

Run the affected tests while editing, then the full checks:

```bash
uv run pytest
uv run ruff check .
uv run mypy
git diff --check
```

These commands exercise the existing fixture/model selection paths. Update or extend the examples
for the models and rates changed in your task:

```bash
uv run prompt-cost models --platform anthropic
uv run prompt-cost models --platform vertex --endpoint global
uv run prompt-cost models --platform openai
uv run prompt-cost models --platform bedrock --endpoint global --region us-east-1
uv run prompt-cost models --platform bedrock --endpoint us --region us-east-1
uv run prompt-cost models --platform bedrock --endpoint regional --region us-east-1
uv run prompt-cost usage examples/openai_usage.json --platform openai --json
uv run prompt-cost usage examples/bedrock_oss_usage.json --platform bedrock \
  --endpoint regional --region us-east-1 --json
uv run prompt-cost session examples/openai_session.yaml --tokenizer estimate --json
```

For a full refresh, exercise `models` across all Vertex endpoints in `VERTEX_ENDPOINT_MULT` and
all Bedrock route/region combinations in the audited sets. Check that listing and rate resolution
agree; listing a model alone does not establish every service tier is supported.

Inspect text and JSON for updated prices/dates, selected platform/model/route, category totals,
warnings, and status. Avoid a broad rewrite of failing expectations. Explain each changed cost
with its source; distinguish existing failures from regressions.

## 6. Document, commit, and push

Update source URLs, verification dates, comments, README scope/limitations, and examples together.
Keep example model IDs and route flags consistent. If a schema or behavior changes, update this
guide's implementation map and invariants as well.

Check date selection in every output path when provider snapshots diverge. At the time this guide
was written, recorded-usage rows in `price_recorded_usage()` use Anthropic's `PRICING_AS_OF`, while
`report._source()` selects the platform's date. Identical current dates conceal that discrepancy.
A future provider-only refresh must correct and test the row's provider-date selection rather than
stamp an unrelated provider as freshly audited.

Review the final diff and record the validation results, unresolved source questions, and affected
old-usage recalculations. Commit a focused change and push the branch. Do not open a pull request
unless the user explicitly asks. A finished update must provide:

- The branch and commit, changed providers/models, and audited scope.
- Source-backed old/new prices and any capability or billing-rule changes.
- Passing checks and independent cost/boundary examples.
- Explicit unsupported combinations and retained assumptions.

## Reusable agent request

Replace the scope and base placeholders before using this request:

```text
Read AGENTS.md and docs/pricing-maintenance.md. On a new codex/ branch based on
<base branch>, audit <all four providers / named provider-model-route scope>
against fresh official price, model, cache, tier, and usage documentation.

Inventory every existing price/capability in that scope and newly published
models. Record source URLs, retrieval/publication/effective dates, units,
route/region/tier/context dimensions, unchanged rows checked, disagreements,
and excluded scope in a Markdown audit record.

Update verified rates, availability, identifiers, cache policies, token/tool
metadata, billing normalization, source dates, docs and examples as needed.
Preserve unsupported-category errors, per-attempt billing, provenance and
completeness. Keep unknown rates unpriced. Check shared rate dependencies
between Claude/Vertex and OpenAI/Bedrock. Keep existing defaults unless asked.

Add independent source-backed expected costs, boundary tests and negative
cases for changed behavior. Run the affected tests, the full pytest suite,
ruff, mypy, and relevant text/JSON CLI commands without paid inference.
Review the diff, commit and push. Report sources, scope, changes, validation
and unresolved assumptions. Do not open a PR unless explicitly requested.
```
