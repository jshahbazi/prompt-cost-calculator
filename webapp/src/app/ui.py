"""Static page and agent guide served by the Worker."""

INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM Prompt Cost</title>
<style>
  :root { color-scheme: light dark; --line:#8883; --accent:#3b6ef5; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 ui-sans-serif, system-ui, -apple-system, sans-serif; }
  header { padding:28px 20px 0; max-width:980px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:26px; letter-spacing:-.02em; }
  header p { margin:0; opacity:.75; max-width:70ch; }
  main { max-width:980px; margin:0 auto; padding:18px 20px 60px; }
  nav { display:flex; gap:6px; margin:22px 0 14px; flex-wrap:wrap; }
  nav button { font:inherit; padding:7px 14px; border:1px solid var(--line); background:transparent;
    color:inherit; border-radius:8px; cursor:pointer; }
  nav button[aria-selected=true] { background:var(--accent); border-color:var(--accent); color:#fff; }
  section { display:none; }
  section.active { display:block; }
  .card { border:1px solid var(--line); border-radius:12px; padding:16px; margin-bottom:14px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px 12px; }
  label { display:block; font-size:12px; font-weight:600; text-transform:uppercase;
    letter-spacing:.04em; opacity:.65; margin-bottom:4px; }
  input, select, textarea { width:100%; font:inherit; padding:7px 9px; border:1px solid var(--line);
    border-radius:8px; background:transparent; color:inherit; }
  textarea { min-height:90px; resize:vertical; }
  .wide { grid-column:1/-1; }
  .row { display:flex; gap:14px; align-items:center; flex-wrap:wrap; margin-top:12px; }
  .row label { display:flex; align-items:center; gap:6px; margin:0; text-transform:none;
    font-size:14px; font-weight:400; letter-spacing:0; opacity:1; }
  .row input[type=checkbox] { width:auto; }
  button.go { font:inherit; font-weight:600; padding:9px 20px; border:0; border-radius:8px;
    background:var(--accent); color:#fff; cursor:pointer; }
  pre { background:#8881; border:1px solid var(--line); border-radius:10px; padding:12px;
    overflow:auto; max-height:460px; font-size:12.5px; }
  details { margin-top:12px; }
  summary { cursor:pointer; font-weight:600; opacity:.8; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:right; padding:6px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }
  th:first-child, td:first-child { text-align:left; }
  th[scope=row] { font-weight:500; }
  caption { text-align:left; margin-bottom:8px; }
  .scroll { overflow:auto; }
  footer { max-width:980px; margin:0 auto; padding:0 20px 40px; font-size:13px; opacity:.7; }
  code { font-size:.95em; }
  .hint { font-size:12.5px; opacity:.65; margin-top:6px; }
  #c-prompt { min-height:220px; }
  #compare-status { margin:0 0 14px; }
  #compare-status:empty { margin:0; }
  #compare-table small { display:block; opacity:.75; }
  #compare-table .total-cost { font-weight:700; }
  #compare-table .unavailable { text-align:left; white-space:normal; min-width:160px; }
</style>
</head>
<body>
<header>
  <h1>LLM Prompt Cost</h1>
  <p>Price a prompt, recorded usage, or a timed session across Claude, OpenAI, Gemini, Grok,
     SubQ, Vertex AI and Bedrock. Prompt caching is included.</p>
</header>
<main>
  <nav role="tablist">
    <button role="tab" aria-selected="true" data-tab="estimate">Estimate</button>
    <button role="tab" aria-selected="false" aria-controls="compare" data-tab="compare" id="compare-tab">Compare</button>
    <button role="tab" aria-selected="false" data-tab="usage">Recorded usage</button>
    <button role="tab" aria-selected="false" data-tab="models">Price table</button>
  </nav>

  <section id="estimate" class="active">
    <form class="card" id="estimate-form">
      <div class="grid">
        <div><label for="e-platform">Platform</label>
          <select id="e-platform"><option>anthropic</option><option>vertex</option>
          <option>openai</option><option>bedrock</option><option value="gemini">Gemini API</option>
          <option value="xai">xAI (Grok)</option><option value="subq">SubQ</option></select></div>
        <div><label for="e-model">Model</label><select id="e-model"></select></div>
        <div><label for="e-endpoint">Endpoint / route</label>
          <input id="e-endpoint" placeholder="global" value="global"></div>
        <div><label for="e-region">Bedrock region</label>
          <input id="e-region" placeholder="us-east-1" value="us-east-1"></div>
        <div class="wide"><label for="e-prompt">Prompt</label>
          <textarea id="e-prompt" placeholder="Paste the user prompt, or use {&quot;tokens&quot;: 1200} for a known count." required></textarea></div>
        <div><label for="e-output-tokens">Output tokens</label>
          <input id="e-output-tokens" type="number" min="0" value="500"></div>
        <div><label for="e-thinking">Thinking tokens</label>
          <input id="e-thinking" type="number" min="0" value="0"></div>
        <div><label for="e-duration">Duration</label><input id="e-duration" placeholder="45s"></div>
        <div><label for="e-gap">Prior gap</label><input id="e-gap" placeholder="7m"></div>
        <div><label for="e-caching">Caching</label>
          <select id="e-caching"><option value="">auto</option><option>none</option>
          <option>system</option><option>tail</option></select></div>
        <div><label for="e-ttl">Cache TTL</label>
          <select id="e-ttl"><option value="">default</option><option>5m</option>
          <option>30m</option><option>1h</option></select></div>
        <div><label for="e-searches">Web searches</label>
          <input id="e-searches" type="number" min="0" value="0"></div>
      </div>
      <div class="row">
        <label><input type="checkbox" id="e-batch"> Batch rates</label>
        <label><input type="checkbox" id="e-fast"> Fast mode</label>
        <button class="go" type="submit">Calculate</button>
      </div>
      <details>
        <summary>More input</summary>
        <div class="grid" style="margin-top:10px">
          <div class="wide"><label for="e-system">System prompt</label>
            <textarea id="e-system"></textarea></div>
          <div class="wide"><label for="e-claude-md">AGENTS.md / CLAUDE.md</label>
            <textarea id="e-claude-md"></textarea></div>
          <div class="wide"><label for="e-tools">Tool definitions (JSON)</label>
            <textarea id="e-tools" placeholder='[{&quot;name&quot;: &quot;get_weather&quot;, ...}]'></textarea></div>
        </div>
      </details>
      <div class="hint">Text inputs are literal text. Use <code>{tokens: N}</code> when you already know a count.</div>
    </form>
    <pre id="estimate-out" hidden></pre>
  </section>

  <section id="compare" role="tabpanel" aria-labelledby="compare-tab">
    <form class="card" id="compare-form">
      <div class="grid">
        <div><label for="c-input-mode">Input method</label>
          <select id="c-input-mode"><option value="text">Paste prompt</option>
            <option value="tokens">Known token count</option></select></div>
        <div><label for="c-output-tokens">Output tokens</label>
          <input id="c-output-tokens" type="number" min="0" step="1" value="500" required></div>
        <div class="wide" id="c-prompt-field"><label for="c-prompt">Prompt</label>
          <textarea id="c-prompt" placeholder="Paste the prompt you want to compare."
            aria-describedby="c-prompt-note" required></textarea>
          <div class="hint" id="c-prompt-note">Your prompt stays in the browser. Only its character count is sent.</div>
        </div>
        <div class="wide" id="c-input-tokens-field" hidden><label for="c-input-tokens">Input tokens</label>
          <input id="c-input-tokens" type="number" min="1" step="1" disabled></div>
      </div>
      <div class="row">
        <button class="go" id="c-submit" type="submit">Compare costs</button>
        <label><input type="checkbox" id="c-cache" aria-describedby="c-cache-note"> Assume a cache hit</label>
      </div>
      <p class="hint" id="c-cache-note">A cache hit assumes the identical full prompt is already cached. Cache writes and storage are billed separately where applicable.</p>
    </form>
    <p id="compare-status" role="status" aria-live="polite"></p>
    <div class="card scroll" id="compare-results" hidden>
      <table id="compare-table">
        <caption id="compare-caption">Cost per request (USD)</caption>
        <thead><tr><th scope="col">Provider and model</th><th scope="col">Input tokens</th>
          <th scope="col" id="c-input-heading">Input cost</th><th scope="col">Output cost</th>
          <th scope="col">Total</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section id="usage">
    <form class="card" id="usage-form">
      <div class="grid">
        <div><label for="u-platform">Platform</label>
          <select id="u-platform"><option>anthropic</option><option>openai</option>
          <option>bedrock</option><option value="gemini">Gemini API</option>
          <option value="xai">xAI (Grok)</option><option value="subq">SubQ</option></select></div>
        <div><label for="u-model">Model (fallback)</label><input id="u-model"></div>
        <div><label for="u-ttl">Cache TTL</label>
          <select id="u-ttl"><option value="">unsplit</option><option>5m</option>
          <option>30m</option><option>1h</option></select></div>
        <div class="wide"><label for="u-json">Response / usage JSON (or JSONL)</label>
          <textarea id="u-json" style="min-height:160px" placeholder='{&quot;model&quot;:&quot;claude-sonnet-4-6&quot;,&quot;usage&quot;:{&quot;input_tokens&quot;:1200,&quot;output_tokens&quot;:350}}'></textarea></div>
      </div>
      <div class="row"><button class="go" type="submit">Price usage</button></div>
    </form>
    <pre id="usage-out" hidden></pre>
  </section>

  <section id="models">
    <form class="card" id="models-form">
      <div class="grid">
        <div><label for="m-platform">Platform</label>
          <select id="m-platform"><option>anthropic</option><option>vertex</option>
          <option>openai</option><option>bedrock</option><option value="gemini">Gemini API</option>
          <option value="xai">xAI (Grok)</option><option value="subq">SubQ</option></select></div>
        <div><label for="m-endpoint">Endpoint / route</label><input id="m-endpoint" value="global"></div>
        <div><label for="m-region">Bedrock region</label><input id="m-region" value="us-east-1"></div>
      </div>
      <div class="row"><button class="go" type="submit">Show prices</button></div>
    </form>
    <div class="card scroll"><table id="models-table">
      <caption>Standard list rates per 1 million tokens. Total input, including cached tokens,
        selects the rates for the entire request.</caption>
      <thead><tr><th scope="col">Model</th><th scope="col">Input tokens per request</th>
        <th scope="col">Input</th><th scope="col">Cache read</th><th scope="col">Output</th>
        <th scope="col">Cache write</th><th scope="col">1h cache write</th>
        <th scope="col">Min. cache tokens</th></tr></thead><tbody></tbody></table>
      <p class="hint" id="gemini-storage" hidden>Gemini explicit cache storage costs $4.50 per 1 million token-hours separately.</p>
    </div>
  </section>
</main>
<footer>
  JSON API for agents: <code>POST /api/estimate</code>, <code>POST /api/compare</code>, <code>POST /api/usage</code>,
  <code>POST /api/session</code>, <code>GET /api/models</code>.
  Docs: <a href="/llms.txt">llms.txt</a> &middot; <a href="/openapi.json">OpenAPI</a> &middot;
  <a href="/api">service descriptor</a>. Prices are USD per million tokens.
</footer>
<script>
const $ = (id) => document.getElementById(id);
const json = (data) => JSON.stringify(data, null, 2);
const tokenCount = new Intl.NumberFormat('en-US');
const unitPrice = new Intl.NumberFormat('en-US', {
  style: 'currency', currency: 'USD', maximumFractionDigits: 8,
});

document.querySelectorAll('nav button').forEach((button) => {
  button.addEventListener('click', () => {
    document.querySelectorAll('nav button').forEach((b) => b.setAttribute('aria-selected', String(b === button)));
    document.querySelectorAll('main section').forEach((s) => s.classList.toggle('active', s.id === button.dataset.tab));
    if (button.dataset.tab === 'models') loadTable();
  });
});

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  return response.json();
}

function show(id, data) {
  const out = $(id);
  out.hidden = false;
  out.textContent = json(data);
}

function num(id) {
  const value = $(id).value.trim();
  return value === '' ? undefined : Number(value);
}

async function loadModels(select, platform) {
  const data = await api('/api/models?platform=' + encodeURIComponent(platform));
  select.innerHTML = '';
  (data.models || []).forEach((model) => {
    const option = document.createElement('option');
    option.value = model.model;
    option.textContent = model.model;
    select.appendChild(option);
  });
}

async function loadTable() {
  const params = new URLSearchParams({ platform: $('m-platform').value,
    endpoint: $('m-endpoint').value || 'global', region: $('m-region').value || 'us-east-1' });
  const data = await api('/api/models?' + params);
  const body = $('models-table').querySelector('tbody');
  body.replaceChildren();
  $('gemini-storage').hidden = data.platform !== 'gemini';
  if (data.error) {
    const cell = body.insertRow().insertCell();
    cell.colSpan = 8;
    cell.textContent = data.error.message;
    return;
  }
  data.models.forEach((model) => {
    const long = model.long_context;
    if (long) {
      const threshold = tokenCount.format(long.threshold_tokens);
      addRateRow(body, model, `${long.inclusive ? '<' : '≤'} ${threshold}`, model);
      addRateRow(body, model, `${long.inclusive ? '≥' : '>'} ${threshold}`, long);
    } else {
      addRateRow(body, model, data.platform === 'subq' ? 'Flat rate' : '—', model);
    }
  });
}

function addRateRow(body, model, inputBand, rates) {
  const row = body.insertRow();
  const heading = document.createElement('th');
  heading.scope = 'row';
  heading.textContent = model.model;
  row.appendChild(heading);
  row.insertCell().textContent = inputBand;
  [rates.input, rates.cache_read, rates.output, rates.cache_write_5m, rates.cache_write_1h]
    .forEach((value) => { row.insertCell().textContent = value == null ? '—' : unitPrice.format(value); });
  row.insertCell().textContent = model.min_cacheable ? tokenCount.format(model.min_cacheable) : '—';
}

let comparison = null;

function renderComparison() {
  if (!comparison) return;
  const cached = $('c-cache').checked;
  const costKey = cached ? 'cached_cost' : 'uncached_cost';
  const rows = [...comparison.rows].sort((a, b) =>
    (a[costKey]?.total ?? Infinity) - (b[costKey]?.total ?? Infinity)
  );
  const body = $('compare-table').querySelector('tbody');
  body.replaceChildren();
  $('c-input-heading').textContent = cached ? 'Cache read cost' : 'Input cost';
  $('compare-caption').textContent =
    `${cached ? 'Warm cache' : 'Uncached input'} · Cost per request (USD)`;

  for (const model of rows) {
    const row = body.insertRow();
    const heading = document.createElement('th');
    heading.scope = 'row';
    heading.textContent = model.name;
    const details = document.createElement('small');
    details.textContent = [model.platform_name, model.long_context && 'Long-context tier']
      .filter(Boolean).join(' · ');
    heading.appendChild(details);
    row.appendChild(heading);
    row.insertCell().textContent = tokenCount.format(model.input_tokens);
    const cost = model[costKey];
    if (!cost) {
      const note = row.insertCell();
      note.colSpan = 3;
      note.className = 'unavailable';
      note.textContent = model.unavailable_reason || model.cache_unavailable_reason || 'Unavailable';
      continue;
    }
    row.insertCell().textContent = unitPrice.format(cost.input + cost.cache_read);
    row.insertCell().textContent = unitPrice.format(cost.output);
    const total = row.insertCell();
    total.className = 'total-cost';
    total.textContent = unitPrice.format(cost.total);
  }
  const counts = comparison.input_is_estimated
    ? 'Input token counts are estimated per model.'
    : 'Every model uses the supplied input token count.';
  const available = rows.filter((row) => row[costKey]).length;
  $('compare-status').textContent = `${available} of ${rows.length} estimates available. ${counts}`;
  $('compare-results').hidden = false;
}

$('c-input-mode').addEventListener('change', () => {
  const useCount = $('c-input-mode').value === 'tokens';
  $('c-prompt-field').hidden = useCount;
  $('c-prompt').disabled = useCount;
  $('c-prompt').required = !useCount;
  $('c-input-tokens-field').hidden = !useCount;
  $('c-input-tokens').disabled = !useCount;
  $('c-input-tokens').required = useCount;
});

$('c-cache').addEventListener('change', renderComparison);

$('compare-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = $('c-submit');
  if (button.disabled) return;
  const status = $('compare-status');
  comparison = null;
  $('compare-results').hidden = true;
  let prompt;
  if ($('c-input-mode').value === 'tokens') {
    const tokens = num('c-input-tokens');
    if (!Number.isSafeInteger(tokens) || tokens < 1) {
      status.textContent = 'Enter a positive whole number of input tokens.';
      return;
    }
    prompt = { tokens };
  } else {
    const text = $('c-prompt').value;
    if (!text.trim()) {
      status.textContent = 'Paste a prompt to compare.';
      return;
    }
    let characters = 0;
    for (const character of text) characters++;
    prompt = { characters };
  }
  status.textContent = 'Comparing costs…';
  button.disabled = true;
  try {
    const data = await api('/api/compare', { prompt, output_tokens: num('c-output-tokens') });
    if (!data.ok) {
      status.textContent = data.error?.message || 'Could not compare costs.';
      return;
    }
    comparison = data;
    renderComparison();
  } catch {
    status.textContent = 'Could not compare costs. Try again.';
  } finally {
    button.disabled = false;
  }
});

$('e-platform').addEventListener('change', () => loadModels($('e-model'), $('e-platform').value));
$('m-platform').addEventListener('change', loadTable);
$('models-form').addEventListener('submit', (event) => { event.preventDefault(); loadTable(); });

$('estimate-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const body = {
    platform: $('e-platform').value,
    model: $('e-model').value || undefined,
    endpoint: $('e-endpoint').value || undefined,
    region: $('e-region').value || undefined,
    prompt: $('e-prompt').value,
    output_tokens: num('e-output-tokens'),
    thinking_tokens: num('e-thinking'),
    duration: $('e-duration').value || undefined,
    prior_gap: $('e-gap').value || undefined,
    caching: $('e-caching').value || undefined,
    ttl: $('e-ttl').value || undefined,
    web_searches: num('e-searches'),
    batch: $('e-batch').checked || undefined,
    fast: $('e-fast').checked || undefined,
    system: $('e-system').value || undefined,
    claude_md: $('e-claude-md').value || undefined,
  };
  const tools = $('e-tools').value.trim();
  if (tools) {
    try { body.tools = JSON.parse(tools); }
    catch (error) { show('estimate-out', { ok: false, error: { message: 'Tool definitions: ' + error.message } }); return; }
  }
  show('estimate-out', await api('/api/estimate', body));
});

$('usage-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  let usage;
  try { usage = JSON.parse($('u-json').value); }
  catch (error) { show('usage-out', { ok: false, error: { message: 'Usage JSON: ' + error.message } }); return; }
  show('usage-out', await api('/api/usage', {
    platform: $('u-platform').value,
    model: $('u-model').value || undefined,
    ttl: $('u-ttl').value || undefined,
    usage,
  }));
});

loadModels($('e-model'), 'anthropic');
</script>
</body>
</html>
"""

LLMS_TXT = """# LLM Prompt Cost

Base URL: https://llmpromptcost.site
JSON API, no authentication. All amounts are USD; model rates are per million
tokens. Prices cover the Claude API, OpenAI, the Gemini Developer API, xAI,
SubQ, Google Vertex AI and Amazon Bedrock, including prompt-cache rates.

Interactive docs: /
Service descriptor: GET /api
OpenAPI: GET /openapi.json

## GET /api/models

Price table for a platform.

Query parameters:
  platform  anthropic (default) | vertex | openai | bedrock | gemini | xai | subq
  endpoint  Vertex endpoint or Bedrock route: global (default) | us | regional
  region    Bedrock source region: us-east-1 (default) | us-east-2 | us-west-2

Example:
  curl -s 'https://llmpromptcost.site/api/models?platform=anthropic'

Returns {models: [{model, input, cache_write_5m, cache_write_1h, cache_read,
output, min_cacheable, cache_ttls, cache_simulated, ...}]}. For tiered models,
long_context includes threshold_tokens, inclusive, and the long-context rates.
If inclusive is true, the cutoff itself belongs to the long-context tier.
Total input, including cached tokens, determines the tier. Gemini explicit
cache storage is charged separately at $4.50 per million token-hours.

## POST /api/estimate

Cost one request from its parts. Body fields (all optional except prompt):

  prompt          required content source (see below)
  system          system prompt text
  claude_md       AGENTS.md / CLAUDE.md text (string or list of content sources)
  attach          other stable-context inputs
  tools           tool definitions as a JSON array
  builtin_tools   ["bash"] and/or ["text_editor"]
  output          output text
  output_tokens   output token count (added to output)
  thinking_tokens thinking tokens (billed as output)
  duration        how long the request took, e.g. 45 or "1m30s"
  prior_gap       time since a previous request with the same context finished;
                  omit for a cold cache
  web_searches    number of web searches
  label           display label for the request

Pricing options:
  model       model ID (default depends on platform)
  platform    anthropic (default) | vertex | openai | bedrock | gemini | xai | subq
  endpoint    Vertex endpoint or Bedrock route
  region      Bedrock region
  ttl         5m | 30m | 1h
  caching     auto (default) | system | tail | none
  batch       true for Batch API rates
  fast        true for fast mode
  geo         global | us (inference_geo)
  no_what_if  true to skip alternative-policy totals

A content source is literal text, {"text": "..."}, {"tokens": N},
{"image": "1024x768"}, or a list of these. File sources are not available on
the hosted API. Token counting is always the local character estimate.

Example:
  curl -s https://llmpromptcost.site/api/estimate \\
    -H 'content-type: application/json' \\
    -d '{"model":"claude-sonnet-4-6","prompt":"Explain prompt caching.","output_tokens":800}'

Returns the per-request cost breakdown, totals, warnings, and what_if
alternative totals (cache TTLs, batch, cold cache).

## POST /api/compare

Compare standard token prices across supported providers. Supply a literal
prompt, {"characters": N} (Unicode code points), or {"tokens": N} and an
output_tokens budget. Text and character counts use approximate model-specific
token counts. Each model has an uncached cost and, when
available, a warm-cache cost assuming the entire input is already cached.
Cache writes and storage are separate.

## POST /api/session

Simulate a timed multi-request conversation, including cache expiry.

Body:
  scenario  required: {"context": {...}, "requests": [...]} - the JSON form of
            a prompt-cost scenario file (see the project README)
  model, platform, endpoint, region, ttl, caching, batch, fast, no_what_if
            same pricing options as /api/estimate

Each request takes user, tool_results, attachments, output or output_tokens,
thinking_tokens, duration, gap or at, web_searches, and new_conversation.

Example:
  curl -s https://llmpromptcost.site/api/session \\
    -H 'content-type: application/json' \\
    -d '{"model":"claude-sonnet-4-6","scenario":{"context":{"system":"You are helpful."},"requests":[{"user":"hi","output_tokens":200},{"user":"more","output_tokens":200,"gap":"2m"}]}}'

## POST /api/usage

Price recorded usage from an API response.

Body:
  usage     required: a response containing usage, a bare usage object with
            model set, an array of responses, or a JSON/JSONL string
  model     fallback model when the record has none
  platform  anthropic (default) | openai | bedrock | gemini | xai | subq
  endpoint, region, ttl, batch, fast   pricing options

Example:
  curl -s https://llmpromptcost.site/api/usage \\
    -H 'content-type: application/json' \\
    -d '{"platform":"anthropic","usage":{"model":"claude-sonnet-4-6","usage":{"input_tokens":1200,"output_tokens":350}}}'

## Errors

Invalid input returns HTTP 400 with:
  {"ok": false, "error": {"type": "invalid_request", "message": "..."}}
Successful responses include "ok": true.
"""
