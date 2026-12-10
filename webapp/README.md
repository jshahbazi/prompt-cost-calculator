# webapp

HTTP API and web UI for `prompt_cost`, deployed as a Cloudflare Python Worker
at <https://llmpromptcost.site>.

## Layout

- `src/entry.py` - Worker entry point (`WorkerEntrypoint.fetch`).
- `src/app/api.py` - routing and JSON handlers; pure Python so it also runs in tests.
- `src/app/ui.py` - the landing page and the `llms.txt` agent guide.
- `src/prompt_cost/` - a copy of the top-level package, made by `sync.sh`.
- `cloudflare.config.js`/`ts` - Worker name, compatibility flags, custom domain.
- `wrangler.jsonc` - used by `pywrangler` for local development.

## Develop

```bash
./sync.sh                 # copy ../../prompt_cost into src/
uv run pytest             # API tests, no Workers runtime needed
uv run pywrangler dev     # real local Workers runtime
```

`sync.sh` must be rerun after changing the top-level `prompt_cost` package.

## Deploy

The `cf` CLI (Cloudflare CLI) builds the project through Wrangler's bundler and
uploads it. `cf auth login` once, then:

```bash
./sync.sh
cf deploy
```

`cf deploy` reads `cloudflare.config.ts`, so the custom domain
`llmpromptcost.site` is attached to the Worker on every deploy.

`cf` builds non-Vite projects through Wrangler's bundler (its documented
behavior), which is what makes a Python Worker deployable. The bundle needs the
Workers Python SDK in `python_modules/`; that directory is generated once by
`uv run pywrangler sync` and is not committed. The local `cf` credentials live
in the user's Cloudflare config, so `cf auth login` is the only setup step.

## API

- `GET /api/models?platform=&endpoint=&region=` - model rates and any long-context tiers
- `POST /api/estimate` - one request from its parts
- `POST /api/compare` - compare standard prices and hypothetical cache hits for one prompt
- `POST /api/session` - timed multi-request scenario
- `POST /api/usage` - recorded usage from Claude, OpenAI, Bedrock, Gemini, xAI, or SubQ
- `GET /llms.txt` - agent guide, `GET /openapi.json` - OpenAPI document
