"""Cloudflare Python Worker entry point for llmpromptcost.site."""

from urllib.parse import parse_qs, urlsplit

from app.api import handle
from workers import Response, WorkerEntrypoint


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        url = urlsplit(str(request.url))
        query = {key: values[-1] for key, values in parse_qs(url.query).items()}
        body = await request.text()
        status, headers, payload = handle(str(request.method), url.path, query, body)
        return Response(payload, status=status, headers=headers)
