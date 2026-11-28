# Legacy v1 API

The v1 API is no longer available. This page is kept for teams migrating old integrations to v2. Nothing on this page describes the current API.

## Authentication in v1

v1 used a single API key per account, passed as the `api_key` query parameter. Keys in URLs end up in server logs and browser history, which is one reason v2 moved to bearer tokens with scopes.

## Rate limits in v1

v1 allowed 60 requests per minute per account, shared by every integration using that account's key. There was no `Retry-After` header; clients had to guess how long to wait.

## Pagination in v1

v1 used page numbers (`page=3`). Results shifted when notes were added between requests, so integrations sometimes skipped or repeated notes.

## Migrating to v2

1. Create a v2 token with only the scopes the integration needs.
2. Replace `/v1/` with `/v2/` in every path.
3. Send the token in the `Authorization` header instead of the query string.
4. Switch from page numbers to cursors.
5. Handle `429` responses by waiting for the number of seconds in `Retry-After`.
