# Acme Notes REST API

The API lets you read and write notebooks and notes from your own code. The base URL is `https://api.acmenotes.example/v2`.

## Authentication

Create a personal access token under Settings > Developer > Tokens. Send it in the `Authorization` header as `Bearer <token>`. A token is shown once, when you create it, so store it in a secret manager.

Each token has scopes. `notes:read` allows reading notes and notebooks, `notes:write` allows creating and editing them, and `admin` allows managing members. Give a token the fewest scopes it needs.

Tokens expire after 90 days unless you choose "no expiry", which only workspace owners can do. A request with an expired token is rejected with error code `AN-4031`.

## Rate limits

Each token may make 120 requests per minute. Bulk export endpoints have a separate limit of 10 requests per hour. When you go over a limit, the API answers `429 Too Many Requests` with a `Retry-After` header giving the number of seconds to wait.

Every response carries `X-RateLimit-Remaining` and `X-RateLimit-Reset` headers, so a client can slow down before it hits the limit.

## Pagination

List endpoints use cursor pagination. Pass `limit` (default 25, maximum 100) and the `next_cursor` value from the previous response. A cursor is valid for 24 hours. Offsets are not supported, because they return duplicate or missing items when notes change between pages.

## Errors

Errors return a JSON body with a `code` and a `message`.

| Code | HTTP status | Meaning |
|---|---|---|
| `AN-4001` | 400 | The request body is not valid JSON |
| `AN-4031` | 401 | The token has expired |
| `AN-4032` | 401 | The token was revoked |
| `AN-4033` | 403 | The token lacks the scope this endpoint needs |
| `AN-4090` | 409 | The note was changed by someone else; fetch it again and retry |
| `AN-4290` | 429 | Rate limit exceeded |

## Webhooks

Webhooks send an HTTP POST to your endpoint when notes are created, updated or deleted. Each delivery is signed: the `X-Acme-Signature` header holds an HMAC-SHA256 of the raw request body, keyed with the webhook secret. Reject any delivery whose signature does not match.

Your endpoint must answer with a 2xx status within 10 seconds. Failed deliveries are retried with exponential backoff for up to 72 hours, after which the webhook is disabled and the workspace owner gets an email.

## SDKs

Official client libraries exist for JavaScript and Python. Other languages can call the REST API directly; the OpenAPI description is at `/v2/openapi.json`.
