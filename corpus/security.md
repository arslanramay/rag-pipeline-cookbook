# Security and compliance

## Encryption

All data is encrypted in transit with TLS 1.2 or newer and at rest with AES-256. Encryption keys are rotated every 12 months and are stored in a hardware security module, separate from the data they protect.

Attachments are encrypted with the same keys as notes. End-to-end encryption, where only your devices hold the keys, is not available.

## Single sign-on

The Business plan supports SAML 2.0 single sign-on with any identity provider that implements the standard. When SSO is enforced, members can no longer sign in with a password, and new members are created automatically the first time they sign in through the identity provider (just-in-time provisioning). SCIM provisioning, which removes people automatically when they leave, is available on request.

## Two-factor authentication

Every account can turn on two-factor authentication with an authenticator app or a hardware security key. SMS codes are not supported because they can be intercepted. Workspace owners can require two-factor authentication for every member; members who have not set it up are asked to do so at their next sign-in.

If you lose your second factor, use one of the ten recovery codes you saved when you turned it on. Support cannot turn off two-factor authentication for you without verifying your identity, which takes up to three business days.

## Data residency

Workspaces are hosted in the United States by default. Business customers can choose the EU region, hosted in Frankfurt, when they create a workspace. An existing workspace cannot be moved between regions; export it and import it into a new workspace instead.

## Audit log

Business workspaces have an audit log of sign-ins, permission changes, exports and deletions. Audit log entries are kept for 400 days and can be streamed to a SIEM over a webhook.

## Reporting a vulnerability

Report security issues through the responsible disclosure form on the security page. We acknowledge reports within two business days and do not take legal action against good-faith research.
