# Incident response runbook

This runbook is for the Acme Notes engineering team. It describes what happens when production breaks.

## Severity levels

| Level | Definition | Example |
|---|---|---|
| SEV1 | Most customers cannot use the product, or data may be lost or exposed | Sign-in is down for everyone |
| SEV2 | A major feature is broken for many customers | Sync fails for all Android users |
| SEV3 | A minor feature is broken or a workaround exists | Export to HTML is slow |

When in doubt, declare the higher severity. Downgrading later is cheap; reacting slowly is not.

## Paging and on-call

The on-call engineer must acknowledge a page within 5 minutes for SEV1 and SEV2 and within 30 minutes for SEV3. If a page is not acknowledged in time, it escalates to the secondary on-call and then to the engineering manager.

On-call shifts last one week and hand over on Mondays at 10:00 UTC. Engineers get a day off after any week in which they were paged outside working hours.

## Roles during an incident

Every SEV1 and SEV2 incident has an incident commander, who coordinates and makes decisions but does not fix things, and a communications lead, who updates the status page and support. The engineer who was paged is the incident commander until someone takes over explicitly.

## Customer communication

For SEV1 and SEV2 incidents, the status page is updated within 15 minutes of declaring the incident and then at least every 30 minutes until it is resolved. Updates say what is affected and what customers can do, never who caused it.

## After the incident

Every SEV1 and SEV2 incident gets a blameless postmortem, written within 5 business days. The postmortem lists the timeline, the root cause, what went well and the follow-up actions, each with an owner and a due date. SEV1 postmortems are shared with affected Business customers on request.
