# ADR-0031: Reach MCP servers that have no handshake

## Status

Accepted

## Context

ADR-0023 kept `McpTarget` on the MCP revisions that open with an `initialize`
handshake. A server that supports only revision 2026-07-28 has no
`initialize`, so the target cannot evaluate it. ADR-0023 left that for a later
record, because a client for both kinds of server seemed to need much more code.

It turns out to need little here. The target starts a new server for each
sample and makes one tool call, so there is nothing to remember between
samples and no stream to keep open. The result of a tool call has the same
fields that this target reads in both kinds.

## Decision

This record supersedes ADR-0023's decision to stay with the handshake. The
rest of ADR-0023 stays in force, including its proposal of 2025-11-25 and its
acceptance of whatever revision the server answers with.

- The target still sends `initialize` first, so servers that work today see
  the same messages.
- If the server answers with an error, the target sends `server/discover`.
- If the answer lists 2026-07-28, the target sends its one `tools/call`
  with the revision, the client's name and its empty capabilities in `_meta`.
- Any other answer, or none in time, reports the original `initialize` error.
  The wait is five seconds, or half of the sample's remaining time if that is
  shorter.
- The run records 2026-07-28 as `protocol_version`, and the server's name from
  the `server/discover` answer.

## Alternatives

1. **Send `server/discover` first**, as the specification suggests for clients
   that prefer the new revision. Rejected: some older servers exit or stay
   silent when the first message is not `initialize`. The target starts a server
   per sample, so it would pay that cost on every sample.
2. **Use the official SDK.** Rejected for the reasons in ADR-0021: the target
   needs its own limits on output and its own teardown.
3. **Wait until servers drop the handshake.** Rejected: the code is small, and
   an evaluation tool should not lag behind the servers it measures.

## Consequences

- Servers that support only 2026-07-28 can now be evaluated.
- A server that supports both is still called with the handshake. Its
  behavior on 2026-07-28 is not what the run measures, and the recorded
  `protocol_version` shows that.
- A server that rejects `initialize` for another reason gets one more message
  before the error is reported.
- The target still fails on a server that exits, instead of answering, when it
  receives `initialize`.

## Validation

- `tests/unit/targets/test_mcp_target.py` runs a server that rejects
  `initialize` and requires the `_meta` keys, one that lists only a later
  revision, and one that never answers `server/discover`.
- `tests/contract/test_adrs.py` registers prefix 0031.

## Supersession

A new record must replace this one to prefer 2026-07-28 over the handshake,
drop the handshake, or support a transport other than stdio.
