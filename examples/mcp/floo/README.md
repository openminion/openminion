# Floo MCP Example

Floo lets an agent build and run production web apps: hosting, Postgres,
auth, scheduled jobs, and storage, managed through MCP. This recipe wires
Floo's remote MCP server into an OpenMinion agent profile over Streamable
HTTP, so the agent can deploy and operate an app without leaving OpenMinion.

Floo offers a 7-day free trial.

## Setup

1. Create a Floo API key and store it in OpenMinion's secret service under
   the reference `secret://mcp/floo`. Keep the key itself out of committed
   configuration: the config below only carries the reference, and
   OpenMinion resolves it to an `Authorization: Bearer` header at runtime.
   The same key is conventionally held in the `FLOO_KEY` environment
   variable in other tools.

2. Add the server with the CLI:

   ```bash
   openminion mcp add floo \
     --url https://api.getfloo.com/mcp \
     --auth bearer \
     --bearer-token-ref secret://mcp/floo
   ```

   Or merge [`config.json`](config.json) into your OpenMinion config. It
   declares the same server under `runtime.mcp_servers` and scopes it to
   one agent profile with `mcp_exposure.include_servers`, so only that
   agent sees the Floo tools. Rename the `default` agent entry to match
   your profile.

3. Verify discovery before relying on it:

   ```bash
   openminion mcp validate
   openminion mcp test floo
   ```

## Notes

- Floo tools can create and deploy real applications, so consider
  `--approval-mode dangerous` on `mcp add` (or the matching `approval`
  block in config) if you want a confirmation step before write actions.
- Floo also supports OAuth for its MCP server; the bearer recipe above is
  the smallest setup and matches how OpenMinion stores MCP credentials.
- Floo MCP documentation: https://getfloo.com/docs/guides/mcp
