Scripts that let an AI agent session hear the moment one of your PotionUI generations finishes, without polling and without missing fast jobs. Both read the same feed, `GET /api/generations/finished`, and need only Python 3.10 or newer; they import nothing outside the standard library. Keep the three files in this folder together.

- `potionui_wait.py` waits, prints one line for each generation that finished, and exits. When an agent runs it in the background, the exit wakes the session.
- `potionui_channel.py` is a stdio MCP server that pushes each finished generation into a running Claude Code session as a channel message.
- `potionui_feed.py` is the shared client code.

## Settings

Both scripts read their settings from the environment.

- `POTIONUI_URL` is the address of PotionUI's backend. It defaults to `http://localhost:26730`.
- `POTIONUI_API_KEY` is required. Create an API key in PotionUI under Settings; it needs the `read` permission. The feed only shows the key owner's generations.
- `POTIONUI_CA_FILE` is optional. It names a CA certificate file for an `https` address with a private certificate.

## Waiting for a generation

```bash
export POTIONUI_API_KEY=pui_...
python3 scripts/agent/potionui_wait.py
```

The first run asks PotionUI for "now" and then holds the connection open until something finishes. It prints a line like `generation 01J... completed preset=Krea-2 outputs=4` (a failure adds `error=...`), saves where it stopped and exits with 0. The next run carries on from there, so a generation that finishes between two runs is still reported.

- `--state FILE` sets the file that remembers the position. The default is `~/.potionui/agent-wait.cursor`.
- `--timeout SECONDS` gives up quietly after that long. Without it the script waits for as long as it takes.
- Network errors and server errors are retried without exiting. A missing or refused key exits with 2 and a message on stderr.

In Claude Code, start it with the Bash tool and `run_in_background: true`. The session wakes when the script exits. Handle what it printed (the `get_generation_results` MCP tool fetches the outputs), then start it again.

## Pushing into a Claude Code session

The channel server delivers one message per finished generation straight into the session, with no script to restart. It needs Claude Code logged in with claude.ai or a Console account; on a Team or Enterprise plan an organization owner must have channels enabled.

1. In PotionUI, turn on Push to agent sessions under API keys → Agent sessions → Push to agent sessions. An administrator can switch push off for everyone; the setting is then unavailable.
2. Add the server to the project's `.mcp.json`:

```json
{
  "mcpServers": {
    "potionui-channel": {
      "command": "python3",
      "args": ["/absolute/path/to/scripts/agent/potionui_channel.py"],
      "env": {
        "POTIONUI_URL": "http://localhost:26730",
        "POTIONUI_API_KEY": "pui_..."
      }
    }
  }
}
```

3. Start Claude Code with the development flag, because custom channels are not on the research-preview allowlist:

```bash
claude --dangerously-load-development-channels server:potionui-channel
```

Each message arrives as a `<channel source="potionui-channel">` tag with `generation_id`, `status` and `preset` attributes. The message never contains your prompt. To read the outputs, the agent uses the PotionUI MCP tools, for example `get_generation_results`.

If push is off, the server says so on stderr once and checks again every 60 seconds, so turning it on later needs no restart. `--state FILE` is optional and keeps the position across restarts; without it the server starts from "now".
