---
title: "MCP in one page"
order: 16
category: API
category_order: 90
---

# MCP in one page

PotionUI is also an [MCP](https://modelcontextprotocol.io) server, so an assistant such as Claude Desktop or Claude Code can search your gallery, look at models and presets, manage prompts and start generations for you. It connects with the same kind of API key that scripts use. This page is the short version; the user guide page on API keys and MCP has the details.

## Connect a client

1. An administrator turns on **MCP Access** (Administration, System Settings, Access). It is off by default.
2. Create a key in **Settings**, **API keys** and tick **Use with MCP clients**. The create dialog shows the connection settings with your address filled in.
3. Point the client at your instance's MCP address, `/api/mcp`, and give it the key as a bearer token.

```json
{
  "mcpServers": {
    "potionui": {
      "url": "http://localhost:26730/api/mcp",
      "headers": { "Authorization": "Bearer pui_YOUR_KEY" }
    }
  }
}
```

The endpoint speaks JSON-RPC over HTTP POST. You can try it from a terminal:

```bash
curl -sS -X POST "$POTIONUI_URL/api/mcp" \
  -H "Authorization: Bearer $POTIONUI_KEY" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}'
```

```powershell
$headers = @{ Authorization = "Bearer $($env:POTIONUI_KEY)" }
Invoke-RestMethod -Method Post -Uri "$($env:POTIONUI_URL)/api/mcp" -Headers $headers -ContentType "application/json" -Body '{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}'
```

The answer lists the tools this key may use. A key with only `mcp` is meant for MCP clients: besides `/api/mcp` it can only fetch generated and uploaded files. Give it `read` as well if the same key should also call the HTTP API. `/api/mcp` accepts only API keys: a signed-in browser session gets `401` with the error `api_key_required`. When MCP is switched off for the instance or for the person, the answer is `403` with the error `mcp_disabled`.

## The tools

The tools are grouped by what they work on:

| Group | What it covers |
| --- | --- |
| Generation | Search your gallery, list Library items, start a generation (also from a saved session), list the backends you may pin it to with `list_backends`, follow it with `get_generation_status`, `wait_for_generation` and `get_generation_results`, `cancel_generation`, send a file with `upload_media`, list your sessions, delete a generation or Library item, organize the gallery, run a media tool. |
| Models & presets | List and search models, describe a model or a preset, list presets. Administrators only: search the model marketplaces, queue a model download and follow it. |
| Saved prompts | List, read, add, edit and delete saved prompts. |
| Prompt writing | Improve a prompt and find example prompts in your prompt library. |
| Form & segments | Saved segments, segment categories and templates, prompt variables, tab drafts, conditions. |
| Phrasebook vocabulary | The phrasebook's categories and values. |
| Collections | Manage collections. |
| Memory | Read and keep notes for the assistant. |
| Elixirs | List, describe and brew your elixirs, and follow a brew. |
| Automation | List, trigger and follow automations (administrators only). |
| Notifications | Read your notifications and mark them read. |
| Notes | List and read your review notes, reply to them, resolve them, and flag findings with `add_note`. `get_generation_results` lists each output's notes. See Review notes. |
| Sharing | Browse the Inspirations feed and publish a generation to it. |

Ten tools of the in-app assistant cannot run over MCP, because they need the live Generate form that only the web app has (for example reading the open form or the Video Director document). They are listed in the settings, marked as unavailable, and a client does not see them. The complete, current list with each tool's description and arguments is in the app under Administration, Documentation, MCP Tools.

## Choosing a backend

`start_generation` takes an optional `backend` (a backend name or id). Without it the server picks one. With it the generation runs only there: it waits when the backend is down and is refused with a tool error when the backend is unknown, ambiguous, disabled or cannot run it. `list_backends` returns `{"can_choose_backend": true, "backends": [{"name", "id", "engine"}]}`, never an address; when an administrator has not allowed regular users to choose, it returns `can_choose_backend: false` and an empty list, and a `backend` argument is refused. The token acts as its user, so it has the user's permission: administrators always, others only when `generation.backend_pin_users` is on (see the Backends page).

## Attaching a LoRA

A preset's LoRA field (`lora_picker`, called `loras` in the Krea-2 preset) takes a list of rows in `form_overrides`. Each row names the LoRA in `model` and may carry a `strength`, plus any extra row fields the preset declares (such as `step_start` and `step_end`). `model` accepts any of these references, and the server resolves it to the same `model:<id>` the web form stores:

- the model id, as listed by `search_models` with `type` set to `lora`;
- `model:<id>`;
- the file name, for example `style.safetensors`;
- the library-relative path, for example `krea2/style.safetensors`.

```json
{
  "preset_id": "<id from list_presets>",
  "prompt": "a red fox in snow",
  "form_overrides": {
    "loras": [{ "model": "01KXJ945EAV93WKNVFMXNPFSMN", "strength": 1.0 }]
  }
}
```

A reference that matches no installed LoRA is refused with the accepted forms. A file name that matches several LoRAs is refused with the id of each candidate, so the client can send the one it means. A model that is not a LoRA, or whose file is missing from the library, is refused with the reason.

A LoRA is checked against the preset the way the web picker lists it. When the administrator has restricted the preset's LoRA picker to LoRAs carrying certain base-model tags, a LoRA without any of them is refused: the message says whether it has no base-model tag or belongs to another base model. Tag it in Models, or pick it once in the app. When the picker is not restricted, a LoRA that has no base-model tag at all is attached, and the tool result carries a `warnings` entry saying its compatibility is unknown, because a LoRA made for another model can fail or do nothing. The model's own base-model field is not consulted: only its tags decide.

## Which tools a client sees: three levels

What a key may do is decided by three levels, and each can only narrow the one above.

1. **The administrator's ceiling.** For the whole instance, either every tool is available or only tools that read. The administrator can then switch individual tools off for everyone.
2. **Your default.** Your personal choice of tools for all your keys. It starts read-only: tools that only look at things are on, and tools that change things or spend (starting a generation, editing prompts, organizing the gallery) stay off until you turn them on in **Settings**.
3. **The key.** A single key can switch tools off for itself, so you can give one client less than your default. A key can never turn on a tool that is off above it.

Starting a generation from MCP spends compute, which is why that tool stays off until you allow it.

A generation started this way is marked in the app: its `origin` is `{"kind": "mcp", "key_id", "key_name"}`, so you can follow it in the queue and filter History with `origin=mcp`. The key's secret is never stored.

The two delete tools, `delete_generation` and `delete_library_item`, are destructive. No policy turns them on by itself, not even "all tools on": the administrator switches each one on in the administrator list, then you switch it on in your default. A key can still turn it off. Tools for automation and model downloads need an administrator's key that holds the `admin` permission.

These settings live in the browser session only: the routes that change them refuse API keys, so a connected assistant cannot give itself more tools.

## Hearing when a generation finishes

A script or an agent session does not have to poll for results. `GET /api/generations/finished` is a feed of your own finished generations (completed, failed or cancelled), and an API key with the `read` permission can use it.

Call it without `after` to get a cursor for "now". Call it again with `after=<cursor>` to get what finished since, oldest first, and add `wait=<seconds>` (up to 300) to hold the request open until something finishes. Each answer is `{"items": [...], "cursor": "..."}`; send that cursor next time, so a generation that finishes between two calls is still reported. `limit` is 20 by default and 100 at most. A malformed cursor answers 400 `invalid_cursor`, and more than four open waits for one account answer 429 `too_many_waits`.

An item has `generation_id`, `status`, `completed_at`, `preset_id`, `preset_name`, `mode`, `outputs` (the number of final files) and `error` (the plain message of a failed run, else `null`). The prompt is never included.

Two small programs built on the feed live in `scripts/agent/`: `potionui_wait.py` prints a line and exits when a generation finishes, which wakes a Claude Code session that started it in the background, and `potionui_channel.py` pushes each finished generation into a running Claude Code session. Its README has the setup. The push program sends `push=true`, which is refused with 403 `push_disabled` until the account has turned on Push to agent sessions and the administrator allows it.

