---
title: "Reference: System"
order: 46
category: API
category_order: 90
---

# Reference: System

Health, settings, plugins, recipes, documentation and statistics.

Generated from the routes of the running application. Do not edit by hand.

## Documentation

### GET /api/docs/content

**Get Documentation Content**

Get the raw markdown content for a doc id.

Key permission: `read`.

Query parameters:

- `id` (string, required): Doc id from the tree, e.g. 'user/getting-started'

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/docs/tree

**Get Documentation Tree**

Get the role-filtered documentation tree.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

## Editor

### GET /api/editor/expand/formats

**List Expand Formats**

The named formats the Expand task offers: the built-in ones and the house formats an administrator added for everyone or for a group you belong to. Each has a ratio as W:H.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/editor/runs/{run_id}

**Get An Editor Run**

One of your runs with its state, progress and finished patches. Someone else's run answers 404.

Key permission: `read`.

Path parameters:

- `run_id` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### DELETE /api/editor/runs/{run_id}

**Cancel An Editor Run**

Cancels a queued or running run and its generation. A run that has finished is returned as it is.

Key permission: `generate`.

Path parameters:

- `run_id` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/editor/tasks

**List Editor Tasks**

The jobs the editor can do and which preset modes offer each, limited to the presets you may use.

Key permission: `read`.

Query parameters:

- `editor` (one of image, video, audio, optional, default 'image')

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### POST /api/editor/tasks/fix_faces/detections

**Find Faces And Hands**

Renders the picture the way a run does and answers with the faces and hands found in it, each with a box in 0..1 of the picture, so the editor can offer them for ticking before a Fix faces run. Answers 503 detector_unavailable when no detector or its weights are installed.

Key permission: `generate`.

JSON body, `DetectionRequest`:

- `input` (InputRef, required)
- `steps` (array of StepRequest, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### PUT /api/editor/tasks/{task_id}/default

**Set My Default Setup For A Task**

Makes a preset mode and a starting point for its settings (one of your editor sessions, one of your formulas, or the mode's own defaults) your default for a task. Replaces any earlier default of yours for that task. Answers with the task entry.

Key permission: `content`.

Path parameters:

- `task_id` (string, required)

JSON body, `SetTaskDefaultRequest`:

- `preset_id` (string, required, at least 1 characters)
- `mode` (string, required, at least 1 characters)
- `setup` (DefaultSetup, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### DELETE /api/editor/tasks/{task_id}/default

**Clear My Default Setup For A Task**

Removes your default for a task. Answers with the task entry, whose default is null.

Key permission: `content`.

Path parameters:

- `task_id` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### POST /api/editor/tasks/{task_id}/runs

**Start An Editor Run**

Crops the marked area with its surroundings, runs a preset mode on it as a normal generation, and blends each result back as a patch. On a video task it cuts the marked time range (in seconds) and splices each result into the clip. Upscale and Fix faces run in parts, one generation after another, and the upscale takes a scale or a target size. Answers at once with the run; follow it with the run route or the editor_run_update message on /ws/generation.

Key permission: `generate`.

Path parameters:

- `task_id` (string, required)

JSON body, `StartEditorRunRequest`:

- `edit` (RunEditRef, required)
- `input` (InputRef, required)
- `steps` (array of StepRequest, optional)
- `region` (InputRef, optional)
- `range` (RunRange, optional)
- `expand` (RunExpand, optional)
- `prompt` (string, optional)
- `setup` (RunSetup, required)
- `candidates` (integer, optional, 1.0 to 4.0, default 1)
- `seed` (integer, optional, at least 0.0)
- `options` (object, optional)
- `strength` (number, optional, at least 0.0)
- `scale` (number, optional, at most 64.0)
- `target` (UpscaleTarget, optional)

Response `202`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

## Edits

### GET /api/edits

**List Edits**

Key permission: `read`.

Query parameters:

- `tool` (string, optional)
- `search` (string, optional)
- `limit` (integer, optional, 1 to 200, default 50)
- `offset` (integer, optional, at least 0, default 0)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### POST /api/edits

**Create Edit**

Key permission: `content`.

JSON body, `CreateEditRequest`:

- `tool` (string, optional, default 'image')
- `name` (string, optional)
- `source` (EditSource, required)
- `state` (object, optional)
- `thumbnail_upload_id` (string, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/edits/{edit_id}

**Get Edit**

Key permission: `read`.

Path parameters:

- `edit_id` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### PUT /api/edits/{edit_id}

**Save Edit State**

Key permission: `content`.

Path parameters:

- `edit_id` (string, required)

JSON body, `UpdateEditStateRequest`:

- `revision` (integer, required, at least 1.0)
- `state` (object, required)
- `thumbnail_upload_id` (string, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### PATCH /api/edits/{edit_id}

**Rename Edit**

Key permission: `content`.

Path parameters:

- `edit_id` (string, required)

JSON body, `RenameEditRequest`:

- `name` (string, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### DELETE /api/edits/{edit_id}

**Delete Edit**

Key permission: `content`.

Path parameters:

- `edit_id` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### POST /api/edits/{edit_id}/duplicate

**Duplicate Edit**

Key permission: `content`.

Path parameters:

- `edit_id` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

## Notes

### GET /api/generations/{generation_id}/notes

**List the notes on a generation's outputs**

Key permission: `read`.

Path parameters:

- `generation_id` (string, required)

Query parameters:

- `status` (string, optional)
- `tag` (string, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/library/items/{item_id}/notes

**List the notes on a library item**

Key permission: `read`.

Path parameters:

- `item_id` (string, required)

Query parameters:

- `status` (string, optional)
- `tag` (string, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### POST /api/library/items/{item_id}/notes

**Add a note to a library item**

Key permission: `content`.

Path parameters:

- `item_id` (string, required)

JSON body, `CreateNoteRequest`:

- `text` (string, optional)
- `tags` (array of string, optional)
- `pin` (object, optional)
- `time` (object, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/notes

**List notes, newest activity first**

Key permission: `read`.

Query parameters:

- `source` (string, optional)
- `status` (string, optional)
- `preset` (string, optional)
- `mode` (string, optional)
- `tag` (string, optional)
- `generation_id` (string, optional)
- `has_unread` (boolean, optional)
- `limit` (integer, optional, 1 to 200, default 50)
- `cursor` (string, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### POST /api/notes/read

**Mark several notes read**

Key permission: `content`.

JSON body, `ReadManyRequest`:

- `note_ids` (array of string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/notes/tags

**List the note tags**

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### PUT /api/notes/tags

**Replace the note tags**

Key permission: `content`.

JSON body: array of NoteTagItem.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/notes/{note_id}

**Get one note with its thread**

Key permission: `read`.

Path parameters:

- `note_id` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### PATCH /api/notes/{note_id}

**Edit a note, or resolve or reopen it**

Key permission: `content`.

Path parameters:

- `note_id` (string, required)

JSON body, `PatchNoteRequest`:

- `text` (string, optional)
- `tags` (array of string, optional)
- `pin` (object, optional)
- `time` (object, optional)
- `status` (string, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### DELETE /api/notes/{note_id}

**Delete a note**

Key permission: `content`.

Path parameters:

- `note_id` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### POST /api/notes/{note_id}/messages

**Reply in a note's thread**

Key permission: `content`.

Path parameters:

- `note_id` (string, required)

JSON body, `MessageRequest`:

- `text` (string, optional)
- `follow_up_generation_id` (string, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### POST /api/notes/{note_id}/read

**Mark a note's thread read**

Key permission: `content`.

Path parameters:

- `note_id` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/outputs/{output_id}/notes

**List the notes on one output**

Key permission: `read`.

Path parameters:

- `output_id` (string, required)

Query parameters:

- `status` (string, optional)
- `tag` (string, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### POST /api/outputs/{output_id}/notes

**Add a note to an output**

Key permission: `content`.

Path parameters:

- `output_id` (string, required)

JSON body, `CreateNoteRequest`:

- `text` (string, optional)
- `tags` (array of string, optional)
- `pin` (object, optional)
- `time` (object, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

## Plugins

### GET /api/plugins/frontend-extensions

**Get Frontend Extensions**

Get manifest-declared renderers + extension slot contributions from enabled plugins.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/plugins/hooks/catalog

**Get Hooks Catalog**

Get the full catalog of declared hook points (core + plugin-provided).

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/plugins/hooks/frontend

**Get Frontend Hooks**

Get all frontend hooks grouped by hook name for frontend component loading.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/plugins/pages

**Get All Plugin Pages**

Get all active plugin pages sorted by sidebar_order.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/plugins/pages/{route}

**Get Plugin Page by Route**

Get page info for a specific route.

Key permission: `read`.

Path parameters:

- `route` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/plugins/quick-actions

**Get Plugin Quick Actions**

Get quick actions from enabled plugins.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/plugins/sidebar

**Get Sidebar Items**

Get sidebar items from active plugins.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/plugins/sidebar-widgets

**Get Sidebar Widgets**

Get sidebar widgets from enabled plugins.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/plugins/{plugin_id}/assets/{file_path}

**Get Plugin Asset**

Serve static assets (JS, CSS) from plugin's frontend/dist directory.

No sign-in needed.

Path parameters:

- `plugin_id` (string, required)
- `file_path` (string, required)

Response `200`: the body is not described in the schema.

## Settings

### GET /api/settings

**Get Application Settings**

Get current application settings and configuration for the authenticated user.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/settings/all

**Get All Settings Detailed**

Get all settings with detailed information, optionally filtered by type (USER/SYSTEM).

Key permission: `read`.

Query parameters:

- `setting_type` (string, optional)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/settings/user

**Get User Setting Overrides**

Get all user-specific setting overrides for the authenticated user.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/settings/{key}

**Get Setting by Key**

Get a specific setting value by key for the authenticated user.

Key permission: `read`.

Path parameters:

- `key` (string, required)

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

## System & Health

### GET /api/setup/status

**First-run setup status**

Report whether the instance needs an owner and how it may be claimed.

No sign-in needed.

Response `200`, `SetupStatus`:

- `needs_owner` (boolean, required)
- `registration_open` (boolean, required)
- `claim_requires_token` (boolean, required)

### GET /api/system/gpu-profile

**Get GPU Profile**

Key permission: `read`.

Response `200`: the body is not described in the schema.

### GET /api/system/stats

**Get System Statistics**

Get current system statistics including GPU, RAM, and CPU usage.

Key permission: `read`.

Response `200`: the standard envelope (`success`, `data`, `message`, `error`). The shape of `data` is not described in the schema.

### GET /api/system/vram

**Get Total GPU Memory**

Key permission: `read`.

Response `200`: the body is not described in the schema.

## WebSocket

### WS /ws/generation

**Open a WebSocket**

Key permission: `read`.

Redeem a ticket from `POST /api/auth/ws-ticket` or send the key in the `Authorization` header when connecting.

### WS /ws/notifications

**Open a WebSocket**

Key permission: `read`.

Redeem a ticket from `POST /api/auth/ws-ticket` or send the key in the `Authorization` header when connecting.

### WS /ws/system

**Open a WebSocket**

Key permission: `read`.

Redeem a ticket from `POST /api/auth/ws-ticket` or send the key in the `Authorization` header when connecting.
