# Storyline

A review board for planning a video with an AI agent. You and the agent share one page: the
video is cut into **blocks** (scenes), each block holds **frames** (pictures that show how it
should look), and blocks that follow each other can be grouped into a **clip**, the unit that is
generated as one video. You comment on the pictures, the agent answers with new versions, and
nothing counts as done until you approve it.

## Getting started

Once the plugin is enabled, a **Storyline** entry appears in the sidebar. Create a storyline
there, or ask your agent to create one: any MCP client with a key that has the `mcp` scope sees
the Storyline tools, and the built-in assistant can use them too.

1. Write a short brief and pick the aspect ratio of the video.
2. Add blocks. Each has a title, what must happen in it (its intent) and a duration.
3. Give each block frames: a main picture, other angles, a first and last frame, or references.
   Pick them from your history or Library, or let the agent generate them.
4. Comment on what you see. Click a picture to drop a numbered pin on a point or draw a box, or
   comment on the whole block. On a clip, comment on a moment or a range of time.
5. The agent posts a new version of the picture or clip and says which comments it answers.
   Those comments turn to **addressed**; you check them and **resolve** them or reopen them.
6. Approve the blocks you are happy with, group approved blocks into a clip, and approve the clip
   when its take is right.

## What the agent can and cannot do

The agent can create and edit storylines, blocks and frames, offer two to four alternative
pictures for you to choose from, post new versions, group approved blocks into a clip, write
comments and replies, and read your open comments together with a crop of every pinned region.

The agent can never approve a block or a clip, resolve or reopen a comment, or pick between
candidates. Those need you, signed in to the app. A request that arrives with an API key, or from
the assistant, is always treated as the agent, whoever owns the key.

## Where you are needed

The board lists what waits on you: comments the agent says it has addressed, frames with
candidates to choose from, and clips that are ready for review. When the agent updates a
storyline you also get a notification, at most one every two minutes per storyline; you can turn
it off in your notification preferences (Storyline: waiting on you).

## Good to know

- A storyline belongs to the person who made it, or whose key the agent used. Other people do not
  see it; administrators can read it but not change it.
- A block can be approved while comments on it are still open.
- A comment on a clip marks only the clip, not the blocks inside it.
- Changing a block's duration after it is in a clip does not touch the clip or its takes.
- A clip must cover blocks that follow each other, and a block belongs to at most one clip.
  Reordering that would split a clip is refused.
- A picture or video can be named before it exists: the version shows as pending and fills in
  when the generation finishes.
- The plugin keeps its own tables, `storylines` and `storyline_*`, created when the application
  starts. Deleting a storyline removes its blocks, pictures, comments and history.

## For developers

The REST routes live under `/api/plugins/storyline`. Reads need the `read` scope and changes need
`mcp` or `content`. A WebSocket at `/ws/plugins/storyline` (single-use `?ticket=` from
`POST /api/auth/ws-ticket`, or an API key header) tells an open page when to reload:
`{"type": "storyline_updated", "storyline_id": "...", "actor": {"kind": "user|agent", "label": "..."}}`.
Errors use FastAPI's `detail` object with a stable `error` code, for example `agent_not_allowed`,
`clip_not_contiguous` or `not_found`.
