---
title: Review notes
order: 45
---

# Review notes

A review note records what is wrong with one output: a hand with six fingers, a face that melts at 2.4 seconds, a prompt the model ignored. Notes belong to you alone. A client connected with your MCP key can read them with the output and the generation settings, answer in the same thread, and flag problems it finds itself.

## Where notes live

- A note belongs to one output of a generation, not to the generation. A generation with three images has three threads.
- A library item saved from a generation shares the thread of the output it was copied from, so a note written on either side shows on both. A note on an uploaded item, or on a copy whose source output was deleted, stays on the library item.
- Deleting the generation or the library item deletes its notes.

## What a note holds

- Text, up to 4000 characters. The text may be empty when the note has a tag.
- Tags, at most 12. They start as Faces, Hands, Artifacts, Prompt ignored, Composition and Colour, plus Motion for video. You can edit the list; a tag removed from the list stays on the notes that already carry it.
- An optional pin: a point or a box, stored as fractions of the picture between 0 and 1.
- For video, an optional time in seconds with a precision of 0.1, as a single moment or a range. It is snapped to the nearest frame and stored in milliseconds.
- A status, open or resolved. Either side can resolve or reopen, and the thread records who did.
- A thread of replies. A reply from a connected client shows the name of its API key, and may link the generation it started to fix the problem.

An output holds at most 500 notes.

## Finding notes

History and Library both have a **Has open notes** filter, and their items show how many notes are open and whether a client reply is waiting. Reading a note's thread marks the client's replies read.

## Notifications

When a connected client replies to a note, resolves one, or flags a finding, you get a notification of the type Note replies, Notes resolved by Claude or Findings flagged by Claude. Each can be turned off under notification preferences. Your own edits never notify.

## Over MCP

| Tool | What it does |
| --- | --- |
| `list_notes` | Notes with newest activity first. Filter by source, status, preset, mode, tag or generation. |
| `get_note` | One note with its pin, time, output, generation settings, run errors and thread. Reading marks nothing read. |
| `reply_to_note` | Answer a note, optionally linking a follow-up generation. |
| `resolve_note` | Resolve a note with an optional closing message. Resolving twice changes nothing. |
| `add_note` | Flag a finding on an output or a library item, with tags, a pin and a time in seconds. |

`get_generation_results` lists each output's notes, `search_gallery` accepts `has_open_notes` and `note_tag`, and `list_library_items` accepts `has_open_notes`. The three tools that write are off by default until you turn them on, like every other tool that writes. A client only ever sees the notes of the key's owner; administrators get no wider view.

## HTTP

The routes sit under `/api/generations/{id}/notes`, `/api/outputs/{id}/notes`, `/api/library/items/{id}/notes` and `/api/notes`. A note, output or item that is not yours answers `404`. The generated API reference lists every route.
