# Changelog

The three most recent releases; older history lives in the
[commit log](https://github.com/PotionUI/PotionUI/commits/master).

### 0.4.0 — 2026-12-14

- Review notes: mark a spot on a picture with a box, add a tag and a comment, or note a range on a video's timeline; notes have replies and can be resolved, show as pins on the picture and as a timeline under a video, and open from a Notes button in the details view and the Library viewer; History and Library show note badges and can be filtered to items with open notes or by tag; a connected client over MCP can list, read, reply to, resolve and add notes and sees them on results and gallery searches, and you are notified when it does; a note on a paused video starts at the player's current time.
- Storyline: a new plugin where an agent lays out a storyline of blocks with frames, you review it with pinned comments and approvals, and it answers with new revisions; several candidates per frame can be compared, picked or rejected with a reason the agent sees, approved blocks are grouped into clips, and every action is available as a button and as an MCP tool; the list and the open storyline update live.
- Rent a GPU: the Backends page rents a GPU from one dialog with live offers (price, RAM, vCPU, stock), data centers and GPUs in stock first, an option to keep trying until a GPU is free, a minimum host RAM and vCPU, network or global volumes, and a Rent another action that copies an existing rental; each rented pod shows its state with start, stop and terminate, a spend strip shows cost and uptime, rented compute can stop itself after a set idle time (off by default), interruptible rentals show a paused state and a change-bid action, and providers switched on or off show up without a restart.
- Remote GPUs: a rented GPU downloads the models a generation needs by itself, from a link the app knows, a preset's known link or a provider that finds the file by checksum (switchable in System Settings); Model packages are named sets of preset modes and library models that a rented GPU downloads as soon as it starts; videos made on a remote GPU come back to the app, a generation whose files fail to save is marked failed, pods sharing storage no longer write the same model at once, remote workers can serve TLS with a per-rental certificate, and an administrator can see a worker's own failure code.
- Pin a generation to one backend: admins, and users an admin allows in settings, can choose the backend a generation runs on over the app and MCP; Activity shows the backend of each generation with a Pinned badge.
- Export converter: pictures and clips convert on demand to PNG, JPEG, WebP, AVIF, H.264, H.265, AV1, ProRes, GIF or a PNG sequence, cached and cancellable, without touching the originals.
- New models: Ideogram 4.6 for lettering, with text to image and edit presets and a starter recipe; Unlimited-SVG turns one image into an editable SVG, and pipes can now output sanitized SVG files that show in the workbench, History and details; the DeepSeek-OCR family behind it runs natively; FLUX.2 Klein gains an edit mode with up to four reference pictures; Qwen-Image gains a Structure mode that guides a picture by pose, canny, depth, lineart, soft edges or normals, so a pose lands in a new scene; SDXL takes a union ControlNet and a reference picture through IP-Adapter.
- More modes per model: Flux, Qwen-Image, Krea-2, Z-Image, Anima and MOSS-Image gain image to image, inpaint, upscale and fix faces and hands modes, with Expand, Upscale and Fix faces in the editor; fix faces can refine hands too; SDXL, Krea-2, MOSS-Image and MiniMax-H3-Image share one LoRA tab with up to 10 LoRAs, FLUX 3 gets a LoRA tab; modes not yet tested on real weights show a Not validated badge in the mode pickers; MiniMax-H3 Perfect loop accepts 8 or more steps per pass and Talking video offers a resolution picker.
- Presets and forms: each model declares whether it honours prompt weights, negative prompts and guidance, so the prompt shows a note when (word:1.3) weights are ignored and forms no longer show a negative prompt or guidance a model never uses; preset lint catches form fields nothing reads.
- Agents: finished generations can be pushed to agent sessions, with an admin ceiling and a user switch, plus a wait script and a Claude Code channel bridge; Generation details show the mode as a badge beside the preset name and list the reference media a generation used.
- Speed: the app shell loads faster with chat, the Library item modal and mode install loaded on demand; typing in the prompt, live previews, galleries, Models search, inspirations and the Image and Video editors (undo history, scrubbing, filmstrip, waveform) do far less work per interaction; film grain follows the generation seed, so the same seed gives the same picture; large modals, pickers and galleries grow on wide screens.
- Memory: freeing VRAM no longer offloads a model into host RAM that cannot hold it, a model's RAM cache is a per-backend optimization, other presets' idle models are reclaimed before a new one is refused, model files read faster on network drives and remote workers, and LTX-2 keeps more of the model on small cards.
- Community: thanks to M4-S4 for the SVG vector outputs, DeepSeek-OCR family, Unlimited-SVG preset and SVG upload policy, the delete_user_media plugin API call, the Stay signed in checkbox fix, the Ideogram 4.6 int8 loading fix, the prompt batch cap fix, the remote worker failure code, and the face refine detector check.
- Fixes: prompt batches up to the 20-image cap run again; Ideogram 4.6 int8 files load again; the Stay signed in box ticks when the square is clicked; refine faces fails clearly when no face detector can be built and offers the detector downloads on its forms; an empty face detector slot blocks the run before it starts; an image saved by a pipe is no longer saved twice; RunPod lists every page of its GPU catalog and leaves out GPUs that cannot be rented, with out-of-stock ones last; renting under a name another backend already uses is refused; the Kits list keeps its page, sort and search in the URL; the Backends list keeps every row action on screen at 1280 wide.
- Upgrading: nothing to do beyond installing the update and starting once; new tables for review notes are created on the first start and cannot be undone, so back up your data first; an uploaded SVG is cleaned of scripts and kept as a vector, while HTML, XML, JavaScript and PDF uploads are refused and such content is served as a sandboxed download.

### 0.3.0 — 2026-11-20

- Image editor: edits are saved on the server; every tab autosaves, a new tab opens on a list of recent edits to continue, a picture saved from the editor keeps its steps so Edit reopens it as you left it, closing a saved tab no longer asks, and Save as new and exports name the Library item from the tab name; Layers and Edits are two panels and edits apply to the whole layered picture; each paint layer is its own row with opacity, rename, reorder, Duplicate and Merge down, a paint or picture layer can be added at any time, and everything is one undo history; a generated step whose picture changed underneath is marked stale and can be regenerated; Generate has a floating prompt and a form beside the canvas; a lasso joins the brush as a region tool; the header is a menu bar, the canvas has an action bar, and Formulas and Settings sit in the dock with the applied count; the legacy modal editor is gone from media fields and media tool dialogs.
- Editor tasks: Edit a region runs any preset mode on a marked region and blends the result back as a patch; Remove an object and Replace the background run in one click with no prompt writing; Expand puts a picture on a larger canvas in several formats at once, with social and banner sizes, a custom size and a draggable position; Upscale takes a factor or a size and runs tiled with feathered blending; Fix faces and hands finds faces to tick, accepts hand marks and a strength, and lands as a layer; each task can use a setup of your choice, with your own default.
- Video editor: follows the Image editor with a rail of tools, options as form fields and the panel on the left; clips are saved as edits like pictures; extend, upscale, restore, refine faces, colorize, day to night and remove object run on the whole clip or a marked time range and splice back in.
- Editor extensions: tools, rail entries, overlays, step kinds and tasks are registries that core and plugins use the same way; tool options are declared as fields rendered by the dynamic form; presets declare editor modes and the tasks their modes can do; editor sessions hold a mode's values and settings.
- Kits: kit cards show every preview picture whole at its own aspect in a packed layout; the kits list has a Per page picker; the new manage_kits tool lets MCP and chat list, inspect, create, edit, fill and delete kits.
- History: a running generation opens in Generation Details with its parameters and live preview and turns into the finished view in place; the origin badge sits in the details header; History has an origin filter; Reuse settings opens the Generate tab from History, prompts, model pages and the grid viewer.
- Pages: Kits, Library, History, Inspirations, Models, Prompts, Phrasebook and Auto-organize share one list header with themed, searchable filters.
- Admin: the Activity tab shows the media tools pool queue, with its limits in System Settings.
- Native engine and models: LTX-2.5 gets Text to Video, Image to Video and First to Last Frame; MiniMax-Music3 compiles its depth decoder and replays the language model step as one CUDA graph, and lyrics are optional while Instrumental is on; sampling placement prices activations per token so a full-size Qwen-Image-2.1 edit evicts the co-resident models it needs to.
- MCP: a LoRA can be attached to a generation by id, file name or path.
- Fixes: RunPod provider moves to RunPod's REST API v2; Google Gemini lists the 22 October 2026 Veo 3.1 shutdown; Windows serves .js, .css, .wasm and .svg with the right content type, and the local storage driver retries renaming a file another handle briefly holds; MiniMax-H3 cover-crops reference pictures, clips and start pictures instead of squeezing them; the editor saves a mode-keyed session without nesting its values one level too deep; a paint stroke drawn while a layer is re-shown or right after adding one is no longer lost.
- Upgrading: saved edits live in a new server table and old editor configuration files (editor.yml) are no longer read; on first start your existing editor sessions and each user's default task setups move to the new mode keys, and any that cannot be matched to a mode are left as they were; paint saved by an earlier version opens as a single layer; install the update, start once, and open the Image editor to continue earlier work.

### 0.2.0 — 2026-11-13

- Kits: a kit is a named set of pictures, clips, audio and text in the Library; cite an item in a
  prompt as @kits.name.item and only the cited items reach the model; kits load into the reference
  fields and the Video Director form, the prompt picker opens a kit instead of inserting it whole,
  items can be added from History, a whole kit never exceeds the field's own maximum, a load names
  any kit it could not use, and creating a kit resumes after a partial failure.
- Media picker: History, Library and Kits are tabs of one picker used by every media field, with
  their filters (the Library picker gains collection, kind and favourite filters), Small, Medium and
  Large tile sizes and one footer; Replace on a loaded item opens the source menu and swaps the
  chosen item in place; the sources read Upload file, History and Library everywhere; History and
  picker Model filters show model names instead of file names.
- Video modes: MiniMax-H3 Video becomes Video Director, with Text to Video, Image to Video and First
  to Last Frame as single-clip modes whose pictures sit on a References tab like the other modes;
  Long video is gone, and sessions and entries that used it open in Video Director; single-clip modes
  take a mirror's fixed prompt text and expand prompt variations per clip; Perfect loop turns a
  picture and a description of what moves into a clip whose end flows into its start, with a length
  picked from fixed values (4 seconds by default), the family's resolution picker, a start picture
  fitted once for both ends, no speed profiles that cannot loop, a check that flags jumps, stops
  and zoom, and a note on which scenes loop best; LTX-2.5 gets Ingredients, which keeps characters
  and props from your pictures consistent in a new video, starting at the trained 5 seconds.
- MiniMax-H3-Image: a new family that loads the ComfyUI single-file weights, with text to image and
  edit presets that take LoRAs in both modes (ComfyUI, kohya and diffusers keys, picked by tag) and
  prompt guides for the language model; the VAE runs in fp16 with exact noise levels
  and the reference's tile blending; for cards with less memory, such as 12 GB, edits make room for
  the text encoder, encode on the CPU what the card cannot hold, and count reference pictures in
  placement (M4-S4).
- MOSS-Image regional prompting: a Text / Regional switch by the prompt title opens a canvas at the
  resolution's aspect where you draw regions with a description each; the compiled prompt shows in
  Resolved prompt, chat and MCP can set regions, and the prompt guide follows OpenMOSS's advice.
- Presets: admins can rename a preset and create mirrors that reuse its files under their own name,
  cover, defaults and modes; fixed prompt text added to every generation of a preset stays hidden
  from regular users, is checked against banned words when saved and follows each image's own prompt;
  a preset with mirrors cannot be removed; a preset can name its own recorded parameters, with a
  label, unit and type; the prompt syntax is a preset-wide default that reaches every mode with a
  prompt, with a lint warning for modes left out.
- Generation details: the modal has a two-row header with the status as a coloured media icon and
  the rating beside the title; parameters sit in bordered boxes with a copy icon, long text copies
  whole on click, short values fold into a list, sections carry count badges and remember their
  folds, and a failed or cancelled generation shows its notice at the top; recorded parameters keep
  their labels, units and order; Library items open in the same modal with previous and next, file
  facts, tags, source and source parameters.
- Generate: reference tokens in long prompts show as readable thumbnail chips that keep their
  trailing punctuation; the resolution picker has a button that swaps to the mirrored size when the
  model offers it; Delete removes the current generation from the Workbench, History and Library
  selections get Delete, and a collection can delete all its entries and stay; the selection bar
  stays on one line at every width; a model slot starts with a model you can use, and a submit
  naming a model you are not assigned is refused.
- API keys and MCP: API keys replace MCP tokens; create, edit and revoke keys in Settings, choose
  what each can do, see its activity and set its MCP tools, with three levels that only narrow (the
  admin ceiling, the user's default, the key); every core route declares what a key needs and a key
  acts with its own authority, so without the admin scope it cannot start an administrator-only
  preset; admins get switches, ceilings, per-person access and a list of every key with search,
  counts and revoke; sockets take a single-use ticket or an Authorization header, and revoking or
  narrowing a key closes its sockets; MCP tools can follow a generation to its results and reach
  elixirs, automation, downloads, sessions, notifications, sharing and deletes, and a tool that
  spends on the server's account is off until someone turns it on.
- Sessions API and guide: generate from a saved session over the API and MCP by naming it and
  sending only what changes, a saved session has a Use from a script dialog, and answers never show
  locked or hidden values; a new API guide covers authentication, generating, sessions, your content
  and MCP, with a reference generated from the real routes and examples that run in the test suite;
  the user guide and reference were corrected in 83 places and gained a Kits page.
- Queue routing: jobs spread across the backends of an engine, to the least loaded first, with a
  queue position per backend; a busy worker makes a job wait instead of failing it, a silent worker
  times out, health probes need two failures and run on their own, and a loading worker keeps the
  connection alive.
- Plugins: install a plugin from a catalog in Admin, with no failure path ending with unconfirmed
  code enabled (M4-S4); a plugin page can ship its own scoped stylesheet and gets more page-host
  helpers (M4-S4); the plugin API gains face detection and face vectors, image embeddings, frame
  grabs, Library storage, listing the presets a user may run, binding media into a Video Director
  document, a memory preview, enabled backends and cloud pricing, and scratch databases for plugin
  tests (M4-S4); the Plugins page points to plugin catalogs and lists a community one (M4-S4).
- Admin and Library: models get a Tags section on their page, tags on list rows and a Tags button in
  the toolbar; Auto-organize calls the Library area Library; Admin Recipes shows one card per
  model.
- Video and upscale tools: RTX Upscale gains an interpolate mode that multiplies a video's frame
  rate by 2 or 4 or converts it to a target rate, keeping the duration and the sound, an exact target
  short side and a strength; the RIFE interpolator takes a target frame rate and loads the 4.21 to
  4.26 checkpoints; SeedVR2 keeps the default 1080p video upscale within 12 GB cards; effects work
  again with ffmpeg 8; a cancelled RTX Video Super Resolution stops and cleans up its files (M4-S4).
- Onboarding: the wizard is six steps, a failed test generation no longer fails setup, setup resumes
  after a restart and stops resuming after repeated interruptions, an unsupported setup stops with a
  plain message, starters whose recipe has moved past its first version install, the start page waits
  for the server and an unclaimed instance's login opens the claim screen, and the launcher says why
  a backend that died while starting did; recipe test generations take each model from the preset's
  admin default; README and getting started say Windows is supported and which Python to use.
- Native engine: Wan VAE decodes make room first, then decode whole, in temporal chunks or in
  spatial tiles, so long clips fit; Wan 2.2 TI2V-5B gains image-to-video and Director continuations
  from a first frame, and the Wan 2.2 A14B start-image encode makes room when it does not fit; the
  idle Wan 2.2 expert stays page-locked between generations; a failed sampling run frees its
  activations before the model offloads; MiniMax-Music3 streams its text-encoder layers when the card
  cannot hold them; the Qwen-Image-2.1 reference encode logs when it falls back to tiles (M4-S4).
- Security: the first account needs the setup token unless the whole request is local, counting
  forwarded addresses, the forwarded host and the browser's origin; a user can no longer switch
  their own MCP access back on; a submit naming a preset or model file the user is not assigned is
  refused, and preset configuration is readable by admins only; fixed prompt text that is hidden from
  users no longer reaches them under any parameter name; MCP tools refuse undeclared arguments, check
  file sizes before reading and limit concurrent waits; an encoded javascript link in Markdown is no
  longer rendered as a link; RIFE downloads are pinned to their checksums.
- Fixes: the first generation after a start no longer fails on a half-loaded module until restart;
  Perfect loop opens on a moving frame so motion no longer slows just after the seam; the MiniMax-H3
  latent upscaler recommendations download again; the Library scrolls only its content again.
- Upgrading: migrations run on the first start and cannot be undone, so back up your data first; MCP
  tokens carry over as keys that work for MCP only, so create a new key for the HTTP API, and the
  old tokens table is dropped after copying; kits, preset mirrors and fixed prompt text, and
  recorded parameter labels add their own tables and columns; the old MCP token routes and the token
  in a socket URL still work this release but are deprecated, so move scripts to API keys and
  tickets; MiniMax-H3 Video is now Video Director and Long video is removed, a saved session on the
  retired Long video mode opens with an offer to convert it into Video Director, and API and MCP
  callers naming the retired mode get a refusal that names the replacement; a model slot that names
  a model its user is not assigned is now refused; startup may log "plugin not found" for two
  plugins that no longer exist, which is harmless.
