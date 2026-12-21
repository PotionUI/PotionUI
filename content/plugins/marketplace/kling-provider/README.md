# Kling AI

Make videos and pictures with the models hosted by [Kling AI](https://kling.ai), with no graphics card of
your own. This page walks you from a fresh install to your first generation, then covers the models,
costs and the usual problems.

## Getting started

### What the plugin adds

- **A Kling AI backend.** You add it once, in Administration → Backends. It holds your API key and the
  limits.
- **Kling's model catalog.** Kling 4.5 Preview, 4.0, 4.0 Flash, 3.0 Turbo, 3.0, 3.0 Omni, O1, 2.6 and
  2.5 Turbo for video, and Kling Image 4.0 for pictures, listed on the backend's Catalog tab. You choose
  which ones people may use.
- **Two presets.** **Kling AI Video** (text to video and image to video, with the Video Director for
  films of several shots) and **Kling AI Image** (text to image and edit).

> Every generation runs at Kling and is **billed to your Kling account**, whoever in PotionUI starts it.
> The prompt and any pictures a user adds leave your server to do so.

### Before you start

1. An account on the Kling AI developer platform at [kling.ai/dev](https://kling.ai/dev). It is the same
   login as your Kling AI web account.
2. An API key: open [kling.ai/dev/api-key](https://kling.ai/dev/api-key), log in and choose
   **Create a new API Key**. Kling shows it only once, so copy it now; you will paste it into PotionUI in a moment.
3. Credit on the account: a prepaid resource pack or a balance, from
   [kling.ai/dev/pricing](https://kling.ai/dev/pricing). Packs for video and for pictures are sold separately.
   Without credit, generations fail.
4. If you limit the key to certain IP addresses in the console (**API Keys → Edit**), add this server's
   public address, or every request will be refused.

### Step 1: Enable the plugin

1. Go to **Administration → Plugins** and open **Kling AI**.
2. Turn on the switch at the top of the plugin's page (**Enable plugin**).
3. The plugin's page now shows a **Setup** section with the next step first, and the plugin's card
   says **Setup needed** until every step is done. Each step has a button that takes you there.
4. **Restart PotionUI.** The Kling AI backend type is only picked up when PotionUI starts, so until you
   restart it is missing from the list in the next step. Choose **Restart now** in the Setup section.
   Generations that are running get interrupted.
   - If you started PotionUI with `./potionui start`, you can also run `./potionui stop` and then
     `./potionui start`.

The presets and this guide appear as soon as the plugin is enabled; only the backend needs the restart.

### Step 2: Add the Kling AI backend

1. Choose **Add backend** in the plugin's Setup section; the form opens with **Kling AI** picked as the
   engine. (Or go to **Administration → Backends**, choose **Add backend** and pick **Kling AI** under
   **Engine**.)
2. Give it a **Name** (for example "Kling").
3. Fill in the fields below, then choose **Create Backend**.

| Field | What to put there |
|---|---|
| **API key** | The key from the Kling AI developer console. It is stored encrypted and never shown again; to change it, paste a new one. PotionUI sends it only to Kling's API, never to the addresses videos and pictures are downloaded from. |
| **API address** | Leave the default (`https://api-singapore.klingai.com`). Change it only to reach Kling through a proxy. |
| **Timeout (seconds)** | How long one video or picture may take before PotionUI stops waiting. The form starts at 3600 (one hour); most clips take a few minutes. |
| **Parallel jobs** | How many generations this backend runs at the same time (default 3). Kling limits how many jobs your account may run at once, depending on your plan; a picture request for several pictures counts once per picture. Lower it if Kling answers that it is busy. |

Leave **Priority**, **Enabled** and the **Scheduling** settings as they are.

### Step 3: Choose the models

1. Open the new backend and go to its **Catalog** tab.
2. Choose **Refresh catalog**. The Kling models below appear. The list ships with the plugin, so a
   refresh works before the key is checked.
3. **Nothing is enabled by default.** Turn on the **Enabled** switch for each model you want people to
   use. **Suggested** marks Kling 4.0, Kling 3.0 Turbo and Kling Image 4.0 as a good place to start.
4. Kling bills in its own units, so the catalog shows no price. See Costs below.

### Step 4: Make the presets available

1. Go to **Administration → Presets** and open **Kling AI Video** and **Kling AI Image**.
2. Choose **Install preset** on each.
3. On the **Access** tab of each, choose **Add user** next to yourself and everyone else who should use
   it, or switch to **Groups** and choose **Add group**.

Who can use which model, and which presets offer it, work as for every cloud model: see the model's
**Access** tab and its **Allowed in presets** panel in **Administration → Models**.

### Step 5: Generate

1. Open **Generate**, choose **Choose a preset** and pick **Kling AI Video** or **Kling AI Image**.
2. Pick a mode: **text to video** or **image to video** in Kling AI Video, **text to image** or **edit** in Kling AI Image.
3. Pick a **model**. Only models enabled in the catalog, allowed for you and able to do this mode are
   listed. The form shows only what the chosen model supports: aspect ratio, resolution and audio, and
   Kling's own settings (dynamic range, several shots) on the **Provider options** tab.
4. Write your prompt and generate. Each video is one request. A quantity of 4 pictures is one request on
   Kling Image 4.0, which makes up to 9 at once, and is billed for four pictures.

PotionUI sends the job to Kling, checks on it every 10 to 15 seconds for a video (3 to 5 seconds for a
picture), and downloads the file the moment it is ready. Kling keeps finished files for 30 days, so
nothing depends on it keeping them.

**Starting from pictures.** In image to video, the picture you add is the first frame; models that take
an end picture also show a last frame. The shape of the video follows the start picture. Pictures must
be JPEG or PNG, at least 300 pixels on each side, no wider than 5 to 2 or taller than 2 to 5, and at
most 30 MB (50 MB on Kling 3.0, 3.0 Omni, O1, 2.6 and 2.5 Turbo). PotionUI checks this before sending,
so a bad picture is refused at once and costs nothing.

**Reference pictures.** Kling Image 4.0 takes up to 10 pictures in edit mode. Kling 4.0 and 4.0 Flash
(up to 10) and Kling 3.0 Omni and O1 (up to 7) also take reference pictures for a video, which the catalog
lists as the reference-to-video task; the Kling AI Video preset has no mode for it yet, so only presets
that offer that task can use it.

**Several shots in one clip.** Kling 3.0 and 3.0 Omni can cut a clip into shots themselves when the
prompt is written as `shot 1, 3, a man walks in; shot 2, 2, he sits down;` (the number of the shot, its
seconds, what happens; up to 6 shots, whose seconds add up to the length of the clip). Turn **Several
shots** off on the Provider options tab to keep one continuous shot.

**Cancelling.** Kling has no way to stop a job. When you choose **Cancel generation**, PotionUI stops
waiting straight away and tells you: "Stopped waiting. Kling may still finish this job and bill it."
Check your usage in the Kling console if you need to know whether it was billed.

## The models

| Model | Catalog id | Video from | Length | Sizes | Audio |
|---|---|---|---|---|---|
| Kling 4.5 Preview | `kling~kling-4.5-preview` | text, start and end picture | 3 to 45 s | 480p (draft), 1080p | not selectable |
| Kling 4.0 | `kling~kling-4.0` | text, start and end picture, up to 10 references | 3 to 30 s | 720p, 1080p, 4k, HDR at 1080p and 4k | not selectable |
| Kling 4.0 Flash | `kling~kling-4.0-flash` | text, start picture, up to 10 references | 3 to 20 s | 720p | not selectable |
| Kling 3.0 Turbo | `kling~kling-3.0-turbo` | text, start picture | 3 to 15 s | 720p, 1080p | not selectable |
| Kling 3.0 | `kling~kling-3.0` | text, start and end picture | 3 to 15 s | 720p, 1080p, 4k | optional |
| Kling 3.0 Omni | `kling~kling-3.0-omni` | text, start and end picture, up to 7 references | 3 to 15 s | 720p, 1080p, 4k | optional |
| Kling O1 | `kling~kling-o1` | start and end picture, up to 7 references | 3 to 10 s | 720p, 1080p | no |
| Kling 2.6 | `kling~kling-2.6` | text, start and end picture | 5 or 10 s | 720p, 1080p | optional, 1080p only |
| Kling 2.5 Turbo | `kling~kling-2.5-turbo` | text, start and end picture | 5 or 10 s | 720p, 1080p | no |
| Kling Image 4.0 | `kling~kling-image-4.0` | pictures from text, or from up to 10 pictures | up to 9 pictures per request | 2k, 4k, 8k | not applicable |

- An end picture needs 1080p on Kling 2.6 and 2.5 Turbo, and cannot be combined with audio on 2.6.
- With only a start picture, Kling O1 makes 5 or 10 second clips.
- Kling 4.5 Preview's 480p is a low-resolution draft for quick checks; PotionUI downloads it like any
  other clip. Converting a draft to 1080p later is not offered.
- Kling does not take a seed or a separate negative prompt (write what to avoid into the prompt), so
  those controls are not shown.

Not offered by this plugin: reference videos, elements and voices (Kling's Omni video inputs), motion
control, lip sync, effects, virtual try-on, long images, 4.5 Preview's prompt mode (restricted to approved
enterprise accounts) and Kling's older models (v1 to v2.1).

## Costs

Only admins see costs.

- **Administration → Generations** has a **Cost** column. Open a generation to see its **Cost** panel
  with one line per request.
- **Administration → Stats** shows **Cloud spend** for the date range you pick.

Kling prices in its own units, and what a unit costs depends on your plan, so the plugin carries no price
list. Instead, when a finished job reports a charge to your cash balance in US dollars, PotionUI records
that amount, labelled **Reported**. A job paid from a resource pack, or charged in another currency, is
counted with no amount. Your Kling account is the final word on what you were billed.

## Troubleshooting

| What you see | What to do |
|---|---|
| The plugin is enabled, but **Kling AI** is not in the **Engine** list when adding a backend. | Restart PotionUI (see Step 1). |
| Users see "Kling rejected the API key. Check it in Administration, Backends." | The key is wrong, revoked or missing. Open the backend, paste a new **API key** and save. |
| Users see "The Kling resource pack is used up or has expired." or "The Kling account has unpaid charges." | Buy a resource pack or settle the balance in the Kling console. Nothing else needs changing. |
| Users see "Kling does not accept requests from this server's address." | The API key has an IP allowlist that does not include this server. Add the server's public address in the Kling console under **API Keys → Edit**. |
| Users see "This API key may not use this model." | The account has no access to that model. Check it in the Kling console, or pick another model. |
| Users see "Kling's content filter refused this prompt or picture." | Kling's moderation stopped the request, either when it was sent or after it was accepted. As an admin, open the generation in **Administration → Generations**: its **Failure** panel shows Kling's reason. Users never see it. |
| Users see "Kling is rate limiting requests. Try again shortly." | The account already runs as many jobs as its plan allows. PotionUI retries a few times on its own; lower **Parallel jobs** if other apps share the key. |
| A video fails with "The provider did not finish in time." | The backend's **Timeout (seconds)** ran out. Kling may still finish and bill that job. |
| Users see "Kling rejected the request settings." or a message about a picture or the prompt. | A value or picture is outside what the model takes; the message or the Failure panel names it, for example a picture under 300 pixels or a prompt that is too long. |

## Where this comes from

Checked against Kling AI's API documentation on 2026-12-21:

- Authentication, base address, task queries, callbacks and error codes:
  [Authentication](https://kling.ai/document-api/api/get-started/authentication),
  [Error codes](https://kling.ai/document-api/api/get-started/error-codes),
  [Concurrency rules](https://kling.ai/document-api/api/get-started/concurrency-rules).
- Models and request fields: the text to video, image to video and omni video pages of each model under
  [kling.ai/document-api](https://kling.ai/document-api), and the Kling Image 4.0 image generation page.
- Prices (in Kling units): [Pricing](https://kling.ai/document-api/pricing/base/video).

Kling also offers webhooks; PotionUI does not use them and polls instead, so your server needs no address
reachable from the internet. The plugin uses Kling's newer API, where the model is part of the address and
one API key is enough; Kling's older address style with an access key and secret is not used.
