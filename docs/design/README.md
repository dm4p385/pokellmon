# Design references

## Livestream overlay (`livestream-overlay.dc.html`)

A mockup for the Step 3b live view, at 1920x1080 for OBS
capture.

The file is the mockup's source in a design-tool format. It does **not** run on
its own: it needs the design tool's `support.js`, and its `{{...}}`, `<sc-for>`
and `<sc-if>` tags are template syntax. Read it as a spec and rebuild the page
in plain HTML, CSS and JavaScript fed by the runner's events:

- **Layout:** the inline styles give exact positions and sizes. Game feed
  1200x800 (240x160 at 5x) in a 12 px bezel at top left; right column 624 px
  wide (NOW, GOAL & PLAN, PARTY, TEXT READ, LAST CALLS); bottom strip under the
  feed (JOURNEY checkpoint ladder, MAP MEMORY fog-of-war grid); top bar with
  logo, LIVE badge, run chips and counters.
- **Data:** the sample values in `renderVals()` show the shape each panel
  needs: subgoals, calls with result chips, checkpoint stops C0 to C14 with H1
  to H5 tags, world-memory cells. Replace them with live events. The game feed
  in the mockup is a drawn placeholder scene; the real page shows the emulator
  frames.
- **Fonts (Google Fonts):** Pixelify Sans (names, numbers), Silkscreen (small
  labels), JetBrains Mono (tool calls). Avoid adding
  downloaded font files to the repo; linking from Google Fonts in the page is
  fine.
- **Colours:** background `#1d1b2f`, panel cream `#fbf6e4`, ink `#2a2440`,
  muted text `#6b6385`, red `#e0483e` (live, error), gold `#f2c14e` (now,
  current), green `#58b04a` (done, ok), blue `#4aa3df` (info, interrupted),
  lilac `#b79cf0` (planner triggers).
- **Panels:** 4 px ink border, 10 px radius, inner cream and `#e2d6b0` inset
  rings, a 5 px dark drop shadow, and a coloured tab overlapping the top edge.
- **States:** a `thinking` state (text box over the feed: "QWEN IS THINKING ·
  GAME RUNNING · 2.1s") and a running-tool state (progress bar with the frame
  count). Per D16 the game keeps running while the model thinks.
- **Do not** use official game artwork, logos or sprites in the overlay.
