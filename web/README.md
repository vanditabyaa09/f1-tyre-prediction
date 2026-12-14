# F1 Tyre Lab — website

Next.js 16 (App Router, TypeScript, Tailwind 4), built as a **static export**:
`npm run build` writes a plain HTML/CSS/JS site to `out/` that Netlify or Render
serve with no server.

## Data

The model's results live in `public/data/`, written by the Python project:

```bash
cd ..                      # project root
python -m src.export_web   # -> web/public/data (41 races, ~1.7 MB)
```

| File | Contents |
|---|---|
| `races/index.json` | one entry per race: name, laps, pit loss, best plans, winner |
| `races/<slug>.json` | predicted lap-time table + real strategies for one race |
| `model.json` | accuracy, wear rates, circuit wear, degradation curves |
| `backtest.json` | 2024 backtest: model's choice vs the real winner |

The strategy search runs in the browser (`src/lib/strategy.ts`, a port of
`src/strategy.py`); every race is searched in a few milliseconds.

## Commands

```bash
npm install
npm run dev        # http://localhost:3000
npm test           # browser search vs Python results, all 41 races (Node >= 23.6)
npm run lint
npm run typecheck
npm run build      # static site -> out/
```

## Style

Direction C, "engineering blueprint": drafting-paper grid, navy ink `#0F2740`,
safety orange `#E2571C` (`#B8410E` for small text), IBM Plex Sans Condensed and
IBM Plex Mono. Tokens are in `src/app/globals.css` (`bg-paper`, `text-ink`,
`border-rule`, `text-accent-text`, `font-mono`, …).
