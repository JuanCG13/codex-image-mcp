# codex-image-mcp

An MCP server that generates images (game sprites, concept art, icons) with **your ChatGPT
plan** through the official [Codex CLI](https://github.com/openai/codex). It needs no API key
and has no per-image billing: each image counts against your plan's Codex usage limits.

It runs `codex exec` headless and lets Codex's built-in image tool (gpt-image) draw. Then it
picks up the PNG Codex saves under `$CODEX_HOME/generated_images/<thread>/` and writes it where
you asked. Optionally it keys out a flat background, trims and downscales the image for sprites.

> Unofficial. It only drives the Codex CLI you installed and signed in to; it never reads or
> sends your tokens anywhere. Codex behaviour can change between versions.

## Quick start for teammates (OpenRouter, no ChatGPT plan needed)

You need [`uv`](https://docs.astral.sh/uv/) and an [OpenRouter](https://openrouter.ai) account
with a little credit (about $0.01 per image). Then run:

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/JuanCG13/codex-image-mcp/main/scripts/setup-openrouter.sh)
```

The script shows where to create the key, asks for it (hidden), checks it with OpenRouter and
saves it in `~/.config/codex-image-mcp/config.env`, readable only by you. It can make OpenRouter
your default provider and register the server in Claude Code. Restart Claude Code and ask for a
sprite. Run the script again to replace the key.

On Windows, create `%USERPROFILE%\.config\codex-image-mcp\config.env` by hand with these lines:

```
OPENROUTER_API_KEY=sk-or-...
CODEX_IMAGE_PROVIDER=openrouter
```

Keep the key out of git, chat and shared configs. Give it a credit limit when you create it.

## Requirements

- Codex CLI on `PATH` (or set `CODEX_BIN`), signed in with a **paid** ChatGPT plan (Plus, Pro,
  Business...). The image tool is not offered on free accounts.
- [`uv`](https://docs.astral.sh/uv/) (or any Python ≥ 3.10 environment).

Sign in with a device code if you have no browser on the machine:

```bash
codex login --device-auth
```

## Install

Claude Code:

```bash
claude mcp add -s user codex-image -- uvx --from git+https://github.com/JuanCG13/codex-image-mcp codex-image-mcp
```

Any other MCP client (stdio):

```json
{
  "mcpServers": {
    "codex-image": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/JuanCG13/codex-image-mcp", "codex-image-mcp"]
    }
  }
}
```

## Tools

| Tool | What it does |
| --- | --- |
| `generate_image` | One image to `output_path` (`.png`). Accepts `reference_images` to follow a character design or palette. |
| `generate_images` | Several jobs in parallel (`concurrency`, default 3), for example every pose of a sprite set. One result per job, in order. |
| `edit_image` | Changes only a region (`box` or `mask_path`) of an existing image. Everything outside it stays pixel-identical. |
| `normalize_frames` | Makes generated frames one consistent set: same body size, feet baseline and palette as a reference. Local and instant. |
| `login_status` | Whether an account is signed in, with its email and plan (`plus`, `pro`...). |
| `start_device_login` | Signs an account in with a device code (`account`, default `"default"`); returns the URL and one-time code. |
| `list_accounts` | The signed-in accounts, with email and plan. |
| `account_usage` | Each account's 5-hour and weekly usage, when it resets, and its rate-limit reset credits. |
| `use_rate_limit_reset` | Redeems one reset credit of an account, which restarts its usage windows. |
| `remove_account` | Signs out and deletes an added account. |

Shared options:

- `chroma_key` (e.g. `"#FF00FF"`): makes that flat background transparent. gpt-image cannot
  output transparency, so ask for exactly that background colour in the prompt.
- `tolerance` (default 60): RGB distance counted as background.
- `trim`: crops the image to the subject.
- `max_size`: downscales with nearest neighbour so the longest side fits, which keeps pixel art crisp.
- `overwrite`: existing files are kept unless this is true.
- `reasoning_effort` (default `low`): how long Codex thinks before calling the tool.

The untouched original stays at `raw_path` in the result. Each result also reports
`width`, `height` and Codex token `usage`.

### Example: a sprite

```json
{
  "prompt": "Side-view pixel-art sprite of a stocky coal miner mid pickaxe swing, 16-bit style, full body, centered, on a flat pure magenta (#FF00FF) background",
  "output_path": "/abs/path/assets/miner_swing.png",
  "chroma_key": "#FF00FF",
  "trim": true,
  "max_size": 96
}
```

### Editing a region

Codex's built-in image tool has no mask: every edit redraws the whole picture, so the parts
you wanted kept drift (proportions, colours, details). `edit_image` makes edits safe:

1. It sends Codex the original (upscaled when small, transparent areas shown on `background`)
   and a black-and-white mask of the region, and asks for that change only.
2. It searches the scale and offset that best overlay the result on the original outside the
   region, so a re-framed or resized result still lines up.
3. It copies only the region's pixels from the result. Outside the region the output is the
   original, byte for byte, alpha included. Inside, the background colour is keyed back to
   transparency when the original had any.

```json
{
  "image_path": "/abs/path/assets/miner.png",
  "prompt": "Give the miner a red helmet lamp",
  "box": [20, 0, 60, 24],
  "output_path": "/abs/path/assets/miner_lamp.png"
}
```

The result includes `alignment` (`scale`: generated px per original px, `origin`, `error`: the
mean RGB difference outside the region) and a `warning` when the result matched poorly.

### Making frames a consistent set

Each generation is independent, so frames of one animation come back at different sizes and
positions, with slightly different colours. `normalize_frames` fixes that deterministically:

- **Scale:** every frame is resized so the character's body area matches the reference's. Area,
  unlike height, barely changes when the character crouches, leans or lunges. Thin parts such
  as a pick handle (under ~4% of the figure's size) are left out of the measure.
- **Anchor:** frames are placed on one shared canvas with the same feet baseline and the same
  centre, taken from the feet rows. The result reports that `anchor` point for the sprite offset.
- **Palette:** colours snap to up to `palette_size` (default 32) of the reference's own colours.
  They are picked farthest-first from the most common colour, so a small lamp glow or eye
  highlight wins a place over many near-identical shades. `0` keeps the generated colours. Alpha becomes fully opaque or transparent.

```json
{
  "frame_paths": ["/abs/gen/windup.png", "/abs/gen/strike.png"],
  "reference_path": "/abs/path/assets/miner_idle.png",
  "output_dir": "/abs/path/assets/miner_combat"
}
```

## Several accounts and reset credits

Every ChatGPT account has its own Codex usage limits. Add more accounts and the server
spreads work across them:

1. `start_device_login` with a new name, e.g. `{"account": "alt1"}`. Each added account gets
   its own Codex home under `~/.local/share/codex-image-mcp/accounts/<name>/`
   (`CODEX_IMAGE_ACCOUNTS_DIR` to move it) holding only that login. `"default"` is your own
   `~/.codex` login.
2. Generate as usual. With `account` unset, the default account is tried first; an account
   that hits its usage limit is skipped until it resets and the job runs on the next one.
   Each result names the `account` used. Pass `account` to pin one.
3. When every account is limited, the job fails with an error that says so. `account_usage`
   shows when each account resets and the reset credits it has earned (Codex grants
   occasional "Full reset (Weekly + 5 hr)" credits). `use_rate_limit_reset` redeems one,
   the one that expires first unless you pass `credit_id`.

Resetting is irreversible, so `use_rate_limit_reset` refuses while the account still has
usage left unless you pass `force: true`. Usage and resets go through the official
`codex app-server` (`account/rateLimits/read`, `account/rateLimitResetCredit/consume`);
tokens never leave Codex.

## OpenRouter provider

Pass `provider: "openrouter"` (or set `CODEX_IMAGE_PROVIDER=openrouter`) to generate through the
[OpenRouter images API](https://openrouter.ai/docs) instead of Codex. You pay per image, and it
uses none of your ChatGPT plan's limits. The easiest setup is
[the teammate script](#quick-start-for-teammates-openrouter-no-chatgpt-plan-needed). Settings are
read from the environment first, then from the config file (`$CODEX_IMAGE_CONFIG` overrides its
path): `OPENROUTER_API_KEY`, `OPENROUTER_IMAGE_MODEL` and `CODEX_IMAGE_PROVIDER`.

- The default model is `black-forest-labs/flux-3-image-klein`. It takes about 5-10 s and costs
  about $0.009 per image. Change it with `model` or `OPENROUTER_IMAGE_MODEL`.
- `reference_images` are sent as image inputs (image-to-image, up to 10), so a character sheet
  keeps its look across poses.
- `aspect_ratio` (`"1:1"`, `"16:9"`, ...), `resolution` (`"768"`, `"1K"`, `"2K"`, `"4K"`) and
  `seed` are passed on. The result reports `model` and `cost_usd`. The untouched image is kept
  under `~/.cache/codex-image-mcp/openrouter/` (or `CODEX_IMAGE_OPENROUTER_DIR`).
- Flux rarely hits an exact background colour. Use `chroma_key: "auto"`, which keys out the
  colour found on the image's border.
- `edit_image` works too. Only the masked region is taken from the result.

## Cost and speed

- About 30–60 s per image. `generate_images` runs them in parallel.
- Every tool runs Codex in a lean home of its own, `~/.cache/codex-image-mcp/codex-home`
  (override with `CODEX_IMAGE_LEAN_HOME`). It shares only your login: `auth.json` is a symlink to
  the real one, so your global `AGENTS.md`, skills, memories and history never reach the prompt.
  Measured on one image with one reference: about 135k input tokens with the full home, 30k lean. Pass `lean_context: false` to use
  your full Codex home instead.
- If Codex refreshes the login by replacing `auth.json` instead of writing through the symlink,
  the new tokens are copied back to the real file and the link is restored after the run. When
  there is no `auth.json` (for example credentials kept in the OS keyring), the full home is used.
- Reference images cost far more than the text: each one adds tens of thousands of input tokens.
  Pass only the references the image needs.
- The server runs Codex with `--ignore-user-config` and with apps, plugins, the browser and
  multi-agent turned off, so the request goes straight to the image tool and a model pinned in
  your config cannot break it.

## Development

```bash
uv run --with pillow python -m unittest discover -s tests
```

The tests use `tests/fake_codex.py` in place of the real CLI, so they spend no quota.

## License

MIT
