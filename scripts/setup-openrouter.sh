#!/usr/bin/env bash
# Sets up codex-image-mcp to generate images through OpenRouter.
# It asks for your OpenRouter API key, checks it, saves it in a private config file that the
# MCP server reads, and can register the server in Claude Code. Your key never goes into the
# Claude config or into a command line.
#
# Run it from a clone:          bash scripts/setup-openrouter.sh
# Or without cloning the repo:  bash <(curl -fsSL https://raw.githubusercontent.com/JuanCG13/codex-image-mcp/main/scripts/setup-openrouter.sh)
#
# The key is saved in ${CODEX_IMAGE_CONFIG:-~/.config/codex-image-mcp/config.env}. Run the script
# again to replace it.
set -euo pipefail

CONFIG_FILE="${CODEX_IMAGE_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/codex-image-mcp/config.env}"
API_URL="${OPENROUTER_BASE_URL:-https://openrouter.ai/api/v1}"
REPO="git+https://github.com/JuanCG13/codex-image-mcp"

# Asks for one value until it is not empty. Pass "yes" as the third argument to hide what is typed.
ask() {
  local name="$1" label="$2" secret="${3:-no}" value=""
  while [[ -z "$value" ]]; do
    if [[ "$secret" == "yes" ]]; then
      read -r -s -p "$label: " value
      echo
    else
      read -r -p "$label: " value
    fi
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    [[ -z "$value" ]] && echo "  This value is required."
  done
  printf -v "$name" '%s' "$value"
}

# Prints one value from the config file, or nothing when it is missing.
read_config() {
  grep "^${1}=" "$CONFIG_FILE" 2>/dev/null | head -n 1 | cut -d= -f2- || true
}

# Adds or replaces one line in the config file, keeping the other lines and the file private.
set_config() {
  local name="$1" value="$2" tmp
  mkdir -p "$(dirname "$CONFIG_FILE")"
  chmod 700 "$(dirname "$CONFIG_FILE")"
  tmp="$(mktemp "${CONFIG_FILE}.XXXXXX")"
  chmod 600 "$tmp"
  if [[ -f "$CONFIG_FILE" ]]; then
    grep -v "^${name}=" "$CONFIG_FILE" > "$tmp" || true
  fi
  printf '%s=%s\n' "$name" "$value" >> "$tmp"
  mv "$tmp" "$CONFIG_FILE"
}

# Checks the key against OpenRouter. The key goes through an environment variable, never argv.
# Prints the key's label and remaining credit; returns 1 for a rejected key, 2 when unreachable.
check_key() {
  if ! command -v python3 >/dev/null 2>&1; then
    echo "  python3 not found; skipping the online check."
    return 0
  fi
  OR_KEY="$1" OR_URL="$API_URL" python3 -I - <<'PY'
import json, os, sys, urllib.error, urllib.request
req = urllib.request.Request(os.environ["OR_URL"].rstrip("/") + "/key",
                             headers={"Authorization": "Bearer " + os.environ["OR_KEY"]})
try:
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.load(r).get("data") or {}
except urllib.error.HTTPError as e:
    print(f"  OpenRouter rejected the key (HTTP {e.code}).")
    sys.exit(1)
except Exception as e:
    print(f"  Could not reach OpenRouter: {e}")
    sys.exit(2)
left = data.get("limit_remaining")
print(f"  Key accepted: {data.get('label') or 'unnamed key'}, "
      + (f"${left:.2f} of credit left on this key." if isinstance(left, (int, float))
         else "no credit limit on this key."))
PY
}

echo "codex-image-mcp: OpenRouter setup"
echo
echo "1. Open https://openrouter.ai/settings/keys and click \"Create API key\"."
echo "   Give it a name (e.g. \"sprites\") and a credit limit, e.g. \$5 (about 500 images)."
echo "   The key is shown only once, so copy it before closing the dialog."
echo "2. Add credit at https://openrouter.ai/settings/credits if your account has none."
echo

if [[ -n "$(read_config OPENROUTER_API_KEY)" ]]; then
  read -r -p "A key is already saved in $CONFIG_FILE. Replace it? [y/N] " replace
  if [[ ! "$replace" =~ ^[Yy]$ ]]; then
    echo "Kept the saved key."
    KEY=""
  fi
fi

if [[ -z "$(read_config OPENROUTER_API_KEY)" || "${replace:-}" =~ ^[Yy]$ ]]; then
  while true; do
    ask KEY "Paste your OpenRouter API key (sk-or-..., hidden)" yes
    if [[ "$KEY" != sk-or-* ]]; then
      echo "  That is not an OpenRouter API key; they start with sk-or-."
      continue
    fi
    status=0
    check_key "$KEY" || status=$?
    if [[ "$status" == 1 ]]; then
      echo "  Paste another key, or press Ctrl+C to stop."
      continue
    fi
    if [[ "$status" == 2 ]]; then
      read -r -p "  Save it anyway? [y/N] " anyway
      [[ "$anyway" =~ ^[Yy]$ ]] || continue
    fi
    break
  done
  set_config OPENROUTER_API_KEY "$KEY"
  unset KEY
  echo "Saved the key in $CONFIG_FILE (readable only by you)."
fi

echo
echo "Without a provider, the MCP uses Codex, which needs a paid ChatGPT plan."
read -r -p "Use OpenRouter for every image by default? [Y/n] " default
if [[ ! "$default" =~ ^[Nn]$ ]]; then
  set_config CODEX_IMAGE_PROVIDER openrouter
  echo "Saved: OpenRouter is the default provider."
else
  set_config CODEX_IMAGE_PROVIDER codex
  echo "Saved: Codex stays the default; ask for provider \"openrouter\" when you want it."
fi

echo
if ! command -v uvx >/dev/null 2>&1; then
  echo "uv is not installed. Install it, then run this script again to register the server:"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
elif ! command -v claude >/dev/null 2>&1; then
  echo "Claude Code was not found. Register the server in your MCP client with:"
  echo "  command: uvx   args: --from $REPO codex-image-mcp"
elif claude mcp get codex-image >/dev/null 2>&1; then
  echo "The codex-image server is already registered in Claude Code."
else
  read -r -p "Register the codex-image server in Claude Code for your user? [Y/n] " register
  if [[ ! "$register" =~ ^[Nn]$ ]]; then
    if claude mcp add -s user codex-image -- uvx --from "$REPO" codex-image-mcp; then
      echo "Registered."
    else
      echo "Registering failed. Retry with:" >&2
      echo "  claude mcp add -s user codex-image -- uvx --from $REPO codex-image-mcp" >&2
    fi
  fi
fi

echo
echo "Done. Restart Claude Code (or your MCP client), then ask for example:"
echo "  \"Generate a 16-bit pixel art robot sprite, side view, on a flat magenta background,"
echo "   with chroma_key auto and trim, and save it to ./sprites/robot.png\""
