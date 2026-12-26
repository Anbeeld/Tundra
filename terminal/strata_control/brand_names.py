"""Public names. Internal protocols and configuration keys stay stable."""

import json
import os
import re
import shutil
from html import escape
from pathlib import Path

# A standalone Terminal bundle owns its manifest even inside another checkout.
_manifest = Path(__file__).with_name("brand.json")
if not _manifest.is_file():
    _manifest = Path(__file__).resolve().parents[2] / "brand" / "brand.json"
_config = json.loads(_manifest.read_text(encoding="utf-8"))
APP_NAME = _config["app_name"]
CLI_PROG = _config["cli_prog"]
ENV_PREFIX = _config["env_prefix"]
LEGACY_ENV_PREFIX = "STRATA_"
REPO_SLUG = _config["repo_slug"]
UPDATE_FEED_URL = _config["update_feed_url"]
API_OWNED_BY = _config["api_owned_by"]
TAGLINE = _config.get("tagline", "")
PALETTE = _config.get("palette", {})
if PALETTE and (
    set(PALETTE) != {"background", "foreground", "accent"}
    or any(not re.fullmatch("#[0-9a-fA-F]{6}", v) for v in PALETTE.values())
):
    raise ValueError("Invalid product colors")
if (
    not re.fullmatch("[a-z][a-z0-9-]*", CLI_PROG)
    or CLI_PROG in ("strata", "mock")
    or not re.fullmatch("[A-Z][A-Z0-9]*_", ENV_PREFIX)
    or ENV_PREFIX == LEGACY_ENV_PREFIX
    or (REPO_SLUG and not re.fullmatch(r"[\w.-]+/[\w.-]+", REPO_SLUG))
    or (UPDATE_FEED_URL and not UPDATE_FEED_URL.startswith("https://"))
    or "niko1221/strata" in (REPO_SLUG + UPDATE_FEED_URL).lower()
):
    raise ValueError("Invalid brand manifest")


def engine_name(value):
    return "strata" if value in (CLI_PROG, "strata") else value


def internal_env(values):
    """Collapse aliases before applying defaults, policy and overrides."""
    result = {k: v for k, v in values.items() if not k.startswith(ENV_PREFIX)}
    result.update(
        {LEGACY_ENV_PREFIX + k[len(ENV_PREFIX) :]: v for k, v in values.items() if k.startswith(ENV_PREFIX)}
    )
    return result


def merge_config(parent, profile, *, update_test=False):
    """The isolated update probe tests the saved settings. Normal launches prefer process overrides."""
    values = internal_env(parent)
    for k, v in internal_env({str(k): str(v) for k, v in profile.items()}).items():
        if not update_test and k.startswith(LEGACY_ENV_PREFIX):
            values.setdefault(k, v)
        else:
            values[k] = v
    return values


def export_env(values):
    result = internal_env(values)
    result.update(
        {
            ENV_PREFIX + k[len(LEGACY_ENV_PREFIX) :]: v
            for k, v in list(result.items())
            if k.startswith(LEGACY_ENV_PREFIX)
        }
    )
    return result


def init_env():
    os.environ.update(internal_env(os.environ))


def render_help(text):
    return re.sub(r"(?<![\\/])\bStrata\b(?![\\/])", lambda m: APP_NAME, text)


def render_index(body):
    # Keep the static file usable outside the server.
    url = "https://github.com/" + REPO_SLUG if REPO_SLUG else "/"
    text = body.decode("utf-8").replace("https://github.com/Niko1221/Strata", url)
    if PALETTE:
        text = text.replace('fill="#10b981"', 'fill="' + PALETTE["accent"] + '"')
    if TAGLINE:
        text = text.replace(
            "</title>", '</title>\n<meta name="description" content="' + escape(TAGLINE) + '">'
        )
    name = escape(APP_NAME)
    return (
        text.replace("Strata on GitHub", name + (" on GitHub" if REPO_SLUG else ""))
        .replace("<title>Strata</title>", f"<title>{name}</title>")
        .replace("<span>strata</span>", f"<span>{name}</span>")
        .encode("utf-8")
    )


def render_tokens(body):
    if not PALETTE:
        return body
    bg, fg, accent = (PALETTE[k] for k in ("background", "foreground", "accent"))
    styles = f"""
:root {{
  --st-accent:{accent};
  --st-accent-ink:{bg};
  --st-accent-hover:color-mix(in srgb, {accent} 88%, white);
  --st-accent-tint:color-mix(in srgb, {accent} 12%, transparent);
  --st-accent-text:color-mix(in srgb, {accent} 68%, {bg});
}}
:root[data-theme="dark"] {{
  --st-bg:{bg};
  --st-ink:{fg};
  --st-accent-text:{accent};
}}
"""
    return body + styles.encode("ascii")


def render_locale(body):
    data = json.loads(body)
    if "header.github" in data:
        data["header.github"] = data["header.github"].replace("Strata", APP_NAME) if REPO_SLUG else APP_NAME
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def package_name(version, target):
    return f"{CLI_PROG}-terminal-{version}-{target}"


def stage_package(root, launchers):
    """Leave the original launchers available for existing integrations."""
    shutil.copy2(_manifest, root / "strata_control" / "brand.json")
    for launcher in launchers:
        original = root / "bin" / launcher
        public = original.with_name(launcher.replace("strata", CLI_PROG, 1))
        shutil.copy2(original, public)
        if launcher == "strata.cmd":
            text = public.read_text(encoding="utf-8")
            override = ENV_PREFIX + "PYTHON"
            public.write_text(text.replace("setlocal\n", "setlocal\n" +
                              f'if defined {override} set "STRATA_PYTHON=%{override}%"\n', 1), encoding="utf-8")
        if launcher == "strata":
            text = public.read_text(encoding="utf-8")
            override = ENV_PREFIX + "PYTHON"
            text = text.replace(
                "set -eu\n",
                "set -eu\n" + 'export STRATA_PYTHON="${' + override + ':-${STRATA_PYTHON:-}}"\n',
                1,
            )
            public.write_text(text, encoding="utf-8")


def package_readme(text, version, target):
    text = text.replace(f"strata-terminal-{version}-{target}", package_name(version, target))
    text = re.sub(r"(?<![.\w-])strata(?=\s|\.cmd)", lambda m: CLI_PROG, text)
    return TAGLINE + "\n\n" + render_help(text)
