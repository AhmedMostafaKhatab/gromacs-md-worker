#!/usr/bin/env python3
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

COLORS = {
    "start": 0x3498DB,
    "resume": 0xF39C12,
    "sync": 0x1ABC9C,
    "complete": 0x2ECC71,
    "error": 0xE74C3C,
}
EMOJIS = {"start": "▶️", "resume": "🔄", "sync": "🔁", "complete": "✅", "error": "🚨"}


def field(name, value, inline=False):
    return {"name": name, "value": str(value), "inline": inline}


def main():
    webhook = os.environ.get("DISCORD_WEBHOOK", "").strip()
    if not webhook:
        return 0
    event = os.environ.get("NOTIFY_EVENT", "start")
    repo = os.environ.get("HF_REPO", "")
    subdir = os.environ.get("HF_SUBDIR", "").strip("/")
    org = os.environ.get("SALAD_ORG", "saladiddw")
    project = os.environ.get("SALAD_PROJECT", "default")
    group = os.environ.get("SALAD_GROUP", "gromacs-md-bench")
    hf_url = f"https://huggingface.co/datasets/{repo}/tree/main/{subdir}" if repo else ""
    portal_url = f"https://portal.salad.com/organizations/{org}/projects/{project}/containers/{group}"
    title = os.environ.get("NOTIFY_TITLE", f"{EMOJIS.get(event, 'ℹ️')} GROMACS MD Worker")
    description = os.environ.get("NOTIFY_DESCRIPTION", "")
    links = []
    if hf_url:
        links.append(f"[HF results]({hf_url})")
    links.append(f"[Salad portal]({portal_url})")
    if links:
        description = (description + "\n\n" if description else "") + " · ".join(links)
    fields = []
    values = [
        ("GPU", os.environ.get("GPU_NAME"), True),
        ("CPU & Threads", f"{os.environ.get('CPU_NAME', 'unknown')} ({os.environ.get('THREADS', '?')} threads)", True),
        ("Node / Machine ID", os.environ.get("NODE_ID", "unknown"), True),
        ("Job / Subdir", f"{os.environ.get('DEFFNM', 'md')} / {subdir or 'unknown'}", True),
        ("Mode", os.environ.get("NOTIFY_MODE", "Production"), True),
        ("Performance", os.environ.get("NOTIFY_PERFORMANCE", "pending"), True),
        ("Progress", os.environ.get("NOTIFY_PROGRESS", "pending"), True),
        ("Self-Stop", os.environ.get("NOTIFY_SELF_STOP", "pending"), True),
    ]
    for name, value, inline in values:
        if value:
            fields.append(field(name, value, inline))
    embed = {
        "title": title,
        "description": description,
        "color": COLORS.get(event, COLORS["start"]),
        "fields": fields,
        "author": {"name": "SaladCloud · GROMACS MD Worker"},
        "footer": {"text": "SaladCloud · GROMACS 2025.5 · CUDA 12.8"},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    payload = {"embeds": [embed]}
    if hf_url:
        payload["components"] = [{"type": 1, "components": [
            {"type": 2, "style": 5, "label": "HF Results", "url": hf_url},
            {"type": 2, "style": 5, "label": "Salad Portal", "url": portal_url},
        ]}]
    data = json.dumps(payload).encode()
    request = urllib.request.Request(webhook, data=data, headers={"Content-Type": "application/json", "User-Agent": "gromacs-md-worker"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            response.read()
        return 0
    except urllib.error.HTTPError as exc:
        if exc.code != 400 or "components" not in payload:
            print(f"Discord notify failed with HTTP {exc.code}", file=sys.stderr)
            return 1
        fallback = urllib.request.Request(webhook, data=json.dumps({"embeds": [embed]}).encode(), headers={"Content-Type": "application/json", "User-Agent": "gromacs-md-worker"})
        try:
            with urllib.request.urlopen(fallback, timeout=20) as response:
                response.read()
            print("Discord link buttons rejected; sent embed links fallback", file=sys.stderr)
            return 0
        except Exception as fallback_exc:
            print(f"Discord notify fallback failed: {type(fallback_exc).__name__}", file=sys.stderr)
            return 1
    except Exception as exc:
        print(f"Discord notify failed: {type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
