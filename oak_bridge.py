#!/usr/bin/env python3
"""
Luxonis OAK-D Lite Local Companion Bridge CLI.

Runs the local USB/DepthAI hardware bridge on loopback (default 127.0.0.1:8765)
with CORS, Chrome Private Network Access (PNA) headers, and a pairing token so
a statically hosted web frontend (GitHub Pages, Cloudflare Pages, Netlify, etc.)
can securely stream and control a locally connected OAK-D Lite.

Examples:
    ./oak_bridge.py
    ./oak_bridge.py --frontend-url https://your-user.github.io/oak-lite/ --open
    ./oak_bridge.py --port 8765 --allow-origin https://oak.example.com
"""

import argparse
import os
import secrets
import threading
import time
import urllib.request
import webbrowser

from oak_worker import DEFAULT_AI_MODEL
from web_server import (
    build_launch_url,
    configure_bridge,
    install_log_redaction,
    manager,
    run_server,
)


def _open_when_ready(health_url: str, target_url: str, timeout_sec: float = 5.0):
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=0.5) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.15)
    webbrowser.open(target_url)


def _is_container_env() -> bool:
    """Detect ChromeOS Crostini or Docker where host browsers cross a VM/container boundary."""
    return os.path.exists("/dev/.cros_milestone") or os.path.exists("/.dockerenv")


def main():
    default_host = "0.0.0.0" if _is_container_env() else "127.0.0.1"
    parser = argparse.ArgumentParser(
        description="Luxonis OAK-D Lite Local Companion Bridge for Hosted Web Frontends"
    )
    parser.add_argument(
        "--host",
        default=default_host,
        help=f"Bind host (default: {default_host})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind port (default: 8765)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("OAK_BRIDGE_TOKEN"),
        help="Custom pairing token (default: auto-generated random token)",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable pairing token requirement (not recommended for public browsing)",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        help="Allowed hosted frontend origin(s), repeatable or comma-separated",
    )
    parser.add_argument(
        "--frontend-url",
        default=os.environ.get("OAK_FRONTEND_URL"),
        help="Hosted frontend URL (auto-allowlisted and used for #bridge=...&token=... launch link)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the hosted --frontend-url (or local UI if --serve-ui) in the browser",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OAK_AI_MODEL", DEFAULT_AI_MODEL),
        help=f"Spatial AI model Zoo slug or local RVC2 NNArchive path (default: {DEFAULT_AI_MODEL})",
    )
    parser.add_argument(
        "--serve-ui",
        action="store_true",
        help="Also serve the bundled frontend/ UI directly at /",
    )
    args = parser.parse_args()

    try:
        manager.set_ai_model(args.model)
    except ValueError as exc:
        parser.error(str(exc))

    if args.no_auth:
        token = None
    else:
        token = (args.token or "").strip() or secrets.token_urlsafe(24)

    env_origins = os.environ.get("OAK_BRIDGE_ALLOW_ORIGINS", "")
    origins = list(args.allow_origin) + ([env_origins] if env_origins else [])

    cfg = configure_bridge(
        mode="bridge",
        token=token,
        allow_origins=origins,
        serve_ui=bool(args.serve_ui),
        frontend_url=args.frontend_url,
    )

    connect_host = "localhost" if args.host in ("0.0.0.0", "::", "127.0.0.1") else args.host
    bridge_url = f"http://{connect_host}:{args.port}"
    health_url = f"http://127.0.0.1:{args.port}/api/health"
    launch_url = None
    if cfg["frontend_url"]:
        launch_url = build_launch_url(cfg["frontend_url"], bridge_url, cfg["token"])
    elif args.serve_ui:
        launch_url = build_launch_url(f"{bridge_url}/", bridge_url, cfg["token"])

    print("=" * 72)
    print("  Luxonis OAK-D Lite — Local Companion Bridge")
    print("=" * 72)
    print(f"  Bridge URL:     {bridge_url}")
    print(f"  Health Check:   {health_url}")
    print(f"  AI Model:       {manager.ai_model}")
    if cfg["token"]:
        print(f"  Pairing Token:  {cfg['token']}")
    else:
        print("  Pairing Token:  DISABLED (--no-auth)")

    if cfg["allow_origins"]:
        print(f"  Allowed CORS:   {', '.join(cfg['allow_origins'])} (+ localhost)")
    elif cfg["token"]:
        print("  Allowed CORS:   Any hosted origin (protected by pairing token)")
    else:
        print("  Allowed CORS:   localhost only (pass --allow-origin to add a hosted origin)")

    if launch_url:
        print("-" * 72)
        print("  One-Click Launch URL (token stays in #fragment, never sent to host):")
        print(f"  {launch_url}")
    else:
        print("-" * 72)
        print("  Tip: pass --frontend-url https://your-hosted-app/ --open to auto-pair.")
    print("=" * 72)

    if args.open:
        if launch_url:
            threading.Thread(
                target=_open_when_ready,
                args=(health_url, launch_url),
                daemon=True,
            ).start()
        else:
            print("  Warning: --open requested without --frontend-url or --serve-ui.")

    install_log_redaction()
    run_server(args.host, args.port)


if __name__ == "__main__":
    main()
