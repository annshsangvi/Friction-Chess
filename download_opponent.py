"""Unified Opponent Game Downloader & Profiler Pipeline.

Fetches public PGN games for a username from both Lichess and Chess.com,
combines them into `{username}_combined.pgn`, and automatically runs the
Phase 1 profiler to update `weakness_profile.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from pgn_profiler import analyze_pgn_files

USER_AGENT = "FrictionChess/1.0 (https://github.com/local/friction-chess)"
PROJECT_ROOT = Path(__file__).resolve().parent


def _http_get_text(url: str, accept: str, timeout: int = 20) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": accept,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="replace")
            return status, body
    except urllib.error.HTTPError as exc:
        return exc.code, ""


def _count_pgn_games(pgn_text: str) -> int:
    if not pgn_text.strip():
        return 0
    return len(re.findall(r'^\[Event\s+"', pgn_text, flags=re.MULTILINE))


def _sanitize_filename(username: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", username.strip())
    return cleaned or "opponent"


def fetch_lichess_pgn(
    username: str,
    *,
    max_games: int | None = 200,
    timeout: int = 25,
) -> tuple[str, int, str | None]:
    """Fetch public games from Lichess in PGN format.

    Returns (pgn_text, game_count, warning_or_none).
    """
    encoded = urllib.parse.quote(username.strip())
    url = f"https://lichess.org/api/games/user/{encoded}?pgnInJson=false&opening=true"
    if max_games is not None and max_games > 0:
        url += f"&max={max_games}"

    try:
        status, body = _http_get_text(url, accept="application/x-chess-pgn", timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return "", 0, f"Lichess network error: {exc}"

    if status == 404:
        return "", 0, f"Lichess: user '{username}' not found."
    if status != 200:
        return "", 0, f"Lichess returned HTTP {status}."

    cleaned = body.strip()
    if not cleaned:
        return "", 0, f"Lichess: no public games found for '{username}'."
    return cleaned, _count_pgn_games(cleaned), None


def fetch_chesscom_pgn(
    username: str,
    *,
    max_archives: int | None = 12,
    timeout: int = 20,
) -> tuple[str, int, str | None]:
    """Fetch public games from Chess.com monthly archives in PGN format.

    Returns (pgn_text, game_count, warning_or_none).
    """
    encoded = urllib.parse.quote(username.strip().lower())
    archives_url = f"https://api.chess.com/pub/player/{encoded}/games/archives"

    try:
        status, body = _http_get_text(archives_url, accept="application/json", timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return "", 0, f"Chess.com network error: {exc}"

    if status == 404:
        return "", 0, f"Chess.com: user '{username}' not found."
    if status != 200:
        return "", 0, f"Chess.com returned HTTP {status}."

    try:
        archive_urls: list[str] = json.loads(body).get("archives", [])
    except json.JSONDecodeError:
        return "", 0, "Chess.com returned invalid JSON for archives."

    if not archive_urls:
        return "", 0, f"Chess.com: no game archives found for '{username}'."

    if max_archives is not None and max_archives > 0:
        archive_urls = archive_urls[-max_archives:]

    chunks: list[str] = []
    for arch_url in archive_urls:
        pgn_url = f"{arch_url.rstrip('/')}/pgn"
        try:
            arch_status, arch_pgn = _http_get_text(
                pgn_url, accept="application/x-chess-pgn", timeout=timeout
            )
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
        if arch_status == 200 and arch_pgn.strip():
            chunks.append(arch_pgn.strip())

    combined = "\n\n".join(chunks).strip()
    if not combined:
        return "", 0, f"Chess.com: no public PGN games found for '{username}'."
    return combined, _count_pgn_games(combined), None


def download_and_profile_opponent(
    username: str,
    *,
    output_dir: Path | str = PROJECT_ROOT,
    profile_filename: str | None = None,
    max_games: int | None = 200,
    max_archives: int | None = 12,
    min_games: int = 1,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Download games from Lichess & Chess.com, save combined PGN, and build profile."""
    clean_user = username.strip()
    if not clean_user:
        raise ValueError("Opponent username cannot be empty.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    if progress_cb:
        progress_cb(f"Downloading from Lichess for '{clean_user}'...")
    lichess_pgn, lichess_count, lichess_warn = fetch_lichess_pgn(
        clean_user, max_games=max_games
    )
    if lichess_warn:
        warnings.append(lichess_warn)

    if progress_cb:
        progress_cb(f"Downloading from Chess.com for '{clean_user}'...")
    chesscom_pgn, chesscom_count, chesscom_warn = fetch_chesscom_pgn(
        clean_user, max_archives=max_archives
    )
    if chesscom_warn:
        warnings.append(chesscom_warn)

    pgn_parts = [p for p in (lichess_pgn, chesscom_pgn) if p]
    if not pgn_parts:
        detail = " | ".join(warnings) if warnings else "No games returned."
        raise ValueError(f"No games found for '{clean_user}'. ({detail})")

    safe_name = _sanitize_filename(clean_user)
    combined_path = out_dir / f"{safe_name}_combined.pgn"
    combined_path.write_text("\n\n".join(pgn_parts) + "\n", encoding="utf-8")

    total_downloaded = lichess_count + chesscom_count
    if progress_cb:
        progress_cb(f"Profiling {total_downloaded} downloaded games...")

    profile = analyze_pgn_files(
        [combined_path],
        target_player=clean_user,
        min_games=min_games,
        source_label=str(combined_path.resolve()),
    )

    resolved_profile_name = profile_filename or f"{safe_name}_profile.json"
    profile_path = out_dir / resolved_profile_name
    profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    if progress_cb:
        progress_cb("Profile updated successfully!")

    return {
        "username": clean_user,
        "pgn_path": str(combined_path.resolve()),
        "profile_path": str(profile_path.resolve()),
        "profile_filename": resolved_profile_name,
        "lichess_games": lichess_count,
        "chesscom_games": chesscom_count,
        "total_games": total_downloaded,
        "games_analyzed": profile["games_analyzed"],
        "warnings": warnings,
        "profile": profile,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download opponent games from Lichess & Chess.com and generate weakness_profile.json."
    )
    parser.add_argument("username", type=str, help="Opponent username on Lichess / Chess.com.")
    parser.add_argument(
        "--max-games",
        type=int,
        default=200,
        help="Max games to fetch from Lichess (default: 200).",
    )
    parser.add_argument(
        "--max-archives",
        type=int,
        default=12,
        help="Max recent monthly archives to fetch from Chess.com (default: 12).",
    )
    parser.add_argument(
        "--min-games",
        type=int,
        default=1,
        help="Minimum games required per ranked weakness bucket (default: 1).",
    )
    args = parser.parse_args()

    result = download_and_profile_opponent(
        args.username,
        max_games=args.max_games,
        max_archives=args.max_archives,
        min_games=args.min_games,
        progress_cb=print,
    )
    print(
        f"Saved {result['total_games']} games "
        f"(Lichess: {result['lichess_games']}, Chess.com: {result['chesscom_games']}) "
        f"to {result['pgn_path']}"
    )
    print(f"Analyzed {result['games_analyzed']} games -> {result['profile_path']}")
    if result["warnings"]:
        print("Notes:", "; ".join(result["warnings"]))


if __name__ == "__main__":
    main()
