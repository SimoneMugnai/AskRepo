"""Start the local portfolio chat. Press Ctrl+C to stop the processes started here."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import httpx

from backend.answers import DEFAULT_CHAT_MODEL
from backend.embeddings import LocalEmbedder
from backend.github.client import GitHubClient
from backend.portfolio import ingest_public_profile
from backend.retrieval import SearchIndex

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache/phase2-embeddings"


def _wait(url: str, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 90
    with httpx.Client(timeout=2, trust_env=False) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("A local service stopped during startup. Check data/cache/app logs.")
            try:
                if client.get(url).is_success:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
    raise RuntimeError(f"The local service did not become ready at {url}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="SimoneMugnai")
    parser.add_argument("--index", type=Path, default=ROOT / "data/processed/portfolio.sqlite3")
    parser.add_argument("--refresh", action="store_true", help="Reingest the profile before starting chat")
    parser.add_argument("--portable", action="store_true", help="Run the cached llama.cpp models")
    parser.add_argument("--chat-model", default=os.getenv("ASKREPO_CHAT_MODEL", DEFAULT_CHAT_MODEL))
    parser.add_argument("--runtime", type=Path, default=CACHE / "llama-b13368/llama-server.exe")
    parser.add_argument("--embedding-weights", type=Path, default=CACHE / "nomic-embed-text-v1.5.Q4_K_M.gguf")
    parser.add_argument("--chat-weights", type=Path)
    args = parser.parse_args()
    portable_models = {
        "qwen2.5-coder:3b": CACHE / "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        "qwen3:0.6b": CACHE / "Qwen3-0.6B-Q8_0.gguf",
    }
    if args.portable and args.chat_weights is None:
        args.chat_weights = portable_models.get(args.chat_model)
        if args.chat_weights is None:
            parser.error("Provide --chat-weights for this portable model name.")
    processes = []
    environment = {
        **os.environ,
        "ASKREPO_INDEX": str(args.index.resolve()),
        "ASKREPO_API_URL": "http://127.0.0.1:8000",
        "ASKREPO_CHAT_MODEL": args.chat_model,
    }
    environment.pop("GITHUB_TOKEN", None)
    environment.pop("GH_TOKEN", None)
    logs = ROOT / "data/cache/app"
    logs.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        def start(name: str, command: list[str], url: str) -> subprocess.Popen:
            with httpx.Client(timeout=1, trust_env=False) as client:
                try:
                    response = client.get(url)
                except httpx.HTTPError:
                    response = None
                if response is not None:
                    raise RuntimeError(f"A service is already listening at {url}.")
            log = stack.enter_context((logs / f"{name}.log").open("w", encoding="utf-8"))
            process = subprocess.Popen(
                command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            processes.append(process)
            _wait(url, process)
            return process

        try:
            if args.portable:
                for path in (args.runtime, args.embedding_weights, args.chat_weights):
                    if not path.is_file():
                        raise RuntimeError(f"Portable model asset is missing: {path}")
                environment.update({
                    "ASKREPO_EMBEDDING_URL": "http://127.0.0.1:18081",
                    "ASKREPO_EMBEDDING_MODEL": "nomic-embed-text",
                    "ASKREPO_CHAT_URL": "http://127.0.0.1:18082",
                    "ASKREPO_CHAT_MODEL": args.chat_model,
                })
                common = [
                    "--host", "127.0.0.1", "--threads", "4", "--n-gpu-layers", "0",
                    "--cache-ram", "0", "--ctx-checkpoints", "0",
                ]
                start("embeddings", [
                    str(args.runtime), "--model", str(args.embedding_weights), *common,
                    "--embedding", "--pooling", "mean", "--alias", "nomic-embed-text",
                    "--port", "18081", "--ctx-size", "2048", "--parallel", "1",
                    "--batch-size", "2048", "--ubatch-size", "2048",
                ], "http://127.0.0.1:18081/health")
                start("chat-model", [
                    str(args.runtime), "--model", str(args.chat_weights), *common,
                    "--alias", args.chat_model, "--port", "18082",
                    "--ctx-size", "8192",
                    "--parallel", "1", "--jinja",
                ], "http://127.0.0.1:18082/health")

            if args.refresh or not args.index.is_file():
                print(f"Indexing public repositories for {args.profile}...", flush=True)
                with GitHubClient() as client:
                    portfolio = ingest_public_profile(client, args.profile)
                payload = asdict(portfolio)
                snapshot = ROOT / "data/raw/portfolio.json"
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                with LocalEmbedder(
                    model=environment.get("ASKREPO_EMBEDDING_MODEL", "nomic-embed-text"),
                    base_url=environment.get("ASKREPO_EMBEDDING_URL", "http://127.0.0.1:11434"),
                ) as embedder, SearchIndex(portfolio.sources, embedder=embedder) as index:
                    index.save(args.index)
                    print(f"Indexed {len(portfolio.snapshots)} repositories and {index.chunk_count} chunks.", flush=True)
            else:
                with SearchIndex.open(args.index) as index:
                    owners = {
                        item["repository"].split("/", 1)[0].casefold()
                        for item in index.summary["repositories"]
                    }
                    if args.profile.casefold() not in owners:
                        raise RuntimeError("The saved index belongs to another profile. Use --refresh or a different --index.")
            start("api", [
                sys.executable, "-m", "uvicorn", "backend.api:app",
                "--host", "127.0.0.1", "--port", "8000",
            ], "http://127.0.0.1:8000/health")
            ui = start("ui", [
                sys.executable, "-m", "streamlit", "run", "frontend/app.py",
                "--server.address", "127.0.0.1", "--server.port", "8501",
                "--server.headless", "true", "--browser.gatherUsageStats", "false",
            ], "http://127.0.0.1:8501/_stcore/health")
            print("AskRepo is ready at http://127.0.0.1:8501. Press Ctrl+C to stop.", flush=True)
            while ui.poll() is None:
                if any(process.poll() is not None for process in processes):
                    raise RuntimeError("A local service stopped. Check data/cache/app logs.")
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        except (RuntimeError, OSError, ValueError, sqlite3.Error, httpx.HTTPError) as error:
            parser.exit(1, f"error: {error}\n")
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


if __name__ == "__main__":
    main()
