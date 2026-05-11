#!/usr/bin/env python3
"""Tiny CLI wrapper for a Kokoro FastAPI/OpenAI-compatible TTS server.

Designed for Hermes custom command TTS providers, e.g.:
  kokoro_server_tts.py --input-file {input_path} --output-file {output_path} \
      --voice {voice} --speed {speed} --response-format {format}
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.error
import urllib.request

SUPPORTED_FORMATS = {"mp3", "opus", "aac", "flac", "wav", "pcm"}
EXTENSION_TO_FORMAT = {
    ".mp3": "mp3",
    ".opus": "opus",
    ".ogg": "opus",
    ".oga": "opus",
    ".aac": "aac",
    ".m4a": "aac",
    ".flac": "flac",
    ".wav": "wav",
    ".pcm": "pcm",
    ".raw": "pcm",
}


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        raise SystemExit(f"{name} must be a number, got {value!r}")


def _infer_format(output_file: str | None, explicit: str | None) -> str:
    if explicit:
        fmt = explicit.lower().lstrip(".")
    elif os.environ.get("KOKORO_TTS_FORMAT"):
        fmt = os.environ["KOKORO_TTS_FORMAT"].lower().lstrip(".")
    elif output_file:
        fmt = EXTENSION_TO_FORMAT.get(Path(output_file).suffix.lower(), "mp3")
    else:
        fmt = "mp3"

    if fmt not in SUPPORTED_FORMATS:
        allowed = ", ".join(sorted(SUPPORTED_FORMATS))
        raise SystemExit(f"Unsupported response format {fmt!r}; choose one of: {allowed}")
    return fmt


def _speech_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/audio/speech"):
        return base
    return f"{base}/audio/speech"


def _read_input(args: argparse.Namespace) -> str:
    if args.input is not None:
        return args.input
    if args.input_file:
        return Path(args.input_file).read_text(encoding=args.encoding)
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("Provide --input, --input-file, or pipe text on stdin")


def _write_output(path: str, data: bytes) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=str(output.parent))
    try:
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, output)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _summarize_http_error(err: urllib.error.HTTPError) -> str:
    try:
        body = err.read().decode("utf-8", errors="replace")
    except Exception:
        body = ""
    if len(body) > 4000:
        body = body[:4000] + "..."
    return f"HTTP {err.code} from Kokoro TTS server: {body or err.reason}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate speech using a Kokoro FastAPI /v1/audio/speech endpoint."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("KOKORO_TTS_BASE_URL", "http://localhost:8880/v1"),
        help="OpenAI-compatible API base URL, or full /audio/speech URL. Default: %(default)s",
    )
    parser.add_argument("--model", default=os.environ.get("KOKORO_TTS_MODEL", "kokoro"))
    parser.add_argument("--voice", default=os.environ.get("KOKORO_TTS_VOICE", "af_nova"))
    parser.add_argument(
        "--speed",
        type=float,
        default=_env_float("KOKORO_TTS_SPEED", 1.0),
        help="Speech speed, accepted by the server as 0.25..4.0. Default: %(default)s",
    )
    parser.add_argument("--input", help="Text to synthesize. If omitted, use --input-file or stdin.")
    parser.add_argument("--input-file", help="UTF-8 text file to synthesize.")
    parser.add_argument("--output-file", required=True, help="Where to write the generated audio.")
    parser.add_argument(
        "--response-format",
        "--format",
        dest="response_format",
        help="mp3, opus, flac, wav, pcm, or aac. Defaults to output-file extension, then mp3.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=_env_float("KOKORO_TTS_TIMEOUT", 180.0),
        help="HTTP timeout in seconds. Default: %(default)s",
    )
    parser.add_argument("--encoding", default="utf-8", help="Input file encoding. Default: %(default)s")
    parser.add_argument("--lang-code", help="Optional Kokoro language code override.")
    parser.add_argument("--volume-multiplier", type=float, help="Optional output volume multiplier.")
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ask the server to stream sentence chunks. Default: %(default)s",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print request URL and output details to stderr.",
    )
    args = parser.parse_args(argv)

    text = _read_input(args).strip()
    if not text:
        raise SystemExit("Input text is empty")

    response_format = _infer_format(args.output_file, args.response_format)
    payload: dict[str, object] = {
        "model": args.model,
        "input": text,
        "voice": args.voice,
        "response_format": response_format,
        "speed": args.speed,
        "stream": args.stream,
    }
    if args.lang_code:
        payload["lang_code"] = args.lang_code
    if args.volume_multiplier is not None:
        payload["volume_multiplier"] = args.volume_multiplier

    url = _speech_url(args.base_url)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "audio/*, application/octet-stream;q=0.9, application/json;q=0.1",
            "User-Agent": "hermes-kokoro-server-tts/1.0",
        },
        method="POST",
    )

    if args.verbose:
        print(f"POST {url}", file=sys.stderr)
        safe_payload = dict(payload)
        safe_payload["input"] = f"<{len(text)} chars>"
        print(json.dumps(safe_payload, indent=2), file=sys.stderr)

    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            data = response.read()
            content_type = response.headers.get("content-type", "")
    except urllib.error.HTTPError as err:
        print(_summarize_http_error(err), file=sys.stderr)
        return 1
    except urllib.error.URLError as err:
        print(f"Could not reach Kokoro TTS server at {url}: {err.reason}", file=sys.stderr)
        return 1

    if not data:
        print("Kokoro TTS server returned an empty response", file=sys.stderr)
        return 1

    if "application/json" in content_type.lower():
        # The speech endpoint is expected to return audio bytes. If the server is
        # configured differently, preserve the diagnostic instead of pretending an
        # audio file was created.
        try:
            decoded = data.decode("utf-8", errors="replace")
        except Exception:
            decoded = repr(data[:1000])
        print(f"Expected audio bytes, got JSON response from server: {decoded[:4000]}", file=sys.stderr)
        return 1

    try:
        _write_output(args.output_file, data)
    except OSError as err:
        print(f"Failed to write {args.output_file}: {err}", file=sys.stderr)
        return 1

    if args.verbose:
        print(
            f"Wrote {len(data)} bytes of {content_type or response_format} audio to {args.output_file}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
