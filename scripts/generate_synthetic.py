"""Generate synthetic dementia care-home clips from sliced CUHK Avenue clips."""
import argparse
import csv
import os
import time
from pathlib import Path

from google import genai
from google.genai import types


DEFAULT_PROMPT = (
    "Restyle this surveillance video into a realistic indoor dementia memory-care "
    "room recorded from a wall-mounted CCTV camera. Replace the person with an "
    "elderly resident in casual indoor clothing and replace any thrown item with "
    "an everyday plastic cup or pillow. Preserve the exact body trajectory, limb "
    "timing, and throwing motion from the input clip."
)


def generate_clip(
    client: genai.Client,
    source_clip: Path,
    output_clip: Path,
    model: str,
    prompt: str,
) -> Path:
    """Restyle a single source clip into a synthetic care-home clip."""
    video_bytes = source_clip.read_bytes()
    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"),
            prompt,
        ],
    )

    output_clip.parent.mkdir(parents=True, exist_ok=True)
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                output_clip.write_bytes(inline.data)
                return output_clip

    raise RuntimeError(
        f"Model {model} returned no video bytes for {source_clip}. "
        f"Response text: {getattr(response, 'text', None)}"
    )


def append_metadata(
    metadata_csv: Path,
    source_clip: Path,
    output_clip: Path,
    label: str,
    model: str,
) -> None:
    """Append generated clip provenance to metadata.csv."""
    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = metadata_csv.exists()
    with metadata_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["source_clip", "synthetic_clip", "behaviour", "model", "reviewed", "created_at"],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "source_clip": str(source_clip),
                "synthetic_clip": str(output_clip),
                "behaviour": label,
                "model": model,
                "reviewed": "pending",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic care-home clips via google-genai.")
    parser.add_argument("--input", required=True, type=Path, help="Input sliced MP4 clip")
    parser.add_argument("--output", required=True, type=Path, help="Output synthetic MP4 clip")
    parser.add_argument("--label", default="throwing", help="Behaviour label (default: throwing)")
    parser.add_argument("--model", default="gemini-omni-flash-preview")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--metadata", type=Path, default=Path("synthetic_dementia_throws/metadata.csv"))
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY before running generation.")

    client = genai.Client(api_key=api_key)
    out = generate_clip(client, args.input, args.output, args.model, args.prompt)
    append_metadata(args.metadata, args.input, out, args.label, args.model)
    print(f"Generated {out} and logged to {args.metadata}")


if __name__ == "__main__":
    main()
