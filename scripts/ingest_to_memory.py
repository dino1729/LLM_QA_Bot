"""
Unified content ingestion to Memory Palace.

Auto-detects input type (YouTube URL, article URL, local file) and routes
through the shared helper pipeline, then uploads to the configured stores.
"""

import argparse
import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from helper_functions.link_ingestion import (
    InputType,
    detect_input_type,
    prepare_link_preview,
    save_link_preview,
)
from helper_functions.memory_palace_db import MemoryPalaceDB


def main():
    parser = argparse.ArgumentParser(
        description="Ingest content into Memory Palace from YouTube, articles, or files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/ingest_to_memory.py https://youtu.be/abc123
    python scripts/ingest_to_memory.py https://paulgraham.com/ds.html --num 10 --auto
    python scripts/ingest_to_memory.py /absolute/path/to/transcript.md
    python scripts/ingest_to_memory.py article.pdf --tier strategic
""",
    )
    parser.add_argument("source", help="YouTube URL, article URL, or local file path")
    parser.add_argument(
        "--num",
        "-n",
        type=int,
        default=None,
        help="Override the adaptive lesson count (default: 5/8/13/15 by source length)",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Skip interactive approval, upload immediately",
    )
    parser.add_argument(
        "--skip-distill",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--tier",
        default=None,
        choices=["fast", "smart", "strategic"],
        help="Override the per-chunk model tier (default: configured fast tier)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("helper_functions").setLevel(logging.WARNING)

    try:
        input_type = detect_input_type(args.source)
    except ValueError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc

    print(f"\nDetected input type: {input_type}")
    print("Extracting content...")
    db = MemoryPalaceDB()

    try:
        preview = prepare_link_preview(
            args.source,
            num_takeaways=args.num,
            tier=args.tier,
            db=db,
        )
    except Exception as exc:
        print(f"Error extracting content: {exc}")
        raise SystemExit(1) from exc

    print(f"  Extracted {preview.content.word_count} words from: {preview.content.title}\n")
    tier_label = args.tier or "configured fast-map/smart-curation"
    print(f"Extracted {len(preview.takeaways)} takeaways (tier: {tier_label})...")

    if not preview.takeaways:
        print("No takeaways extracted. Exiting.")
        raise SystemExit(1)

    print(f"\n{'=' * 60}")
    print(f"  {len(preview.takeaways)} TAKEAWAYS from: {preview.content.title}")
    print(f"{'=' * 60}\n")
    for i, takeaway in enumerate(preview.takeaways, 1):
        print(f"  {i}. {takeaway}\n")

    if not args.auto:
        response = input("Upload to Memory Palace? [y/n]: ").strip().lower()
        if response not in ("y", "yes"):
            print("Cancelled.")
            raise SystemExit(0)

    print(f"\n{'=' * 60}")
    print("\nSaving approved preview...")
    result = save_link_preview(
        preview,
        save_archive=input_type in (InputType.YOUTUBE, InputType.URL, InputType.PDF),
        skip_distill=args.skip_distill,
        edith_delay_seconds=0.0,
        db=db,
    )
    print(f"  EDITH lessons: {result.edith_count}/{len(preview.takeaways)} saved")
    print(f"  Duplicates skipped: {result.duplicate_count}")
    print(f"  Local Memory: {result.local_memory_status}")
    print(f"  Knowledge Archive: {result.archive_status}")

    print(f"\n{'=' * 60}")
    print(f"Done! {result.edith_count} lessons ingested from: {preview.content.title}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
