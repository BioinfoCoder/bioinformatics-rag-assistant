import argparse
import hashlib
import json
import shutil
import zipfile

from pathlib import Path, PurePosixPath


def make_safe_filename(original_path, max_length=70):
    """Shorten long filenames while retaining a unique identifier."""

    name = PurePosixPath(original_path).name

    if len(name) <= max_length:
        return name

    suffix = PurePosixPath(name).suffix
    stem = name[:-len(suffix)] if suffix else name

    digest = hashlib.sha1(
        original_path.encode("utf-8")
    ).hexdigest()[:10]

    available = max_length - len(suffix) - len(digest) - 2

    return f"{stem[:available]}__{digest}{suffix}"


def extract_corpus(archive_path, destination):

    archive_path = Path(archive_path).resolve()
    destination = Path(destination).resolve()

    if not archive_path.is_file():
        raise FileNotFoundError(
            f"ZIP archive not found: {archive_path}"
        )

    destination.mkdir(parents=True, exist_ok=True)

    manifest = {}
    count = 0

    with zipfile.ZipFile(archive_path, "r") as zf:

        pdf_files = [
            item for item in zf.infolist()
            if not item.is_dir()
            and item.filename.lower().endswith(".pdf")
        ]

        print(f"Found {len(pdf_files)} PDFs.")

        for member in pdf_files:

            parts = PurePosixPath(member.filename).parts

            # Remove the common parent folder if present.
            if parts and parts[0].lower() == "bioinformatics_pdfs":
                parts = parts[1:]

            if not parts or any(
                part in ("", ".", "..") for part in parts
            ):
                raise ValueError(
                    f"Unsafe archive path: {member.filename}"
                )

            # Preserve topic folders.
            folder = Path(*parts[:-1]) if len(parts) > 1 else Path()

            # Shorten only the filename.
            safe_name = make_safe_filename(member.filename)

            relative_path = folder / safe_name
            target = (destination / relative_path).resolve()

            if destination not in target.parents:
                raise ValueError("Unsafe extraction path")

            target.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Extract in blocks to reduce memory consumption.
            with zf.open(member) as source:
                with target.open("wb") as output:
                    shutil.copyfileobj(source, output)

            # Preserve the original PDF name for RAG citations.
            manifest[relative_path.as_posix()] = member.filename

            count += 1

            if count % 10 == 0:
                print(f"Extracted {count}/{len(pdf_files)}")

    manifest_path = destination / "_source_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nExtraction completed!")
    print(f"Total extracted PDFs: {count}")
    print(f"Destination: {destination}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--archive", required=True)
    parser.add_argument("--destination", default="data/raw")

    args = parser.parse_args()

    extract_corpus(args.archive, args.destination)


if __name__ == "__main__":
    main()
