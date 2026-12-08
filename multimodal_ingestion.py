"""
StudyPilot AI - Multimodal Material Ingestion

Supports:
- PDF
- PPTX
- DOCX
- TXT
- Markdown
- MP4
- MOV
- MKV
- AVI
- WEBM
- M4V

Provides:
- Page/slide/section level source grounding
- Optional timestamped video transcription
- Normalized retrieval chunks
"""

import io
import os
import re
import tempfile
from pathlib import Path


# =========================================================
# COMMON HELPERS
# =========================================================

def clean_text(text):
    """Clean unnecessary whitespace."""
    return re.sub(r"\s+", " ", text or "").strip()


def create_record(
    text,
    source,
    location_type,
    location,
    title=""
):
    """Create one standardized multimodal evidence record."""

    text = clean_text(text)

    if not text:
        return None

    return {
        "text": text,
        "source": source,
        "location_type": location_type,
        "location": location,
        "page": location if location_type == "page" else "",
        "title": title or source,
    }


# =========================================================
# TXT / MARKDOWN
# =========================================================

def extract_text_from_text_file(uploaded_file):
    """Extract TXT or Markdown material."""

    uploaded_file.seek(0)

    raw = uploaded_file.read()

    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="ignore")
    else:
        text = str(raw)

    text = text.strip()

    if not text:
        return []

    return [
        {
            "page": 1,
            "text": text,
            "source_type": "Notes"
        }
    ]


# =========================================================
# PDF
# =========================================================

def extract_text_from_pdf_multimodal(uploaded_file):
    """Extract text page-by-page from PDF."""

    import fitz

    uploaded_file.seek(0)

    document = fitz.open(
        stream=uploaded_file.read(),
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(
        document,
        start=1
    ):

        text = page.get_text().strip()

        if text:
            pages.append(
                {
                    "page": page_number,
                    "text": text,
                    "source_type": "PDF"
                }
            )

    document.close()

    return pages


# =========================================================
# PPTX
# =========================================================

def extract_text_from_pptx(uploaded_file):
    """Extract text and tables from PPTX slides."""

    from pptx import Presentation

    uploaded_file.seek(0)

    presentation = Presentation(
        io.BytesIO(uploaded_file.read())
    )

    slides = []

    for slide_number, slide in enumerate(
        presentation.slides,
        start=1
    ):

        text_parts = []

        for shape in slide.shapes:

            # Normal text
            if hasattr(shape, "text") and shape.text:
                text = shape.text.strip()

                if text:
                    text_parts.append(text)

            # Tables
            if getattr(shape, "has_table", False):

                for row in shape.table.rows:

                    for cell in row.cells:

                        cell_text = cell.text.strip()

                        if cell_text:
                            text_parts.append(cell_text)

        # Speaker notes
        try:
            notes_slide = slide.notes_slide
            notes_text = notes_slide.notes_text_frame.text.strip()

            if notes_text:
                text_parts.append(
                    "Speaker notes: " + notes_text
                )

        except Exception:
            pass

        combined = "\n".join(
            x for x in text_parts if x
        ).strip()

        if combined:

            slides.append(
                {
                    "page": slide_number,
                    "text": combined,
                    "source_type": "PPTX"
                }
            )

    return slides


# =========================================================
# DOCX
# =========================================================

def extract_text_from_docx(uploaded_file):
    """Extract paragraphs and tables from DOCX."""

    from docx import Document

    uploaded_file.seek(0)

    document = Document(
        io.BytesIO(uploaded_file.read())
    )

    parts = []

    # Paragraphs
    for paragraph in document.paragraphs:

        text = paragraph.text.strip()

        if text:
            parts.append(text)

    # Tables
    for table in document.tables:

        for row in table.rows:

            cells = [
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            ]

            if cells:
                parts.append(
                    " | ".join(cells)
                )

    combined = "\n".join(parts).strip()

    if not combined:
        return []

    return [
        {
            "page": 1,
            "text": combined,
            "source_type": "DOCX"
        }
    ]


# =========================================================
# VIDEO METADATA
# =========================================================

def get_video_metadata(file_obj):
    """Return lightweight metadata for uploaded video."""

    file_obj.seek(0, 2)

    size_bytes = file_obj.tell()

    file_obj.seek(0)

    suffix = Path(
        file_obj.name
    ).suffix.lower()

    return {
        "filename": file_obj.name,
        "extension": suffix,
        "size_mb": round(
            size_bytes / (1024 * 1024),
            2
        )
    }


# =========================================================
# VIDEO TRANSCRIPTION
# =========================================================

def transcribe_video(
    uploaded_file,
    model_size="tiny"
):
    """
    Transcribe video using faster-whisper.

    Returns timestamped records.
    """

    try:

        from faster_whisper import WhisperModel

    except ImportError as exc:

        raise RuntimeError(
            "Video transcription needs the "
            "'faster-whisper' package."
        ) from exc

    uploaded_file.seek(0)

    suffix = (
        Path(uploaded_file.name).suffix
        or ".mp4"
    )

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    ) as temp_file:

        temp_file.write(
            uploaded_file.read()
        )

        temp_path = temp_file.name

    try:

        model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8"
        )

        segments, _ = model.transcribe(
            temp_path,
            vad_filter=True
        )

        records = []

        for segment in segments:

            text = segment.text.strip()

            if not text:
                continue

            start_seconds = float(
                segment.start
            )

            end_seconds = float(
                segment.end
            )

            total_seconds = int(
                start_seconds
            )

            timestamp = (
                f"{total_seconds // 60:02d}:"
                f"{total_seconds % 60:02d}"
            )

            records.append(
                {
                    "page": 0,
                    "text": text,
                    "source_type": "Video",
                    "timestamp": timestamp,
                    "location_type": "timestamp",
                    "location": timestamp,
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds
                }
            )

        return records

    finally:

        try:
            os.remove(temp_path)

        except OSError:
            pass


# =========================================================
# INGEST ONE UPLOADED MATERIAL
# =========================================================

def ingest_uploaded_material(
    file_obj,
    video_model="tiny",
    transcribe=False
):
    """
    Automatically detect and process one uploaded file.
    """

    file_name = getattr(
        file_obj,
        "name",
        "unknown"
    )

    suffix = Path(
        file_name
    ).suffix.lower()

    # -------------------------
    # PDF
    # -------------------------

    if suffix == ".pdf":

        pages = extract_text_from_pdf_multimodal(
            file_obj
        )

        records = []

        for page in pages:

            record = create_record(
                page["text"],
                file_name,
                "page",
                page["page"],
                title=(
                    f"{file_name} — "
                    f"Page {page['page']}"
                )
            )

            if record:
                records.append(record)

        return records

    # -------------------------
    # PPTX
    # -------------------------

    if suffix == ".pptx":

        slides = extract_text_from_pptx(
            file_obj
        )

        records = []

        for slide in slides:

            record = create_record(
                slide["text"],
                file_name,
                "slide",
                slide["page"],
                title=(
                    f"{file_name} — "
                    f"Slide {slide['page']}"
                )
            )

            if record:
                records.append(record)

        return records

    # -------------------------
    # TXT / MD
    # -------------------------

    if suffix in {".txt", ".md"}:

        raw_records = extract_text_from_text_file(
            file_obj
        )

        records = []

        for index, item in enumerate(
            raw_records,
            start=1
        ):

            record = create_record(
                item["text"],
                file_name,
                "section",
                index,
                title=(
                    f"{file_name} — "
                    f"Section {index}"
                )
            )

            if record:
                records.append(record)

        return records

    # -------------------------
    # DOCX
    # -------------------------

    if suffix == ".docx":

        raw_records = extract_text_from_docx(
            file_obj
        )

        records = []

        for index, item in enumerate(
            raw_records,
            start=1
        ):

            record = create_record(
                item["text"],
                file_name,
                "section",
                index,
                title=(
                    f"{file_name} — "
                    f"Section {index}"
                )
            )

            if record:
                records.append(record)

        return records

    # -------------------------
    # VIDEO
    # -------------------------

    if suffix in {
        ".mp4",
        ".mov",
        ".mkv",
        ".avi",
        ".webm",
        ".m4v"
    }:

        if transcribe:

            records = transcribe_video(
                file_obj,
                model_size=video_model
            )

            for record in records:

                record["source"] = file_name

                record["title"] = (
                    f"{file_name} — "
                    f"{record.get('timestamp', '00:00')}"
                )

            return records

        # Video uploaded but transcription
        # is not enabled.
        return []

    raise ValueError(
        f"Unsupported file type: {suffix}"
    )


# =========================================================
# BACKWARD COMPATIBILITY
# =========================================================

def process_uploaded_material(
    uploaded_file
):
    """
    Backward-compatible wrapper.

    Older StudyPilot versions used this function.
    """

    return ingest_uploaded_material(
        uploaded_file,
        video_model="tiny",
        transcribe=False
    )


# =========================================================
# NORMALIZE RECORDS INTO RETRIEVAL CHUNKS
# =========================================================

def normalize_records_to_chunks(
    records,
    chunk_size=900
):
    """
    Split multimodal records into searchable chunks
    while preserving source/page/slide/timestamp metadata.
    """

    chunks = []

    for record in records:

        text = record.get(
            "text",
            ""
        ).strip()

        if not text:
            continue

        start = 0

        while start < len(text):

            piece = text[
                start:start + chunk_size
            ].strip()

            if piece:

                item = dict(record)

                item["text"] = piece

                chunks.append(item)

            start += chunk_size

    return chunks