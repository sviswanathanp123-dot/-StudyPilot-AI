def create_chunks(pages, chunk_size=800):
    """
    Convert page-wise PDF text into smaller chunks.

    Each chunk keeps its source page number.
    """

    chunks = []

    for page_data in pages:
        text = page_data["text"]
        page_number = page_data["page"]

        start = 0

        while start < len(text):
            chunk_text = text[start:start + chunk_size]

            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text.strip(),
                    "page": page_number
                })

            start += chunk_size

    return chunks