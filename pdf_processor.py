import fitz


def extract_text_from_pdf(pdf_file):
    """
    Extract text from every page of a PDF.

    Returns:
        A list containing page number and page text.
    """

    document = fitz.open(stream=pdf_file.read(), filetype="pdf")

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text()

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text.strip()
            })

    document.close()

    return pages
