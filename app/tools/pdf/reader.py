"""
PDF Reader — extract text from PDF files.

Centralizes all PdfReader usage so other modules don't need
to import pypdf directly.
"""

from pypdf import PdfReader


def read_pdf_text(
    file_path: str,
    max_chars: int = 15_000,
    include_page_markers: bool = True,
) -> str:
    """Extract text from a PDF file.

    Args:
        file_path: path to the .pdf file
        max_chars: truncate output beyond this many characters
        include_page_markers: if True, add "--- Page N ---" between pages

    Returns:
        Extracted text, or an error string starting with "Error:".
    """
    try:
        reader = PdfReader(file_path)
    except FileNotFoundError:
        return f"Error: File '{file_path}' not found."
    except Exception as e:
        return f"Error reading PDF: {e}"

    pages_text: list[str] = []
    for i, page in enumerate(reader.pages, 1):
        text = page.extract_text()
        if text and text.strip():
            if include_page_markers:
                pages_text.append(f"--- Page {i} ---\n{text.strip()}")
            else:
                pages_text.append(text.strip())

    if not pages_text:
        return "The PDF appears to be empty or contains only images (no extractable text)."

    full_text = "\n\n".join(pages_text)

    if len(full_text) > max_chars:
        full_text = full_text[:max_chars] + f"\n\n[... truncated - {len(reader.pages)} pages total ...]"

    return full_text
