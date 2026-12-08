from pptx import Presentation


def extract_text_from_ppt(ppt_file):
    presentation = Presentation(ppt_file)

    slides = []

    for slide_number, slide in enumerate(
        presentation.slides, start=1
    ):
        slide_text = []

        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text = shape.text.strip()

                if text:
                    slide_text.append(text)

        combined_text = "\n".join(slide_text).strip()

        if combined_text:
            slides.append({
                "slide": slide_number,
                "text": combined_text
            })

    return slides