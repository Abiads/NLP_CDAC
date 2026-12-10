"""Build an indexed NLP CDAC PDF from ordered lists of source PDFs."""

import argparse
import os
import re
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link
from pypdf.generic import ArrayObject, NameObject
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas


INK = HexColor("#162B3D")
TEAL = HexColor("#006B68")
RULE = HexColor("#CFDBE1")
MARGIN = 57
WIDTH, HEIGHT = A4
SESSION_TITLES = {
    "Session1_Language_in_Cognitive_Science_NLP_2026": "Language in Cognitive Science",
    "Session2_Language_Analysis_and_Computational_Linguistics_2026": "Language Analysis and Computational Linguistics",
    "Session3_Shallow_Parsing_and_Tools_for_NLP-2026": "Shallow Parsing and Tools for NLP",
    "Session4_Deep_Parsing_and_Tools_for_NLP_2026": "Deep Parsing and Tools for NLP",
    "Session5_Statistical_Approaches_Simplified 10 slides each": "Statistical Approaches, Made Simple",
    "Session6_NLP_with_ML_and_DL_2026": "NLP with Machine Learning and Deep Learning",
    "Session7_ML_DL_Algorithms_and_Case_Studies2_2026": "Pre-processing, NLTK and spaCy, Made Simple",
    "Session8_Gates_GRU_LSTM_LLMs": "Gates, GRU, LSTM and Large Language Models",
    "Session9_Word_Representations_Sentiment_and_Prompting": "Word Representations, Sentiment Classification and Prompt Engineering",
    "Session10_Word2Vec_Seq2Seq_Transformers_and_TransformerXL": "Word Embeddings, Sequence-to-Sequence Models, Transformers and Transformer-XL",
}
SECTION_ROW_HEIGHT = 54
SESSION_INDEX_TOP = HEIGHT - 441
SESSION_ROW_HEIGHT = 25
CONTINUED_INDEX_TOP = HEIGHT - 240
LAB_LABELS = {
    1: "Sessions 1-2. Language and Computational Linguistics Labs",
    3: "3. Shallow Parsing and Tools for NLP",
    4: "4. Deep Parsing, Anaphora and Coreference",
    5: "5. Statistical Approaches to NLP",
    6: "6. NLP with Machine Learning and Deep Learning",
    7: "7. ANN and CNN Case Studies",
    8: "8. GRU, LSTM and Pretrained Language Models",
    9: "9. Word Representations, Sentiment Classification and Prompt Engineering",
    10: "10. Word Embeddings, Seq2Seq, Self-Attention and Transformers",
}
DAY_SESSIONS = dict(enumerate((1, 3, 4, 5, 6, 7), 1))
DAY7_LABS = {
    8: (
        "Hugging_Face_FLAN_T5_Code_Explanation", "HuggingFace_Pretrained_LLM_Explanation",
        "LSTM_GRU_Code_Explanation", "LSTM_GRU_Implementation_Python_Explanation",
    ),
    9: (
        "1.Text_Preprocessing_Word_Representation", "2.Word_Embedding_Matrix_Implementation_Visualization",
        "3.Learning_Word_Embeddings_Using_Neural_Networks", "4.Sequence_Modelling_RNN_LSTM_GRU",
        "5.Sentiment_Classification_Word_Embeddings_LSTM_GRU", "6.Prompt_Engineering_Text_Summarization",
        "CASE_STUDY_Sentiment_Classification_Word_Embeddings_LSTM",
    ),
    10: (
        "1.One_Hot_Encoding_and_Word_Embeddings", "2.Word2Vec_CBOW_and_Skipgram",
        "3.GloVe_Pretrained_Word_Embeddings", "4.RNN_Seq2Seq_Language_Translation",
        "5.Scaled_Dot_Product_Self_Attention", "6.Transformer_Language_Modelling",
    ),
}
DAY7_SESSION_BY_FILE = {stem: number for number, stems in DAY7_LABS.items() for stem in stems}
COURSE_TITLES = {
    int(stem.split("_", 1)[0].removeprefix("Session")): title
    for stem, title in SESSION_TITLES.items()
}
INDEX_HEADINGS = {
    "PPTX Madam": "PPTX Madam Sessions",
    "PPT Lab": "Lab Sessions",
    "Sessions NLP CDAC": "Recaps and Session Materials",
}


def session_group(section, path):
    stem = path.stem
    numbered = re.match(r"^Session[ _-]?(\d+)[ _-]*(.*)$", stem, re.IGNORECASE)
    if section == "PPTX Madam":
        if stem in SESSION_TITLES:
            number = int(numbered[1])
            return number, f"{number}. {SESSION_TITLES[stem]}"
        return None
    if section == "PPT Lab":
        day = re.fullmatch(r"day-(\d+)", path.parent.parent.name)
        number = DAY_SESSIONS.get(int(day[1])) if day else None
        number = DAY7_SESSION_BY_FILE.get(stem, number)
        if number is None and numbered:
            number = int(numbered[1])
        if number in LAB_LABELS:
            return number, LAB_LABELS[number]
    if section == "Sessions NLP CDAC":
        if numbered:
            number = int(numbered[1])
            if numbered[2].lower() == "recap" and number in COURSE_TITLES:
                return number, f"{number}. {COURSE_TITLES[number]} (Recap)"
            description = numbered[2].replace("_", " ").strip()
            return number, f"{number}. {description}" if description else f"Session {number}"
        if stem == "CNN_Explanation":
            return 7, "7. Convolutional Neural Networks"
        if stem in {"Gates_GRU_LSTM_LLM", "LSTM_GRU", "RNN_Explanation"}:
            return 8, "8. RNN, GRU, LSTM and Large Language Models"
        if stem == "BERT_Based_NLP_Application_Flask":
            return 10.5, "Day 8. BERT-based NLP Application with Flask"
        return 10000, stem.replace("_", " ")
    return None


def front_page(
    kind, title, page_number, entries=(), session_entries=(), session_heading="", session_top=0
):
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=A4)
    canvas.setTitle(title)
    canvas.setFillColor(TEAL)
    canvas.rect(MARGIN, HEIGHT - 113, 36, 4, fill=1, stroke=0)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(MARGIN, HEIGHT - 92, "NLP CDAC")
    canvas.setFillColor(INK)

    if kind == "index":
        canvas.setFont("Helvetica-Bold", 39)
        canvas.drawString(MARGIN, HEIGHT - 188, title)
        for row, (name, starting_page) in enumerate(entries):
            y = HEIGHT - 253 - row * SECTION_ROW_HEIGHT
            canvas.setStrokeColor(RULE)
            canvas.line(MARGIN, y - 17, WIDTH - MARGIN, y - 17)
            canvas.setFont("Helvetica-Bold", 16)
            canvas.drawString(MARGIN, y, name)
            canvas.setFillColor(TEAL)
            canvas.drawRightString(WIDTH - MARGIN, y, str(starting_page))
            canvas.setFillColor(INK)
        if session_entries:
            canvas.setFont("Helvetica-Bold", 15)
            canvas.drawString(MARGIN, session_top + 31, session_heading)
            for row, (label, starting_page) in enumerate(session_entries):
                y = session_top - row * SESSION_ROW_HEIGHT
                canvas.setStrokeColor(RULE)
                canvas.line(MARGIN, y - 8, WIDTH - MARGIN, y - 8)
                canvas.setFillColor(INK)
                label_width = canvas.stringWidth(label, "Helvetica", 10)
                font_size = min(10, 10 * (WIDTH - 2 * MARGIN - 45) / max(1, label_width))
                canvas.setFont("Helvetica", font_size)
                canvas.drawString(MARGIN, y, label)
                canvas.setFillColor(TEAL)
                canvas.setFont("Helvetica-Bold", 10)
                canvas.drawRightString(WIDTH - MARGIN, y, str(starting_page))
    else:
        canvas.setFillColor(INK)
        canvas.rect(0, HEIGHT - 418, WIDTH, 204, stroke=0, fill=1)
        canvas.setFillColor(white)
        canvas.setFont("Helvetica-Bold", 39)
        canvas.drawString(MARGIN, HEIGHT - 330, title)

    canvas.setFillColor(INK)
    canvas.setFont("Helvetica", 10)
    canvas.drawRightString(WIDTH - MARGIN, 38, str(page_number))
    canvas.save()
    buffer.seek(0)
    return buffer


def merge(output, sections, *, continued=True, title="NLP CDAC Master"):
    if any(path.resolve() == output.resolve() for _, paths in sections for path in paths):
        raise ValueError("The output path must differ from every input PDF.")

    indexed_section = "PPTX Madam" if len(sections) > 1 else sections[0][0]
    prepared = []
    for name, paths in sections:
        sources = []
        for path in paths:
            reader = PdfReader(path)
            if reader.is_encrypted or not reader.pages:
                raise ValueError(f"Expected an unlocked PDF with at least one page: {path}")
            group = session_group(name, path) if name == indexed_section else None
            sources.append((path.stem, reader, group))
        if len(sections) == 1 and name != "PPTX Madam":
            sources.sort(key=lambda source: source[2][0] if source[2] else float("inf"))
        prepared.append((name, sources))

    labels = {group[1] for _, sources in prepared for _, _, group in sources if group}
    session_top = SESSION_INDEX_TOP + (3 - len(sections)) * SECTION_ROW_HEIGHT
    first_capacity = int((session_top - 95) // SESSION_ROW_HEIGHT) + 1
    extra_capacity = int((CONTINUED_INDEX_TOP - 95) // SESSION_ROW_HEIGHT) + 1
    extra_indexes = max(0, (len(labels) - first_capacity + extra_capacity - 1) // extra_capacity)

    starting_pages = []
    session_starts = {}
    next_page = 2 + extra_indexes
    for name, sources in prepared:
        starting_pages.append((name, next_page))
        next_page += 1
        for _, reader, group in sources:
            if group:
                session_starts.setdefault(group[1], next_page)
            next_page += len(reader.pages)

    session_entries = list(session_starts.items())
    heading = INDEX_HEADINGS[indexed_section]
    index_pages = [(starting_pages, session_entries[:first_capacity], session_top)]
    for start in range(first_capacity, len(session_entries), extra_capacity):
        index_pages.append(([], session_entries[start:start + extra_capacity], CONTINUED_INDEX_TOP))

    writer = PdfWriter()
    for number, (entries, details, top) in enumerate(index_pages, 1):
        writer.append(front_page("index", "Index", number, entries, details, heading, top))
    writer.add_outline_item("Index", 0)
    links = []
    for row, ((name, starting_page), (_, sources)) in enumerate(zip(starting_pages, prepared)):
        writer.append(front_page("section", name, starting_page))
        section = writer.add_outline_item(name, starting_page - 1)
        for source_name, reader, _ in sources:
            first_page = len(writer.pages)
            writer.append(reader, import_outline=False)
            if len(sources) > 1:
                writer.add_outline_item(source_name, first_page, parent=section)
        y = HEIGHT - 253 - row * SECTION_ROW_HEIGHT
        link = Link(
            rect=(MARGIN, y - 16, WIDTH - MARGIN, y + 20),
            target_page_index=starting_page - 1,
        )
        links.append((0, link, starting_page - 1))

    for index_page, (_, details, top) in enumerate(index_pages):
        for row, (_, page) in enumerate(details):
            y = top - row * SESSION_ROW_HEIGHT
            links.append((
                index_page,
                Link(rect=(MARGIN, y - 8, WIDTH - MARGIN, y + 13), target_page_index=page - 1),
                page - 1,
            ))

    for index_page, link, target in links:
        annotation = writer.add_annotation(index_page, link)
        annotation[NameObject("/Dest")] = ArrayObject([
            writer.pages[target].indirect_reference,
            NameObject("/Fit"),
        ])

    if continued:
        writer.append(front_page("end", "To be continued", next_page))
    writer.add_metadata({"/Title": title, "/Subject": "Indexed course materials"})

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".pdf", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        writer.write(temp_path)
        os.replace(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)
    return len(writer.pages)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Pass PDFs in reading order. To add a session, append its path to --sessions and rerun.",
    )
    parser.add_argument("--madam", required=True, nargs="+", type=Path, metavar="PDF")
    parser.add_argument("--lab", required=True, nargs="+", type=Path, metavar="PDF")
    parser.add_argument("--sessions", required=True, nargs="+", type=Path, metavar="PDF")
    parser.add_argument("--output", required=True, type=Path, metavar="PDF")
    parser.add_argument("--section-outputs", type=Path, metavar="DIRECTORY")
    args = parser.parse_args()
    sections = (
        ("PPTX Madam", args.madam),
        ("PPT Lab", args.lab),
        ("Sessions NLP CDAC", args.sessions),
    )
    jobs = [(args.output, sections, True, "NLP CDAC Master")]
    if args.section_outputs:
        for section in sections:
            name, _ = section
            jobs.append((
                args.section_outputs / f"{name} Master.pdf",
                (section,),
                name == "Sessions NLP CDAC",
                f"{name} Master",
            ))
    if len({job[0].resolve() for job in jobs}) != len(jobs):
        parser.error("Choose distinct paths for the combined and section PDFs.")
    try:
        for output, content, continued, title in jobs:
            total = merge(output, content, continued=continued, title=title)
            print(f"Saved {output} ({total} pages)")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Merge failed: {exc}\n")


if __name__ == "__main__":
    main()
