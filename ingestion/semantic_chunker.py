
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document


# ==========================================================
# CONFIGURATION
# ==========================================================

TARGET_CHUNK_TOKENS = 140
MIN_CHUNK_TOKENS = 40
MAX_CHUNK_TOKENS = 180

BATCH_SIZE = 4
BREAKPOINT_PERCENTILE = 80


# ==========================================================
# 1. READ MARKDOWN FILE
# ==========================================================

def read_markdown(markdown_file: str) -> str:
    """Read Markdown content from a file."""

    return Path(markdown_file).read_text(
        encoding="utf-8"
    )


# ==========================================================
# 2. COUNT TOKENS
# ==========================================================

def count_tokens(text: str, embeddings) -> int:
    """
    Count tokens using the embedding model's tokenizer.

    This helps prevent embedding truncation.
    """

    tokens = embeddings.tokenizer.encode(
        text,
        add_special_tokens=False
    )

    return len(tokens)


# ==========================================================
# 3. SPLIT LONG PARAGRAPHS
# ==========================================================

def split_long_paragraph(
    paragraph: str,
    embeddings
) -> list[str]:
    """Split a long paragraph without losing sentence order."""

    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])",
        paragraph
    )

    parts = []
    current_part = []

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        candidate = " ".join(current_part + [sentence])

        if (
            current_part
            and count_tokens(candidate, embeddings) > MAX_CHUNK_TOKENS
        ):

            parts.append(" ".join(current_part))
            current_part = [sentence]

        else:
            current_part.append(sentence)

    if current_part:
        parts.append(" ".join(current_part))

    # Handle exceptionally long individual sentences.
    # Split by words as a final fallback.
    final_parts = []

    for part in parts:

        if count_tokens(part, embeddings) <= MAX_CHUNK_TOKENS:
            final_parts.append(part)
            continue

        words = part.split()
        current_words = []

        for word in words:

            candidate = " ".join(current_words + [word])

            if (
                current_words
                and count_tokens(candidate, embeddings) > MAX_CHUNK_TOKENS
            ):
                final_parts.append(" ".join(current_words))
                current_words = [word]

            else:
                current_words.append(word)

        if current_words:
            final_parts.append(" ".join(current_words))

    return final_parts


# ==========================================================
# 4. STRUCTURE-AWARE MARKDOWN PARSING
# ==========================================================

def parse_markdown(text: str, embeddings) -> list[dict]:
    """
    Identify Markdown headings, paragraphs and tables.

    Headings are stored as section metadata.
    Tables are preserved as separate logical blocks.
    """

    lines = text.splitlines()
    blocks = []
    section_stack = []

    paragraph_lines = []
    table_lines = []

    def save_paragraph():

        nonlocal paragraph_lines

        if not paragraph_lines:
            return

        paragraph = "\n".join(paragraph_lines).strip()

        paragraph_lines = []

        if not paragraph:
            return

        # Split exceptionally long paragraphs.
        parts = split_long_paragraph(
            paragraph,
            embeddings
        )
        for part in parts:

            blocks.append({
                "type": "paragraph",
                "text": part,
                "section": " > ".join(section_stack)
            })

    def save_table():

        nonlocal table_lines

        if not table_lines:
            return

        rows = [
            line.strip()
            for line in table_lines
            if line.strip()
        ]

        table_lines = []

        if not rows:
            return

        # Identify the header and separator.
        header = rows[0]

        separator = None
        data_start = 1

        if len(rows) > 1 and re.fullmatch(
            r"\|?[\s:|\-]+\|?",
            rows[1]
        ):
            separator = rows[1]
            data_start = 2

        data_rows = rows[data_start:]

        # Each table block repeats its header.
        table_groups = []
        current_rows = []

        for row in data_rows:

            candidate_rows = current_rows + [row]

            candidate = "\n".join(
                [header]
                + ([separator] if separator else [])
                + candidate_rows
            )

            if (
                current_rows
                and count_tokens(candidate, embeddings)
                > MAX_CHUNK_TOKENS
            ):

                table_groups.append(current_rows)
                current_rows = [row]

            else:
                current_rows.append(row)

        if current_rows:
            table_groups.append(current_rows)

        # Preserve even tables without data rows.
        if not table_groups:
            table_groups = [[]]

        for group_index, group in enumerate(table_groups):

            table_content = [header]

            if separator:
                table_content.append(separator)

            table_content.extend(group)

            blocks.append({
                "type": "table",
                "text": "\n".join(table_content),
                "section": " > ".join(section_stack),
                "table_group": group_index
            })

    # Read each Markdown line.
    for line in lines:

        stripped = line.strip()

        if not stripped:
            save_paragraph()
            save_table()
            continue

        # Identify Markdown headings.
        heading_match = re.match(
            r"^(#{1,6})\s+(.*)$",
            stripped
        )

        if heading_match:

            save_paragraph()
            save_table()

            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()

            section_stack = section_stack[:level - 1]

            section_stack.append(heading_text)

            continue

        # Identify Markdown table rows.
        if stripped.startswith("|") and "|" in stripped:

            save_paragraph()
            table_lines.append(stripped)

            continue

        # Normal paragraph line.
        save_table()
        paragraph_lines.append(stripped)

    # Save remaining content.
    save_paragraph()
    save_table()

    return blocks


# ==========================================================
# 5. SEMANTIC CHUNKING OF PARAGRAPHS
# ==========================================================

def semantic_group_paragraphs(
    blocks: list[dict],
    embeddings
) -> list[dict]:
    """
    Group related paragraphs using cosine similarity.

    Tables remain separate from paragraph chunks.
    """

    result = []

    # Process consecutive paragraphs within the same section.
    paragraph_run = []

    def process_run(run):

        if not run:
            return

        texts = [block["text"] for block in run]

        if len(texts) == 1:

            result.append({
                "text": texts[0],
                "section": run[0]["section"],
                "type": "paragraph"
            })

            return

        # Generate embeddings in small batches.
        vectors = embeddings.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        # Cosine similarity between adjacent paragraphs.
        similarities = np.sum(
            vectors[:-1] * vectors[1:],
            axis=1
        )

        distances = 1 - similarities

        threshold = np.percentile(
            distances,
            BREAKPOINT_PERCENTILE
        )

        current_parts = [texts[0]]

        for index, distance in enumerate(distances):

            next_text = texts[index + 1]

            current_text = "\n\n".join(current_parts)

            combined_text = (
                current_text + "\n\n" + next_text
            )

            current_tokens = count_tokens(
                current_text,
                embeddings
            )

            combined_tokens = count_tokens(
                combined_text,
                embeddings
            )

            # Check semantic and size boundaries.
            semantic_break = (
                distance > threshold
                and current_tokens >= MIN_CHUNK_TOKENS
            )

            size_break = (
                combined_tokens > MAX_CHUNK_TOKENS
            )

            if semantic_break or size_break:

                result.append({
                    "text": current_text,
                    "section": run[0]["section"],
                    "type": "paragraph"
                })

                current_parts = [next_text]

            else:
                current_parts.append(next_text)

        # Save the final group.
        if current_parts:

            result.append({
                "text": "\n\n".join(current_parts),
                "section": run[0]["section"],
                "type": "paragraph"
            })

    for block in blocks:

        if block["type"] == "paragraph":

            if (
                paragraph_run
                and paragraph_run[-1]["section"] != block["section"]
            ):

                process_run(paragraph_run)
                paragraph_run = []

            paragraph_run.append(block)

        else:

            # Finish paragraph processing before adding a table.
            process_run(paragraph_run)
            paragraph_run = []

            result.append(block)

    process_run(paragraph_run)

    return result


# ==========================================================
# 6. FINAL CHUNK SIZE VALIDATION
# ==========================================================

def validate_chunks(
    chunks: list[dict],
    embeddings
) -> list[dict]:
    """
    Ensure paragraph chunks do not exceed the maximum size.

    Table groups are already split with repeated headers.
    """

    final_chunks = []

    for chunk in chunks:

        if chunk["type"] == "table":

            final_chunks.append(chunk)
            continue

        token_count = count_tokens(
            chunk["text"],
            embeddings
        )

        if token_count <= MAX_CHUNK_TOKENS:

            final_chunks.append(chunk)
            continue

        # Split any remaining oversized paragraph chunk.
        parts = split_long_paragraph(
            chunk["text"],
            embeddings
        )

        for part in parts:

            final_chunks.append({
                "text": part,
                "section": chunk["section"],
                "type": "paragraph"
            })

    return final_chunks


# ==========================================================
# 7. MAIN CHUNKING FUNCTION
# ==========================================================

def chunk_markdown(
    markdown_file: str,
    embeddings
) -> list[Document]:
    """
    Complete financial document chunking pipeline.

    1. Read Markdown.
    2. Parse document structure.
    3. Apply semantic grouping.
    4. Validate chunk sizes.
    5. Return LangChain Documents.
    """

    print("\n[1] Reading Markdown document...")

    markdown_content = read_markdown(markdown_file)

    print("[2] Parsing document structure...")

    blocks = parse_markdown(
        markdown_content,
        embeddings
    )

    print(f"    Identified {len(blocks)} document blocks")

    print("[3] Applying semantic chunking...")

    chunks = semantic_group_paragraphs(
        blocks,
        embeddings
    )

    print("[4] Validating chunk sizes...")

    chunks = validate_chunks(
        chunks,
        embeddings
    )

    print("[5] Creating LangChain Documents...")

    documents = []

    for index, chunk in enumerate(chunks):

        document = Document(
            page_content=chunk["text"],
            metadata={
                "source": str(markdown_file),
                "chunk_id": index,
                "section": chunk.get("section", ""),
                "document_type": chunk["type"],
                "token_count": count_tokens(
                    chunk["text"],
                    embeddings
                )
            }
        )

        documents.append(document)

    print("[6] Chunking completed!")

    return documents


# ==========================================================
# 8. TEST THE CHUNKER
# ==========================================================

if __name__ == "__main__":

    print("Loading embedding model...")

    embeddings = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )

    markdown_file = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "markdown"
        / "2024_Apple.md"
    )

    print("\nProcessing:", markdown_file)

    chunks = chunk_markdown(
        markdown_file=str(markdown_file),
        embeddings=embeddings
    )

    print(f"\nGenerated {len(chunks)} chunks\n")

    for index, chunk in enumerate(chunks[:5]):

        print("=" * 80)

        print(f"Chunk {index + 1}")

        print("=" * 80)

        print("Section:", chunk.metadata["section"])
        print("Type:", chunk.metadata["document_type"])
        print("Tokens:", chunk.metadata["token_count"])

        print("\nContent:")
        print(chunk.page_content[:1000])

        print("\nMetadata:")
        print(chunk.metadata)

        print()
