"""
Unit tests for ingestion/financial_table_parser.py

Run from the project root:

    python -m unittest tests.test_financial_table_parser -v
or
    python -m pytest tests/test_financial_table_parser.py -v

The parser tests need only the Python standard library. The chunker test
needs the packages already used by ingestion/semantic_chunker.py (numpy,
sentence-transformers, langchain-core) and is skipped if they are missing.
"""

import re
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.financial_table_parser import (  # noqa: E402
    STATUS_CONFLICT,
    STATUS_NOT_FOUND,
    STATUS_UNRESOLVED,
    STATUS_VERIFIED,
    detect_financial_unit,
    extract_financial_numbers,
    extract_kpi_value,
    extract_kpis_from_markdown_file,
    extract_table_rows,
    extract_year_columns,
    find_kpi_candidates,
    identify_header_rows,
    is_unit_heading,
    iter_markdown_tables,
    normalize_financial_label,
    parse_markdown_table,
    split_markdown_row,
)

MARKDOWN_DIR = PROJECT_ROOT / "data" / "markdown"

INCOME = "Company > CONSOLIDATED STATEMENTS OF OPERATIONS"
BALANCE = "Company > CONSOLIDATED BALANCE SHEETS"
CASH_FLOW = "Company > CONSOLIDATED STATEMENTS OF CASH FLOWS"


def table(*lines: str) -> str:
    return "\n".join(lines)


def extract(text, kpi, year=2024, section=INCOME, context="(In millions)"):
    """Run the full selection logic on a single table."""

    return extract_kpi_value(
        [{"text": text, "section": section, "context": context,
          "source": "test.md"}],
        kpi,
        year,
        company="TestCo",
    )


# ==========================================================
# 1. Low-level helpers
# ==========================================================

class TestSplitAndParse(unittest.TestCase):

    def test_empty_cells_are_preserved(self):
        self.assertEqual(
            split_markdown_row("|Total net sales|391,035||383,285||394,328|"),
            ["Total net sales", "391,035", "", "383,285", "", "394,328"],
        )

    def test_trailing_empty_cell_is_preserved(self):
        self.assertEqual(
            split_markdown_row("||2024||2023||"),
            ["", "2024", "", "2023", ""],
        )

    def test_escaped_pipe_stays_in_cell(self):
        self.assertEqual(split_markdown_row(r"|A \| B|1|"), ["A | B", "1"])

    def test_separator_rows_are_dropped(self):
        rows = parse_markdown_table(table(
            "|a|b|", "|---|:---:|", "|c|d|",
        ))
        self.assertEqual(rows, [["a", "b"], ["c", "d"]])


class TestNumbers(unittest.TestCase):

    def values(self, cell, kind="number"):
        return [t["value"] for t in extract_financial_numbers(cell)
                if t["kind"] == kind]

    def test_currency_and_commas(self):
        self.assertEqual(self.values("$ 391,035"), [391035])
        self.assertEqual(self.values("**245,122**$"), [245122])

    def test_parenthesized_negative(self):
        self.assertEqual(self.values("(1,646)"), [-1646])
        self.assertEqual(self.values("$ (18,787)"), [-18787])
        self.assertEqual(self.values("**(1,646)**"), [-1646])

    def test_percentages_are_not_amounts(self):
        self.assertEqual(self.values("2 %"), [])
        self.assertEqual(self.values("(3)%", "percent"), [-3])

    def test_br_cell_gives_several_values(self):
        self.assertEqual(
            self.values("**109,433**<br>**(1,646)**"), [109433, -1646]
        )

    def test_words_and_years_are_not_amounts(self):
        self.assertEqual(self.values("September 28,<br>2024"), [])
        self.assertEqual(self.values("24 years"), [])
        self.assertEqual(self.values("$"), [])

    def test_dash_is_placeholder(self):
        tokens = extract_financial_numbers("—")
        self.assertEqual([t["kind"] for t in tokens], ["placeholder"])


class TestLabels(unittest.TestCase):

    def test_normalization(self):
        self.assertEqual(
            normalize_financial_label("**Total net sales**"),
            "total net sales",
        )
        self.assertEqual(
            normalize_financial_label("Total liabilities (1)"),
            "total liabilities",
        )

    def test_similar_labels_are_not_aliases(self):
        text = table(
            "||2024|2023|",
            "|---|---|---|",
            "|Net income attributable to common stockholders|7,091|14,997|",
            "|Total liabilities and equity|122,070|106,618|",
        )
        self.assertEqual(find_kpi_candidates(text, "Net Income", 2024), [])
        self.assertEqual(
            find_kpi_candidates(text, "Total Liabilities", 2024), []
        )

    def test_operating_cash_flow_alias_name(self):
        text = table(
            "||2024|2023|",
            "|---|---|---|",
            "|Net cash from operations|118,548|87,582|",
        )
        result = extract(text, "Operating Cash Flow", section=CASH_FLOW)
        self.assertEqual(result["value"], 118548)


# ==========================================================
# 2. Fiscal-year headers
# ==========================================================

class TestYearHeaders(unittest.TestCase):

    def test_year_columns_with_spacers(self):
        self.assertEqual(
            extract_year_columns(["", "2024", "", "2023", "", "2022"]),
            {1: 2024, 3: 2023, 5: 2022},
        )

    def test_date_headers_with_br(self):
        row = ["", "**September 28,**<br>**2024**", "",
               "**September 30,**<br>**2023**"]
        self.assertEqual(extract_year_columns(row), {1: 2024, 3: 2023})

    def test_cell_with_two_years_is_ambiguous(self):
        self.assertEqual(extract_year_columns(["", "2024 2023"]), {})
        self.assertEqual(
            extract_year_columns(["", "2024<br>2023"]), {1: None}
        )

    def test_header_row_below_title_row(self):
        rows = parse_markdown_table(table(
            "|Net sales:|||**Years ended**|**Years ended**||",
            "|---|---|---|---|---|---|",
            "||**September 28,**<br>**2024**||**September 30,**<br>"
            "**2023**||**September 24,**<br>**2022**|",
            "|Products|$ 294,866||$ 298,085||$ 316,199|",
        ))
        self.assertEqual(identify_header_rows(rows), [1])

    def test_year_change_column_is_allowed(self):
        rows = parse_markdown_table(table(
            "|(In millions)||**2024**|**2023**|**Change**|",
            "|---|---|---|---|---|",
            "|Revenue|$|245,122|211,915|16%|",
        ))
        self.assertEqual(identify_header_rows(rows), [0])


# ==========================================================
# 3. Year -> value mapping (Problems A, B, C)
# ==========================================================

class TestValueMapping(unittest.TestCase):

    def test_blank_spacer_columns(self):
        text = table(
            "| | 2024 | | 2023 | | 2022 |",
            "|---|---|---|---|---|---|",
            "| Total net sales | 391,035 | | 383,285 | | 394,328 |",
        )
        self.assertEqual(extract(text, "Revenue", 2024)["value"], 391035)
        self.assertEqual(extract(text, "Revenue", 2023)["value"], 383285)
        self.assertEqual(extract(text, "Revenue", 2022)["value"], 394328)

    def test_date_headers(self):
        text = table(
            "| | September 28, 2024 | | September 30, 2023 | | "
            "September 24, 2022 |",
            "|---|---|---|---|---|---|",
            "| Total net sales | 391,035 | | 383,285 | | 394,328 |",
        )
        result = extract(text, "Revenue", 2023)
        self.assertEqual(result["value"], 383285)
        self.assertEqual(
            result["matched_column"]["header"], "September 30, 2023"
        )

    def test_multi_row_header_with_different_widths(self):
        text = table(
            "| | Year Ended December 31, |",
            "|---|---|",
            "| | 2024 | 2023 | 2022 |",
            "| Net cash provided by operating activities | 14,923 | "
            "13,256 | 14,724 |",
        )
        result = extract(text, "Cash Flow from Operating Activities",
                         2023, section=CASH_FLOW)
        self.assertEqual(result["status"], STATUS_VERIFIED)
        self.assertEqual(result["value"], 13256)

    def test_apple_style_title_row_then_year_row(self):
        text = table(
            "|Net sales:|||**Years ended**|**Years ended**||",
            "|---|---|---|---|---|---|",
            "||**September 28,**<br>**2024**||**September 30,**<br>"
            "**2023**||**September 24,**<br>**2022**|",
            "|Total net sales|391,035||383,285||394,328|",
            "|Operating income|123,216||114,301||119,437|",
        )
        result = extract(text, "Operating Income")
        self.assertEqual(result["value"], 123216)
        self.assertEqual(result["confidence"], "high")

    def test_currency_in_separate_column(self):
        # "$" sits under the year header; the amount is in the next cell.
        text = table(
            "||2024||2023||",
            "|---|---|---|---|---|",
            "|Revenue|$|245,122|$|211,915|",
        )
        self.assertEqual(extract(text, "Revenue", 2024)["value"], 245122)
        self.assertEqual(extract(text, "Revenue", 2023)["value"], 211915)

    def test_currency_column_left_of_year_header(self):
        text = table(
            "|(In millions)||**2024**|**2023**|**Change**|",
            "|---|---|---|---|---|",
            "|Revenue|**$**|**245,122**$|211,915|16%|",
        )
        self.assertEqual(extract(text, "Revenue", 2024)["value"], 245122)
        self.assertEqual(extract(text, "Revenue", 2023)["value"], 211915)

    def test_percentage_columns_are_ignored(self):
        text = table(
            "||2024||Change||2023||Change||2022|",
            "|---|---|---|---|---|---|---|---|---|",
            "|Total net sales|$ 391,035||2 %|$ 383,285||(3)%||$ 394,328|",
        )
        self.assertEqual(extract(text, "Revenue", 2023)["value"], 383285)

    def test_parenthesized_negative_value(self):
        text = table(
            "||2024|2023|",
            "|---|---|---|",
            "|Operating income|(1,646)|788|",
        )
        self.assertEqual(extract(text, "Operating Income")["value"], -1646)

    def test_stacked_br_rows(self):
        text = table(
            "|**(In millions, except per share amounts)**||||",
            "|---|---|---|---|",
            "|**Year Ended June 30,**<br>Revenue:<br>Product<br>Service "
            "and other|**2024**<br>**$   64,773** <br>**180,349**|"
            "**2023**<br>$  64,699<br>147,216|**2022**<br>$   72,732<br> "
            "<br>125,538|",
            "|Total revenue|**245,122**|211,915|<br>198,270|",
            "|Operating income<br>Other income(expense),net|**109,433**<br>"
            "**(1,646)**|88,523<br>788|<br>83,383<br> <br>333|",
        )
        self.assertEqual(extract(text, "Revenue")["value"], 245122)
        self.assertEqual(extract(text, "Operating Income")["value"], 109433)
        self.assertEqual(
            extract(text, "Operating Income", 2022)["value"], 83383
        )

    def test_stacked_row_continued_in_next_row(self):
        text = table(
            "|**(In millions)**|||",
            "|---|---|---|",
            "|**June 30,**<br>Cash|**2024**<br>**$**<br>**18,315**|"
            "**2023**<br>$ 34,704|",
            "|Total assets<br>**Liabilities**<br>Current liabilities:<br>"
            "Accounts payable<br>Short-term debt|**$**<br>**512,163**|"
            "$411,976|",
            "||**$**<br>**21,996** <br>**6,693**|$ 18,095<br>0|",
        )
        rows = extract_table_rows(parse_markdown_table(text))
        labels = {row["label"]: row["cells"] for row in rows}
        self.assertEqual(labels["Total assets"][1:], ["512,163", "411,976"])
        self.assertEqual(labels["Short-term debt"][1:], ["6,693", "0"])
        self.assertEqual(
            extract(text, "Total Assets", section=BALANCE)["value"], 512163
        )

    def test_unalignable_stacked_cell_fails_loudly(self):
        text = table(
            "||2024|2023|",
            "|---|---|---|",
            "|Net income<br>Basic<br>Diluted|88,136<br>11.86|72,361<br>9.72|",
        )
        result = extract(text, "Net Income")
        self.assertIsNone(result["value"])
        self.assertEqual(result["status"], STATUS_UNRESOLVED)
        self.assertIn("UNALIGNED_STACKED_CELL", result["reason"])

    def test_wrapped_label(self):
        rows = extract_table_rows([[
            "Net income attributable to noncontrolling interests<br>"
            "in subsidiaries", "62", "", "(23)",
        ]])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["method"], "wrapped-label")

    def test_missing_fiscal_year_header(self):
        text = table(
            "|Line item|Amount|",
            "|---|---|",
            "|Total revenue|97,690|",
        )
        result = extract(text, "Revenue")
        self.assertEqual(result["status"], STATUS_UNRESOLVED)
        self.assertIsNone(result["value"])
        self.assertIn("NO_YEAR_HEADER", result["reason"])

    def test_target_year_not_in_header(self):
        text = table(
            "||2023|2022|",
            "|---|---|---|",
            "|Total revenue|96,773|81,462|",
        )
        result = extract(text, "Revenue", 2024)
        self.assertIsNone(result["value"])
        self.assertIn("YEAR_NOT_IN_HEADER", result["reason"])

    def test_duplicate_year_headers(self):
        text = table(
            "||**September 28,**<br>**2024**|**September 28,**<br>**2024**"
            "|**September 30,**<br>**2023**|",
            "|---|---|---|---|",
            "|Total assets|$ 364,980||$ 352,583|",
        )
        self.assertEqual(
            extract(text, "Total Assets", section=BALANCE)["value"], 364980
        )
        self.assertEqual(
            extract(text, "Total Assets", 2023, section=BALANCE)["value"],
            352583,
        )

    def test_duplicate_year_headers_with_two_values_is_ambiguous(self):
        text = table(
            "||2024|2024|2023|",
            "|---|---|---|---|",
            "|Total assets|364,980|1,000|352,583|",
        )
        result = extract(text, "Total Assets", section=BALANCE)
        self.assertIsNone(result["value"])
        self.assertIn("AMBIGUOUS_VALUE", result["reason"])

    def test_width_mismatch_uses_ordered_mapping_only_when_exact(self):
        good = table(
            "||2024||2023||2022|",
            "|---|---|---|---|---|---|",
            "|Total revenues|97,690|96,773|81,462|",
        )
        result = extract(good, "Revenue", 2023)
        self.assertEqual(result["value"], 96773)
        self.assertEqual(result["mapping_method"], "ordered")
        self.assertEqual(result["confidence"], "medium")

        bad = table(
            "||2024||2023||2022|",
            "|---|---|---|---|---|---|",
            "|Total revenues|97,690|96,773|",
        )
        result = extract(bad, "Revenue", 2023)
        self.assertIsNone(result["value"])
        self.assertIn("WIDTH_MISMATCH", result["reason"])

    def test_dash_value_is_not_zero(self):
        text = table("||2024|2023|", "|---|---|---|", "|Net income|—|5|")
        result = extract(text, "Net Income")
        self.assertIsNone(result["value"])
        self.assertIn("NIL_VALUE", result["reason"])


# ==========================================================
# 4. Evidence selection
# ==========================================================

class TestEvidenceSelection(unittest.TestCase):

    STATEMENT = table(
        "||2024|2023|",
        "|---|---|---|",
        "|Operating income|123,216|114,301|",
    )
    SEGMENT = table(
        "||2024|2023|",
        "|---|---|---|",
        "|Operating income|67,656|60,508|",
    )

    def test_consolidated_statement_beats_segment_disclosure(self):
        result = extract_kpi_value(
            [
                {"text": self.SEGMENT, "source": "r.md",
                 "section": "Note 13 – Segment Information and "
                            "Geographic Data"},
                {"text": self.STATEMENT, "source": "r.md",
                 "section": INCOME, "context": "(In millions)"},
            ],
            "Operating Income",
            2024,
        )
        self.assertEqual(result["status"], STATUS_VERIFIED)
        self.assertEqual(result["value"], 123216)
        self.assertEqual(len(result["disagreeing_evidence"]), 1)

    def test_segment_rows_alone_never_give_a_value(self):
        result = extract_kpi_value(
            [{"text": self.SEGMENT, "section": "Segment Information"}],
            "Operating Income",
            2024,
        )
        self.assertEqual(result["status"], STATUS_UNRESOLVED)
        self.assertIsNone(result["value"])

    def test_pro_forma_context_is_a_disclosure(self):
        result = extract_kpi_value(
            [{"text": self.SEGMENT, "section": "Activision Blizzard",
              "context": "Supplemental results on an unaudited pro forma "
                         "basis (In millions)"}],
            "Operating Income",
            2024,
        )
        self.assertEqual(result["status"], STATUS_UNRESOLVED)

    def test_conflicting_statement_evidence_is_rejected(self):
        result = extract_kpi_value(
            [
                {"text": self.STATEMENT, "section": INCOME},
                {"text": self.SEGMENT, "section": INCOME},
            ],
            "Operating Income",
            2024,
        )
        self.assertEqual(result["status"], STATUS_CONFLICT)
        self.assertIsNone(result["value"])
        self.assertEqual(len(result["disagreeing_evidence"]), 2)

    def test_agreeing_sources_are_counted(self):
        result = extract_kpi_value(
            [
                {"text": self.STATEMENT, "section": INCOME},
                {"text": self.STATEMENT, "section": "Note 3 - EPS"},
            ],
            "Operating Income",
            2024,
        )
        self.assertEqual(result["value"], 123216)
        self.assertEqual(result["supporting_sources"], 1)

    def test_comprehensive_income_is_not_the_income_statement(self):
        result = extract_kpi_value(
            [
                {"text": self.STATEMENT,
                 "section": "COMPREHENSIVE INCOME STATEMENTS"},
            ],
            "Operating Income",
            2024,
        )
        self.assertEqual(result["statement_type"], "supporting table")
        self.assertEqual(result["confidence"], "medium")

    def test_not_found(self):
        result = extract("|a|b|\n|---|---|\n|x|1|", "Revenue")
        self.assertEqual(result["status"], STATUS_NOT_FOUND)

    def test_evidence_fields_are_complete(self):
        result = extract(self.STATEMENT, "Operating Income")
        for key in [
            "company", "fiscal_year", "kpi", "value", "unit",
            "matched_row", "matched_column", "statement_section",
            "source_file", "status", "confidence",
        ]:
            self.assertIn(key, result)
            self.assertIsNotNone(result[key], key)
        self.assertEqual(result["unit"], "millions")

    def test_langchain_like_documents_are_accepted(self):

        class Doc:
            def __init__(self, text, metadata):
                self.page_content = text
                self.metadata = metadata

        result = extract_kpi_value(
            [Doc(self.STATEMENT, {
                "section": INCOME, "source_file": "2024_X.pdf",
                "table_unit": "USD millions",
            })],
            "Operating Income",
            2024,
        )
        self.assertEqual(result["value"], 123216)
        self.assertEqual(result["unit"], "USD millions")
        self.assertEqual(result["source_file"], "2024_X.pdf")


class TestUnitsAndSections(unittest.TestCase):

    def test_unit_detection(self):
        self.assertEqual(
            detect_financial_unit(
                "(In millions, except number of shares, which are "
                "reflected in thousands)", "", "|Products|$ 294,866|"
            ),
            "USD millions",
        )
        self.assertEqual(
            detect_financial_unit("(Dollars in thousands)"),
            "USD thousands",
        )
        self.assertEqual(detect_financial_unit("no unit"), "not stated")

    def test_unit_heading(self):
        self.assertTrue(is_unit_heading("**(In millions)**"))
        self.assertTrue(
            is_unit_heading("(In millions, except per share amounts)")
        )
        self.assertFalse(is_unit_heading("BALANCE SHEETS"))
        self.assertFalse(is_unit_heading(
            "Consolidated Statements of Operations (in millions)"
        ))

    def test_unit_heading_does_not_replace_section(self):
        markdown = table(
            "## **BALANCE SHEETS**",
            "",
            "## **(In millions)**",
            "",
            "|**(In millions)**|||",
            "|---|---|---|",
            "|Total liabilities|**243,686**|205,753|",
        )
        tables = iter_markdown_tables(markdown)
        self.assertEqual(tables[0]["section"], "**BALANCE SHEETS**")
        self.assertIn("In millions", tables[0]["context"])


# ==========================================================
# 5. Chunking keeps fiscal-year headers (Problem D)
# ==========================================================

class _WordTokenizer:
    """Stand-in for the embedding tokenizer: one token per word/symbol."""

    def encode(self, text, add_special_tokens=False):
        return re.findall(r"\w+|[^\w\s]", text)


class _FakeEmbeddings:
    tokenizer = _WordTokenizer()


class TestChunkerHeaders(unittest.TestCase):

    def setUp(self):
        try:
            from ingestion.semantic_chunker import parse_markdown
        except ImportError as error:
            self.skipTest(f"chunker dependencies missing: {error}")

        self.parse_markdown = parse_markdown

    def large_table(self):
        lines = [
            "## **CONSOLIDATED STATEMENTS OF OPERATIONS**",
            "",
            "(In millions)",
            "",
            "|Net sales:|||**Years ended**|**Years ended**||",
            "|---|---|---|---|---|---|",
            "||**September 28,**<br>**2024**||**September 30,**<br>"
            "**2023**||**September 24,**<br>**2022**|",
        ]
        for number in range(60):
            lines.append(
                f"|Line item number {number}|{1000 + number:,}||"
                f"{2000 + number:,}||{3000 + number:,}|"
            )
        lines.append("|Operating income|123,216||114,301||119,437|")
        return "\n".join(lines)

    def test_every_chunk_repeats_all_header_rows(self):
        blocks = self.parse_markdown(self.large_table(), _FakeEmbeddings())
        tables = [b for b in blocks if b["type"] == "table"]

        self.assertGreater(len(tables), 1, "table should be split")

        for block in tables:
            lines = block["text"].splitlines()
            self.assertTrue(lines[0].startswith("|Net sales:"))
            self.assertTrue(lines[1].startswith("|---"))
            self.assertIn("September 28,", lines[2])
            self.assertEqual(block["header_rows"], 3)
            self.assertEqual(
                block["section"],
                "**CONSOLIDATED STATEMENTS OF OPERATIONS**",
            )
            self.assertEqual(block["table_unit"], "millions")

        # No data row is lost or duplicated by the split.
        data_rows = [
            line for block in tables
            for line in block["text"].splitlines()[3:]
        ]
        self.assertEqual(len(data_rows), 61)

    def test_last_chunk_alone_gives_the_right_value(self):
        blocks = self.parse_markdown(self.large_table(), _FakeEmbeddings())
        last = [b for b in blocks if b["type"] == "table"][-1]

        self.assertGreater(last["table_group"], 0)

        result = extract_kpi_value(
            [{"text": last["text"], "section": last["section"],
              "context": last["table_context"]}],
            "Operating Income",
            2024,
        )
        self.assertEqual(result["status"], STATUS_VERIFIED)
        self.assertEqual(result["value"], 123216)

    def test_continuation_rows_stay_in_the_same_chunk(self):
        from ingestion.semantic_chunker import group_continuation_rows

        units = group_continuation_rows([
            "|Total assets<br>Current liabilities:<br>Debt|$<br>512,163|",
            "||$<br>6,693|",
            "|Total liabilities|243,686|",
        ])
        self.assertEqual([len(unit) for unit in units], [2, 1])


# ==========================================================
# 6. Regression: real annual reports (values in USD millions)
# ==========================================================

EXPECTED_2024 = {
    "Apple": {
        "Revenue": 391035,
        "Net Income": 93736,
        "Operating Income": 123216,
        "Cash Flow from Operating Activities": 118254,
        "Total Assets": 364980,
        "Total Liabilities": 308030,
    },
    "Microsoft": {
        "Revenue": 245122,
        "Net Income": 88136,
        "Operating Income": 109433,
        "Cash Flow from Operating Activities": 118548,
        "Total Assets": 512163,
        "Total Liabilities": 243686,
    },
    "Tesla": {
        "Revenue": 97690,
        "Net Income": 7153,
        "Operating Income": 7076,
        "Cash Flow from Operating Activities": 14923,
        "Total Assets": 122070,
        "Total Liabilities": 48390,
    },
}


class TestAnnualReportRegression(unittest.TestCase):

    def check_company(self, company):
        path = MARKDOWN_DIR / f"2024_{company}.md"

        if not path.exists():
            self.skipTest(f"{path} not found")

        results = extract_kpis_from_markdown_file(path, 2024, company)

        for kpi, expected in EXPECTED_2024[company].items():
            with self.subTest(company=company, kpi=kpi):
                result = results[kpi]
                self.assertEqual(
                    result["status"], STATUS_VERIFIED, result["reason"]
                )
                self.assertEqual(result["value"], expected)
                self.assertEqual(result["unit"], "USD millions")
                self.assertEqual(
                    result["statement_type"],
                    "primary consolidated statement",
                )
                self.assertIn("2024", result["matched_column"]["header"])

    def test_apple(self):
        self.check_company("Apple")

    def test_microsoft(self):
        self.check_company("Microsoft")

    def test_tesla(self):
        self.check_company("Tesla")


if __name__ == "__main__":
    unittest.main(verbosity=2)
