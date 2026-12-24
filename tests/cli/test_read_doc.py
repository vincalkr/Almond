#!/usr/bin/env python3
"""Unit tests for CLI PDF/document attachment helpers (/read and Ctrl+V paste)."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import almond_cli as cli  # noqa: E402


def _make_pdf(text: str) -> bytes:
    esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({esc}) Tj ET\n".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"endstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for o in objs:
        offs.append(len(out))
        out.extend(o)
    xref = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offs:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


class TestReadDocCli(unittest.TestCase):
    def test_parse_read_arg_with_spaces_and_pages(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "my report.pdf"
            p.write_bytes(_make_pdf("Sample"))
            got_p, got_pg = cli._parse_read_arg(str(p))
            self.assertEqual(got_p, p)
            self.assertIsNone(got_pg)

            got_p2, got_pg2 = cli._parse_read_arg(f"{p} 1-2")
            self.assertEqual(got_p2, p)
            self.assertEqual(got_pg2, "1-2")

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext not installed")
    def test_attach_pdf_extracts_text(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sample.pdf"
            p.write_bytes(_make_pdf("CLI PDF test 77"))
            tag, note = cli._attach_file(p)
            try:
                self.assertEqual(tag, "[File sample.pdf]")
                self.assertIn("sample.pdf: 1 page", note)
                self.assertIn("CLI PDF test 77", cli.PASTES[tag])
            finally:
                cli.PASTES.pop(tag, None)

    def test_attach_binary_non_doc_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "blob.bin"
            p.write_bytes(b"\x00\x01\x02\x03")
            tag, note = cli._attach_file(p)
            self.assertIsNone(tag)
            self.assertIn("not a text file", note)


if __name__ == "__main__":
    unittest.main()
