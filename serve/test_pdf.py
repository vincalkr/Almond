#!/usr/bin/env python3
"""Unit tests for native inline PDF/document block extraction in serve/frontend.py."""

import base64
import shutil
import unittest

from serve import frontend


def _make_pdf(text: str) -> bytes:
    """Minimal valid single-page PDF containing `text` (no external libraries needed)."""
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


class TestPdfDocuments(unittest.TestCase):
    def test_anthropic_document_text(self):
        req = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "document", "title": "notes.txt", "source": {"type": "text", "data": "alpha beta"}},
                    {"type": "text", "text": "summarize"},
                ],
            }]
        }
        msgs, _, _ = frontend.anthropic_to_messages(req)
        self.assertEqual(len(msgs), 1)
        self.assertIn("[notes.txt]\nalpha beta", msgs[0]["content"])
        self.assertIn("summarize", msgs[0]["content"])

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext not installed")
    def test_anthropic_document_pdf_base64(self):
        b64 = base64.b64encode(_make_pdf("Hello Anthropic PDF 42")).decode("ascii")
        req = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "document", "title": "spec.pdf",
                     "source": {"type": "base64", "media_type": "application/pdf", "data": b64}},
                    {"type": "text", "text": "what number?"},
                ],
            }]
        }
        msgs, _, _ = frontend.anthropic_to_messages(req)
        self.assertIn("[spec.pdf: 1 page]", msgs[0]["content"])
        self.assertIn("Hello Anthropic PDF 42", msgs[0]["content"])
        self.assertIn("what number?", msgs[0]["content"])

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext not installed")
    def test_openai_file_pdf_data_url(self):
        b64 = base64.b64encode(_make_pdf("Hello OpenAI PDF 99")).decode("ascii")
        req = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "file", "file": {"filename": "inv.pdf",
                                              "file_data": f"data:application/pdf;base64,{b64}"}},
                    {"type": "text", "text": "read it"},
                ],
            }]
        }
        msgs, _, _ = frontend.openai_to_messages(req)
        self.assertIn("[inv.pdf: 1 page]", msgs[0]["content"])
        self.assertIn("Hello OpenAI PDF 99", msgs[0]["content"])

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext not installed")
    def test_anthropic_pdf_alongside_image(self):
        b64 = base64.b64encode(_make_pdf("With image")).decode("ascii")
        req = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "document", "title": "a.pdf",
                     "source": {"type": "base64", "media_type": "application/pdf", "data": b64}},
                ],
            }]
        }
        msgs, _, _ = frontend.anthropic_to_messages(req)
        self.assertIsInstance(msgs[0]["content"], list)
        self.assertEqual(msgs[0]["content"][0]["type"], "image")
        self.assertEqual(msgs[0]["content"][1]["type"], "text")
        self.assertIn("With image", msgs[0]["content"][1]["text"])

    def test_rejects_invalid_base64_and_non_inline_file(self):
        with self.assertRaises(ValueError):
            frontend.extract_document_text({
                "type": "document",
                "source": {"type": "base64", "media_type": "application/pdf", "data": "!!!not-b64!!!"},
            })
        with self.assertRaises(ValueError):
            frontend.extract_document_text({
                "type": "file",
                "file": {"filename": "/etc/passwd", "file_data": "file:///etc/passwd"},
            })
        with self.assertRaises(ValueError):
            frontend.extract_document_text({
                "type": "document",
                "source": {"type": "url", "url": "https://example.com/a.pdf"},
            })


if __name__ == "__main__":
    unittest.main()
