"""Regression tests for document extraction boundaries and content integrity."""
import os
import tempfile
import unittest
import zipfile

from core.document_extraction import Cancelled, DocumentExtractor


def make_extractor(**kwargs):
    temp = tempfile.TemporaryDirectory()
    extractor = DocumentExtractor(
        settings={
            "ocr_mode": "auto", "ocr_engine": "tesseract",
            "ocr_lang": "rus+eng", "ocr_workers": 1,
            "ocr_preprocess": False, "pdf_tables": False,
            "tesseract_cmd": "tesseract", "abbyy_fallback": True,
            "abbyy_embedded_images": False, "abbyy_cmd": "",
            "abbyy_lang": "Russian English", "abbyy_timeout": 1200,
            "max_pdf_pages": 0, "ocr_dpi": 300,
        },
        data_dir=temp.name, base_dir=temp.name, **kwargs,
    )
    return temp, extractor


class DocumentExtractorTests(unittest.TestCase):
    def setUp(self):
        self.temp, self.extractor = make_extractor()
        self.addCleanup(self.temp.cleanup)

    def test_text_file_preserves_utf8_content_and_contract(self):
        path = os.path.join(self.temp.name, "source.txt")
        content = "Заголовок\nТехническое обозначение ABC-123\nПоследняя строка"
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(content)
        self.assertEqual(
            self.extractor.extract(path, ".txt", lambda _message: None),
            ([(None, content)], 1, 0),
        )

    def test_text_decoder_supports_utf16_and_cp1251(self):
        expected = "Проверка кодировки"
        self.assertEqual(self.extractor._decode_text(expected.encode("utf-16")), expected)
        self.assertEqual(self.extractor._decode_text(expected.encode("cp1251")), expected)

    def test_docx_extracts_paragraphs_and_table_cells_without_reordering(self):
        path = os.path.join(self.temp.name, "source.docx")
        document = '''<?xml version="1.0" encoding="UTF-8"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p><w:r><w:t>Первый абзац</w:t></w:r></w:p>
            <w:tbl><w:tr>
              <w:tc><w:p><w:r><w:t>Ячейка A</w:t></w:r></w:p></w:tc>
              <w:tc><w:p><w:r><w:t>Ячейка B</w:t></w:r></w:p></w:tc>
            </w:tr></w:tbl>
            <w:p><w:r><w:t>Последний абзац</w:t></w:r></w:p>
          </w:body>
        </w:document>'''.encode("utf-8")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", document)
        result = self.extractor.extract(path, ".docx", lambda _message: None)
        self.assertEqual(result[1:], (1, 0))
        self.assertEqual(
            result[0][0][1],
            "Первый абзац\n\nЯчейка A | Ячейка B\n\nПоследний абзац",
        )
        self.assertFalse(getattr(self.extractor._ctx, "embedded", False))

    def test_docx_missing_body_is_reported_as_invalid(self):
        path = os.path.join(self.temp.name, "broken.docx")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                "word/document.xml",
                b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>',
            )
        with self.assertRaisesRegex(RuntimeError, "нет тела документа"):
            self.extractor.extract(path, ".docx", lambda _message: None)
        self.assertFalse(getattr(self.extractor._ctx, "embedded", False))

    def test_docx_unpacked_size_limit_is_enforced(self):
        limited = DocumentExtractor(
            settings=self.extractor.settings, data_dir=self.temp.name,
            base_dir=self.temp.name, max_docx_unpacked=16,
        )
        path = os.path.join(self.temp.name, "oversized.docx")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", b"x" * 64)
        with self.assertRaisesRegex(RuntimeError, "лимит распакованного размера"):
            limited.extract(path, ".docx", lambda _message: None)

    def test_extraction_cancellation_exception_is_shared(self):
        self.assertIs(Cancelled, self.extractor.cancelled)


if __name__ == "__main__":
    unittest.main()
