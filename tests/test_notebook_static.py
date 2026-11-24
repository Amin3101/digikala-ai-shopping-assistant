import ast
import unittest
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "Final_Merged_Project.ipynb"


class NotebookStaticTests(unittest.TestCase):
    def test_notebook_is_valid_nbformat(self):
        notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
        self.assertGreater(len(notebook.cells), 0)

    def test_every_code_cell_parses(self):
        notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertGreater(len(code_cells), 0)
        for index, cell in enumerate(code_cells):
            with self.subTest(code_cell=index):
                ast.parse(cell.source)

    def test_key_pipeline_fixes_are_present(self):
        notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
        all_code = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )
        self.assertIn("PRODUCTS_DEDUPLICATED", all_code)
        self.assertIn("review_record_key", all_code)
        self.assertIn("comment_full_audit_columns", all_code)
        self.assertIn("rate BETWEEN 1 AND 5", all_code)


if __name__ == "__main__":
    unittest.main()
