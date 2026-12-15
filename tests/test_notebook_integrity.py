from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestNotebookIntegrity(unittest.TestCase):
    def _load_notebook(self, name: str) -> dict:
        path = PROJECT_ROOT / "notebooks" / name
        self.assertTrue(path.is_file(), f"Missing notebook: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_colab_comfyui_notebook_syntax_and_metadata(self) -> None:
        nb = self._load_notebook("colab_comfyui.ipynb")
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(nb["metadata"].get("accelerator"), "GPU")

        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 2)

        full_code = ""
        for idx, cell in enumerate(code_cells):
            source = "".join(cell.get("source", []))
            full_code += "\n" + source
            # Ensure every Python cell has valid syntax
            ast.parse(source, filename=f"colab_comfyui_cell_{idx}.py")

        for required_param in (
            "DRIVE_ROOT",
            "TUNNEL",
            "VRAM_MODE",
            "ENV_MODE",
            "RESTORE_ENV_SNAPSHOT",
            "SAVE_ENV_SNAPSHOT",
            "AUTH_PASSWORD",
            "ComfyUIRunner",
        ):
            self.assertIn(required_param, full_code)

    def test_download_models_notebook_syntax(self) -> None:
        nb = self._load_notebook("download_models.ipynb")
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 3)
        for idx, cell in enumerate(code_cells):
            source = "".join(cell.get("source", []))
            ast.parse(source, filename=f"download_models_cell_{idx}.py")


if __name__ == "__main__":
    unittest.main()
