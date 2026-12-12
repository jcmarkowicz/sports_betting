"""Shared runtime code must not depend on the historical experiments folder."""
import ast
import json
from pathlib import Path
import unittest


class RiskManagementBoundaryTests(unittest.TestCase):
    def test_runtime_and_notebooks_have_no_risk_management_imports(self):
        root = Path(__file__).resolve().parents[1]
        for directory in ('src/ufc_betting', 'StreamlitPages', 'Notebooks'):
            for path in (root / directory).rglob('*'):
                if 'RiskManagement' in path.parts or path.suffix not in ('.py', '.ipynb'):
                    continue
                text = path.read_text(encoding='utf-8')
                if path.suffix == '.ipynb':
                    sources = [''.join(cell.get('source', [])) for cell in json.loads(text)['cells']
                               if cell.get('cell_type') == 'code']
                    # Notebook magics need not parse as Python; inspect import statements only.
                    sources = ['\n'.join(line for line in source.splitlines()
                                         if line.lstrip().startswith(('from ', 'import ')))
                               for source in sources]
                    for source in sources:
                        self.assertNotIn('RiskManagement', source, str(path))
                else:
                    for node in ast.walk(ast.parse(text)):
                        if isinstance(node, ast.ImportFrom):
                            self.assertNotIn('RiskManagement', node.module or '', str(path))
                        elif isinstance(node, ast.Import):
                            for alias in node.names:
                                self.assertNotIn('RiskManagement', alias.name, str(path))
