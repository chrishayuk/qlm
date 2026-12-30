import unittest
from public_api import errors

class Boundary(unittest.TestCase):
    def test_private_path_even_under_alias(self):
        names = ["qlm-foundation", "qlm-api", "qlm-cli", "qlm-server", "qlm-python"]
        packages = [dict(name=n, id=n, dependencies=[]) for n in names]
        graph = dict(workspace_members=names, packages=packages)
        self.assertEqual(list(errors(graph)), [])
        for dep in ["qlm-foundation", "knotrail", "qlm-block"]:
            packages[-1]["dependencies"] = [dict(name=dep, rename="api")]
            self.assertEqual(len(list(errors(graph))), 1)
        packages[-1]["dependencies"] = [dict(name="qlm-api")]
        self.assertEqual(list(errors(graph)), [])
