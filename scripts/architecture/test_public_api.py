import unittest
from public_api import errors


class Boundary(unittest.TestCase):
    def setUp(self):
        names = ["qlm-lexical", "qlm-foundation", "qlm-api", "qlm-cli", "qlm-server", "qlm-python"]
        self.packages = {n: dict(name=n, id=n, dependencies=[]) for n in names}
        self.graph = dict(workspace_members=names, packages=list(self.packages.values()))

    def test_private_dependencies_including_renames(self):
        for owner, package in self.packages.items():
            for dependency, allowed in [
                ("knotrail", {"qlm-foundation", "qlm-lexical"}),
                ("knotrail-learn", {"qlm-foundation", "qlm-lexical"}),
                ("qlm-lexical", {"qlm-foundation"}),
                ("qlm-foundation", {"qlm-api"}),
                ("qlm-api", {"qlm-cli", "qlm-server", "qlm-python"}),
                ("qlm-block", set()),
            ]:
                with self.subTest(owner=owner, dependency=dependency):
                    package["dependencies"] = [dict(name=dependency, rename="private", optional=True)]
                    self.assertEqual(len(list(errors(self.graph))), int(owner not in allowed))
            package["dependencies"] = []

    def test_unlisted_local_path(self):
        self.packages["qlm-api"]["dependencies"] = [dict(name="other", path="/local")]
        self.assertEqual(len(list(errors(self.graph))), 1)
