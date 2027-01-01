import copy
import unittest

from knotrail_boundary import RELEASES, in_graph, in_source, in_toml, problems

DEPENDENCY = {"name": "knotrail", "source": RELEASES, "req": "=0.11.0", "path": None,
              "uses_default_features": False, "features": []}
GRAPH = {
    "workspace_members": ["q"],
    "packages": [
        {"id": "q", "name": "qlm-block", "version": "1.0.0", "source": None,
         "dependencies": [DEPENDENCY]},
        {"id": "k", "name": "knotrail", "version": "0.11.0", "source": RELEASES,
         "dependencies": [{"name": "rusqlite", "source": RELEASES, "req": "^0.1", "path": None}]},
    ],
    "resolve": {"nodes": [{"id": "q", "features": ["default"]}, {"id": "k", "features": []}]},
}


class Boundary(unittest.TestCase):
    def changed(self, package, **fields):
        graph = copy.deepcopy(GRAPH)
        target = graph["packages"][package]
        (target["dependencies"][0] if package == 0 else target).update(fields)
        return list(in_graph(graph))

    def test_a_release_passes_with_its_own_storage(self):
        self.assertEqual(list(in_graph(GRAPH)), [])

    def test_every_other_source_is_refused(self):
        for source in ("git+https://github.com/chrishayuk/knotrail.git?rev=1#1", None):
            self.assertEqual(len(self.changed(1, source=source)), 1)
            self.assertEqual(len(self.changed(0, source=source)), 1)
        self.assertEqual(len(self.changed(0, path="/work/knotrail")), 1)

    def test_a_range_of_versions_is_refused(self):
        for req in ("^0.11.0", "*", "=0.11", ">=0.11.0"):
            self.assertEqual(len(self.changed(0, req=req)), 1, req)

    def test_an_unreviewed_feature_is_refused(self):
        self.assertEqual(len(self.changed(0, uses_default_features=True)), 1)
        self.assertEqual(len(self.changed(0, features=["compute", "query"])), 2)
        self.assertEqual(self.changed(0, features=["sqlite"]), [])
        graph = copy.deepcopy(GRAPH)
        graph["resolve"]["nodes"][1]["features"] = ["sqlite", "ordered2", "digest", "compute"]
        self.assertEqual(len(list(in_graph(graph))), 1)

    def test_storage_below_the_api_is_refused(self):
        self.assertEqual(len(self.changed(0, name="rusqlite")), 1)

    def test_redirected_sources_are_refused(self):
        for text in ('[patch.crates-io]\nknotrail = { path = "../knotrail" }',
                     '[replace]\n"knotrail:0.11.0" = { path = "../k" }', 'paths = ["../knotrail"]',
                     '[source.crates-io]\nreplace-with = "local"'):
            self.assertEqual(len(list(in_toml("Cargo.toml", text))), 1, text)
        self.assertEqual(list(in_toml("Cargo.toml", '[dependencies]\nknotrail = "=0.11.0"')), [])

    def test_included_files_are_refused(self):
        for text in ('include!("../../knotrail/src/walk.rs");', '#[path = "../knotrail/src/rows.rs"]\nmod rows;'):
            self.assertEqual(len(list(in_source("a.rs", text))), 1, text)
        self.assertEqual(list(in_source("a.rs", "use knotrail::walk::walk;")), [])

    def test_this_tree(self):
        self.assertEqual(list(problems()), [])


if __name__ == "__main__":
    unittest.main()
