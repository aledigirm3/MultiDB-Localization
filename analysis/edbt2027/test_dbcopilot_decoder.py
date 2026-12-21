import unittest
from types import SimpleNamespace

from dbcopilot_evaluation import terminal_aware_prefix


class Tokenizer:
    sep_token_id = 99
    names = {11: "players", 12: "matches", 13: "rankings"}

    def decode(self, tokens):
        return self.names[tokens[-1]]


class Constraint:
    def __init__(self, database, tables):
        self.database = database
        self.tables = tables

    def __call__(self, prefix):
        return [99, 1]

    def get_exist_schemas(self, prefix):
        return self.database, self.tables


class TerminalSchemaTest(unittest.TestCase):
    def make_allowed(self, database, tables, edges):
        return terminal_aware_prefix(Constraint(database, tables), Tokenizer(), edges,
                                     lambda name, db: (name, db))

    def test_completed_cycle_only_allows_end(self):
        graph = {
            ("players", "wta"): [SimpleNamespace(name="matches")],
            ("matches", "wta"): [SimpleNamespace(name="rankings")],
            ("rankings", "wta"): [],
        }
        allowed = self.make_allowed("wta", ["players", "matches"], graph)
        self.assertEqual(allowed((0, 7, 99, 11, 99, 12, 99, 13)), [1])

    def test_isolated_first_table_only_allows_end(self):
        allowed = self.make_allowed("wta", [], {("players", "wta"): []})
        self.assertEqual(allowed((0, 7, 99, 11)), [1])

    def test_remaining_neighbor_keeps_separator(self):
        graph = {("players", "wta"): [SimpleNamespace(name="matches")]}
        allowed = self.make_allowed("wta", [], graph)
        self.assertEqual(allowed((0, 7, 99, 11)), [99, 1])

    def test_completed_database_keeps_separator(self):
        allowed = self.make_allowed(None, [], {})
        self.assertEqual(allowed((0, 7)), [99, 1])
