"""Schema serialization and normalization for the four experimental arms."""

import re
from dataclasses import dataclass
from pathlib import Path

DIN_EXAMPLES = Path(__file__).with_name("din_sql_spider_prompt.txt").read_text(encoding="utf-8")
DIN_INSTRUCTION = "# Find the schema_links for generating SQL queries for each question based on the database schema and Foreign keys.\n"
LINK_LINE = re.compile(r"(?im)^\s*(?:\*\*)?schema[ _-]+links(?:\*\*)?\s*:(?:\s*\*\*)?\s*\[")
IDENTIFIER_WRAPPERS = str.maketrans("", "", '"`[]')


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def normalized(reference):
    return re.sub(r"\s*\.\s*", ".", reference.translate(IDENTIFIER_WRAPPERS).strip()).casefold()


@dataclass
class Selection:
    tables: set
    columns: set
    discarded: list


class Schema:
    def __init__(self, schema):
        self.names = schema["table_names_original"]
        self.project_names = schema["table_names"]
        self.table_index = {
            normalized(name): index
            for index, pair in enumerate(zip(self.names, self.project_names))
            for name in pair
        }
        self.columns = {}
        self.column_index = {}
        for index, (table, name) in enumerate(schema["column_names_original"]):
            if table < 0:
                continue
            project_name = schema["column_names"][index][1]
            self.columns[index] = (table, name, project_name, schema["column_types"][index])
            self.column_index[normalized(f"{self.names[table]}.{name}")] = index
            self.column_index[normalized(f"{self.project_names[table]}.{project_name}")] = index
        self.foreign_keys = tuple(dict.fromkeys(map(tuple, schema["foreign_keys"])))
        self.primary_keys = tuple(tuple(key) if isinstance(key, list) else (key,) for key in schema["primary_keys"])

    def full(self):
        return Selection(set(range(len(self.names))), set(self.columns), [])

    def select(self, names, references):
        tables = {self.table_index[normalized(name)] for name in names if normalized(name) in self.table_index}
        columns = set()
        discarded = []
        for reference in references:
            parts = [normalized(part) for part in reference.split("=")]
            if len(parts) == 2 and all(part in self.column_index for part in parts):
                columns.update(self.column_index[part] for part in parts)
                continue
            part = parts[0]
            if len(parts) == 1 and part in self.column_index:
                columns.add(self.column_index[part])
            elif len(parts) == 1 and part.endswith(".*") and part[:-2] in self.table_index:
                table = self.table_index[part[:-2]]
                tables.add(table)
                columns.update(index for index, column in self.columns.items() if column[0] == table)
            elif len(parts) == 1 and part in self.table_index:
                tables.add(self.table_index[part])
            elif reference.strip().upper() != "NONE":
                discarded.append(reference)
        tables.update(self.columns[index][0] for index in columns)
        return Selection(tables, columns, discarded)

    def qualified(self, index, quoted=False):
        table, name, _, _ = self.columns[index]
        if quoted:
            return f"{quote(self.names[table])}.{quote(name)}"
        return f"{self.names[table]}.{name}"

    def generator_schema(self, selection):
        lines = []
        for table in sorted(selection.tables):
            fields = [
                f"{quote(name)} {kind}"
                for index, (owner, name, _, kind) in self.columns.items()
                if owner == table and index in selection.columns
            ]
            for key in self.primary_keys:
                if all(index in selection.columns and self.columns[index][0] == table for index in key):
                    fields.append("PRIMARY KEY (" + ", ".join(quote(self.columns[index][1]) for index in key) + ")")
            fields_text = ", ".join(fields) if fields else "no columns provided"
            lines.append(f"Table {quote(self.names[table])} ({fields_text})")
        for first, second in self.foreign_keys:
            if first in selection.columns and second in selection.columns:
                lines.append(f"Foreign key {self.qualified(first, True)} = {self.qualified(second, True)}")
        return "\n".join(lines)

    def attributes_input(self, tables):
        lines = []
        for table in tables:
            table_index = self.table_index[normalized(table)]
            lines.extend((f"TABLE: {table}", "COLUMNS:"))
            lines.extend(f"- {name}" for owner, _, name, _ in self.columns.values() if owner == table_index)
        return "\n".join(lines) + "\n"

    def din_prompt(self, question):
        lines = []
        for index, table in sorted(enumerate(self.names), key=lambda pair: pair[1]):
            columns = [name for owner, name, _, _ in self.columns.values() if owner == index]
            lines.append(f"Table {table}, columns = [{','.join(['*', *columns])}]")
        keys = ",".join(f"{self.qualified(a)} = {self.qualified(b)}" for a, b in self.foreign_keys)
        lines.append(f"Foreign_keys = [{keys}]")
        lines.append(f'Q: "{question}"\nA: Let’s think step by step.')
        return DIN_INSTRUCTION + DIN_EXAMPLES + "\n".join(lines)


def din_references(answer):
    """Read the final Schema_links list, preserving quoted commas and SQL brackets."""
    matches = list(LINK_LINE.finditer(answer))
    if not matches:
        return None
    items, item_start, quote_char = [], matches[-1].end(), None
    for pos in range(item_start, len(answer)):
        char = answer[pos]
        if quote_char:
            if char == quote_char:
                quote_char = None
        elif char in {'"', "`", "["} or (char == "'" and not answer[item_start:pos].strip()):
            quote_char = "]" if char == "[" else char
        elif char in {",", "]"}:
            item = answer[item_start:pos].strip()
            if item:
                items.append(item)
            if char == "]":
                return items
            item_start = pos + 1
    return None
