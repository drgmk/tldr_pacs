"""Tests for the MySQL-dump -> SQLite text translation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from convert_to_sqlite import _clean_sql


class TestCleanSql:
    def test_escaped_single_quote_becomes_doubled(self):
        assert _clean_sql(r"VALUES ('Kapteyn\'s star')") == "VALUES ('Kapteyn''s star')"

    def test_doubled_quote_preserved(self):
        assert _clean_sql("VALUES ('it''s')") == "VALUES ('it''s')"

    def test_escaped_backslash_decodes_to_single(self):
        assert _clean_sql(r"VALUES ('a\\b')") == r"VALUES ('a\b')"

    def test_escaped_double_quote(self):
        assert _clean_sql(r"VALUES ('say \"hi\"')") == 'VALUES (\'say "hi"\')'

    def test_newline_escape_decodes(self):
        assert _clean_sql(r"VALUES ('l1\nl2')") == "VALUES ('l1\nl2')"

    def test_backtick_identifier_becomes_double_quote(self):
        assert _clean_sql("CREATE TABLE `t` (`a` int)") == 'CREATE TABLE "t" ("a" int)'

    def test_backtick_inside_string_is_preserved(self):
        # backticks in string DATA must not be turned into double quotes
        assert _clean_sql("VALUES ('a`b')") == "VALUES ('a`b')"

    def test_unknown_escape_drops_backslash(self):
        # MySQL string semantics: \X for unmapped X decodes to X
        assert _clean_sql(r"VALUES ('50\% done')") == "VALUES ('50% done')"
