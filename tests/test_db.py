from petrolab.db.schema import init_db


def test_schema_creation(tmp_path) -> None:
    connection = init_db(tmp_path / "test.sqlite")
    names = {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    assert {"projects", "wells", "curves", "tool_runs"}.issubset(names)
    connection.close()
