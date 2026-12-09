"""SQLite schema and connection helpers for PetroLab."""

from __future__ import annotations

import sqlite3
from pathlib import Path

DDL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS wells (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id  INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    api         TEXT,
    field_name  TEXT,
    country     TEXT,
    datum       TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(project_id, name)
);

CREATE TABLE IF NOT EXISTS curves (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    well_id     INTEGER NOT NULL REFERENCES wells(id) ON DELETE CASCADE,
    mnemonic    TEXT NOT NULL,
    unit        TEXT,
    description TEXT,
    data_json   TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(well_id, mnemonic)
);

CREATE TABLE IF NOT EXISTS tool_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id   INTEGER REFERENCES projects(id) ON DELETE SET NULL,
    well_id      INTEGER REFERENCES wells(id) ON DELETE SET NULL,
    tool_name    TEXT NOT NULL,
    inputs_json  TEXT NOT NULL,
    outputs_json TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def connect(path: str | Path = "petrolab.sqlite") -> sqlite3.Connection:
    """Open a SQLite connection and enable useful defaults."""
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db(path: str | Path = "petrolab.sqlite") -> sqlite3.Connection:
    """Create the PetroLab schema if it does not exist and return the connection."""
    connection = connect(path)
    connection.executescript(DDL)
    connection.commit()
    return connection
