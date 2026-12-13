"""Atomic request reservations shared by sessions on one app instance."""
import os
import sqlite3
import time
from pathlib import Path


def reserve(path, daily=100, hourly=20):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    now=time.time()
    with sqlite3.connect(str(path),timeout=10) as db:
        db.execute('CREATE TABLE IF NOT EXISTS ai_requests (created REAL NOT NULL)')
        db.execute('BEGIN IMMEDIATE')
        db.execute('DELETE FROM ai_requests WHERE created < ?', (now-86400,))
        day,hour=db.execute('SELECT COUNT(*), COALESCE(SUM(created >= ?),0) FROM ai_requests',(now-3600,)).fetchone()
        if day >= daily or hour >= hourly:
            raise ValueError('AI request limit reached. Please try later; photo recommendations remain available.')
        db.execute('INSERT INTO ai_requests VALUES (?)',(now,))
