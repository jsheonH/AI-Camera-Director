import csv
import sqlite3
import subprocess
import sys
from pathlib import Path


REPO=Path(__file__).resolve().parents[2]


def test_empty_evaluation_writes_header(tmp_path):
    database=tmp_path/'empty.sqlite3'
    with sqlite3.connect(database) as connection:
        connection.execute(
            'CREATE TABLE choices(user_id TEXT,pair_id TEXT,winner TEXT)'
        )
    output=tmp_path/'evaluation.csv'
    result=subprocess.run(
        [
            sys.executable,
            str(REPO/'tools'/'evaluate_preferences.py'),
            '--app-db',str(database),
            '--out',str(output),
        ],
        cwd=REPO,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode==0,result.stderr
    assert 'No usable answers were found' in result.stdout
    with output.open() as stream:
        assert list(csv.DictReader(stream))==[]
    assert output.read_text().startswith('user,task,answers,photos,explanation,')
