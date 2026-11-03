"""SQLite persistence; training choices and blinded evaluation are separate tables."""
from pathlib import Path
import sqlite3
import json
from datetime import datetime, timezone
from dataclasses import asdict
from schemas import Candidate, Pair, TASKS


def now():
    return datetime.now(timezone.utc).isoformat()


class Storage:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / 'director.sqlite3'
        with self.connect() as c:
            c.executescript('''
            CREATE TABLE IF NOT EXISTS candidates(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pairs(id TEXT PRIMARY KEY, task TEXT, split TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS choices(user_id TEXT, pair_id TEXT, winner TEXT,
                left_id TEXT, right_id TEXT, timestamp TEXT, rt_ms INTEGER,
                PRIMARY KEY(user_id,pair_id));
            CREATE TABLE IF NOT EXISTS models(user_id TEXT, task TEXT, payload TEXT,
                PRIMARY KEY(user_id,task));
            CREATE TABLE IF NOT EXISTS results(id TEXT PRIMARY KEY,user_id TEXT,payload TEXT);
            CREATE TABLE IF NOT EXISTS evaluations(user_id TEXT,result_id TEXT,task TEXT,
                winner TEXT,left_method TEXT,right_method TEXT,timestamp TEXT,
                PRIMARY KEY(user_id,result_id,task));
            ''')
            columns = {row[1] for row in c.execute('PRAGMA table_info(choices)')}
            if 'rt_ms' not in columns:
                c.execute('ALTER TABLE choices ADD COLUMN rt_ms INTEGER')

    def connect(self):
        conn = sqlite3.connect(self.db, timeout=20)
        conn.row_factory = sqlite3.Row
        return conn

    def put_candidate(self, candidate):
        with self.connect() as c:
            c.execute('INSERT OR REPLACE INTO candidates VALUES (?,?)',
                      (candidate.candidate_id, json.dumps(asdict(candidate))))

    def candidate(self, cid):
        with self.connect() as c:
            row = c.execute('SELECT payload FROM candidates WHERE id=?', (cid,)).fetchone()
        if not row:
            raise ValueError('Unknown candidate')
        return Candidate(**json.loads(row[0]))

    def put_pair(self, pair):
        a, b = self.candidate(pair.candidate_a), self.candidate(pair.candidate_b)
        if pair.task not in TASKS or pair.split not in ('train', 'heldout'):
            raise ValueError('Invalid task or split')
        if a.task != pair.task or b.task != pair.task or a.source_image_id != b.source_image_id:
            raise ValueError('A/B candidates must share task and source image')
        if a.candidate_id == b.candidate_id:
            raise ValueError('A/B candidates must be distinct')
        # Enforce scene/source-disjoint train and held-out partitions.
        for existing in self.pairs():
            if existing.split != pair.split:
                source = self.candidate(existing.candidate_a).source_image_id
                if source == a.source_image_id:
                    raise ValueError('Source image cannot cross train/heldout splits')
        with self.connect() as c:
            c.execute('INSERT OR REPLACE INTO pairs VALUES (?,?,?,?)',
                      (pair.pair_id, pair.task, pair.split, json.dumps(asdict(pair))))

    def pairs(self, task=None, split=None):
        with self.connect() as c:
            rows = c.execute('SELECT payload FROM pairs ORDER BY id').fetchall()
        pairs = [Pair(**json.loads(r[0])) for r in rows]
        return [p for p in pairs if (task is None or p.task == task) and (split is None or p.split == split)]

    def choices(self, user, task=None, split='train'):
        with self.connect() as c:
            rows = c.execute('''SELECT choices.*,pairs.task,pairs.split FROM choices
                JOIN pairs ON choices.pair_id=pairs.id WHERE user_id=?
                ORDER BY choices.timestamp''', (user,)).fetchall()
        return [dict(r) for r in rows if (task is None or r['task'] == task) and r['split'] == split]

    def record_choice(self, user, pair, left, right, winner, rt_ms=None):
        if {left,right} != {pair.candidate_a,pair.candidate_b} or winner not in (left,right,None):
            raise ValueError('Invalid displayed candidates or winner')
        with self.connect() as c:
            c.execute('''INSERT OR REPLACE INTO choices
                (user_id,pair_id,winner,left_id,right_id,timestamp,rt_ms)
                VALUES (?,?,?,?,?,?,?)''',
                      (user,pair.pair_id,winner,left,right,now(),rt_ms))

    def save_model(self, user, task, model):
        with self.connect() as c:
            c.execute('INSERT OR REPLACE INTO models VALUES (?,?,?)', (user,task,json.dumps(model)))

    def load_model(self, user, task):
        with self.connect() as c:
            row=c.execute('SELECT payload FROM models WHERE user_id=? AND task=?',(user,task)).fetchone()
        return json.loads(row[0]) if row else None

    def save_result(self, result):
        with self.connect() as c:
            c.execute('INSERT INTO results VALUES (?,?,?)',(result.result_id,result.user_id,json.dumps(result.to_dict())))

    def latest_result(self, user):
        with self.connect() as c:
            row=c.execute('SELECT payload FROM results WHERE user_id=? ORDER BY rowid DESC LIMIT 1',(user,)).fetchone()
        return json.loads(row[0]) if row else None

    def evaluation(self, user, result_id, task):
        with self.connect() as c:
            row=c.execute('SELECT * FROM evaluations WHERE user_id=? AND result_id=? AND task=?',
                          (user,result_id,task)).fetchone()
        return dict(row) if row else None

    def record_evaluation(self, user, result_id, task, left, right, winner):
        with self.connect() as c:
            row=c.execute('SELECT payload FROM results WHERE id=? AND user_id=?',(result_id,user)).fetchone()
            if not row or task not in TASKS or {left,right}!={'baseline','personalized'}:
                raise ValueError('Invalid evaluation')
            result=json.loads(row[0])
            if result['tasks'][task]['fallback']:
                raise ValueError('Cannot evaluate a baseline-only fallback as personalization')
            if winner not in ('baseline','personalized','tie'):
                raise ValueError('Invalid evaluation choice')
            c.execute('INSERT OR REPLACE INTO evaluations VALUES (?,?,?,?,?,?,?)',
                      (user,result_id,task,winner,left,right,now()))

    def export(self, user):
        with self.connect() as c:
            def rows(table):
                return [dict(r) for r in c.execute(f'SELECT * FROM {table} WHERE user_id=?',(user,))]
            return {'schema_version':1,'user_id':user,'exported_at':now(),
                    'training_choices':self.choices(user),
                    'heldout_choices':self.choices(user,split='heldout'),
                    'models':rows('models'),'results':rows('results'),'evaluations':rows('evaluations')}
