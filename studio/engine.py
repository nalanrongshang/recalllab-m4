"""Runtime for the local book. Only user-confirmed positive keys participate."""
from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter
import uuid

import numpy as np

from adaptive.reader import Reranker
from encode import Encoder
from history import IncrementalBM25
from retention.reader import model as retention_model, pin
from selective.reader import Judge, Memory, first_reader, promote, rank
from sources import BASE, M3_ROOT, MODELS

sys.path.insert(0, str(M3_ROOT))
from book import Book, Entry, LABELS, phrase, valid_text

MODES = {"equal": "语义＋词项", "affine": "轻量学习排序", "retention": "稀疏保护网络",
         "pin_affine": "轻量排序＋保位", "adaptive": "多候选神经排序", "gate": "选择性保护", "linear": "线性保护",
         "plain": "神经读头", "guard": "全局保护", "bm25": "普通词项", "initial": "仅初始"}
EXAMPLE = "示例空间"
PERSONAL = "我的项目"
EXAMPLES = (
    ("weekly", "周报定稿 · 交付组", "团队周报 / 已确认模板", "本周进展、交付结果和下周风险的写法",
     "写周报时先列已经交付的结果，再列风险和下周计划。每项写清负责人和验收依据。不写日报流水账。"),
    ("browser", "浏览器脚本 · 导出复盘", "自动化手册 / 导出文件",
     "网页点击下载后导出的文件在什么位置", "在触发操作前先监听下载事件；保存后校验文件名和内容，再报告导出成功。"),
    ("report", "每月数据复盘", "分析工作簿 / 月度口径", "月报如何统计新增客户和复购率",
     "月度统计按支付成功日期归属。先汇总新增，再说明复购率口径和数据范围。"),
    ("weekly-meeting", "例会记录 · 团队同步", "会议记录 / 决议清单", "本周周会纪要整理及延期责任人",
     "会议纪要先写决议和分歧，再列负责人及约定日期。"),
    ("browser-table", "订单表格增强", "页面脚本 / 列宽设置", "页面按钮被长表格挤到屏幕外",
     "先复现小窗口和缩放场景，再检查列宽与滚动容器。"),
    ("quality", "交付复核 · 验收记录", "测试清单 / 复核", "如何验收导入任务是否全部完成",
     "核对新增、重复和失败条数之和，抽样查看实际写入的记录。"),
)
TEACHINGS = (("browser", "网页导出的压缩包要怎样确认下载完了"),
             ("weekly", "帮我按以前的格式写份周报"),
             ("weekly", "整理一下这周的工作成果发给团队"))
SUGGESTIONS = ("整理一下这周的工作报告", "浏览器下载文件怎么判断完成", "周会结束了需要整理什么")


class Models:
    def __init__(self, folder=MODELS):
        self.folder = Path(folder)
        self.loaded = {}

    def get(self, language):
        if language not in ("zh", "en"):
            raise ValueError("语言必须是中文或英文")
        if language not in self.loaded:
            self.loaded[language] = Encoder(language, self.folder)
        return self.loaded[language]


def clean(text, size, field):
    if not isinstance(text, str) or not text.strip() or len(text) > size or "\0" in text:
        raise ValueError(f"{field}不能为空，最多 {size} 字符")
    return text.strip()


def check_query(query):
    query = clean(query, 1024, "问法")
    phrase(query)
    return query


class LocalBook(Book):
    def __init__(self, path, project=PERSONAL, models=None, seed=1823):
        if seed not in (1823, 2593, 3329):
            raise ValueError("unknown model seed")
        super().__init__(path, clean(project, 72, "项目"))
        self.models = models if models is not None else Models()
        self.seed = seed
        self.cached = {}
        self._loaded = {}
        self.memory = None
        self.bm = None
        self.language = None
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS m4_project (
            name TEXT PRIMARY KEY NOT NULL, language TEXT NOT NULL DEFAULT 'zh',
            examples INTEGER NOT NULL DEFAULT 0);
          CREATE TABLE IF NOT EXISTS m4_excerpt (
            project TEXT NOT NULL, uid TEXT NOT NULL, note TEXT NOT NULL,
            PRIMARY KEY(project,uid),
            FOREIGN KEY(project,uid) REFERENCES book_entry(project,uid) ON DELETE CASCADE);
        """)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO m4_project(name) VALUES(?)", (self.project,))

    def set_language(self, language):
        if language not in ("zh", "en"):
            raise ValueError("不支持的语言")
        with self.db:
            self.db.execute("UPDATE m4_project SET language=? WHERE name=?", (language, self.project))
        self.invalidate()

    def invalidate(self):
        self.cached.clear()
        self.invalidate_index()

    def close(self):
        self.invalidate()
        super().close()

    def add(self, session, pointer, anchor, note="", uid=None):
        session = clean(session, 150, "会话标题")
        pointer = clean(pointer, 512, "来源位置")
        anchor = check_query(anchor)
        if not isinstance(note, str) or len(note) > 8192 or "\0" in note:
            raise ValueError("内容最多 8192 字符")
        identifier = uuid.uuid4().hex if uid is None else clean(uid, 128, "标识")
        with self.db:
            self.db.execute("INSERT INTO book_entry(project,uid,session,pointer,anchor) VALUES(?,?,?,?,?)",
                            (self.project, identifier, session, pointer, anchor))
            self.db.execute("INSERT INTO m4_excerpt VALUES(?,?,?)", (self.project, identifier, note.strip()))
        return identifier

    def examples(self, reset=False):
        if self.project != EXAMPLE:
            raise ValueError("只允许在示例空间中加载案例")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT examples FROM m4_project WHERE name=?", (EXAMPLE,)).fetchone()[0] and not reset:
                return
            if reset:
                self.db.execute("DELETE FROM book_entry WHERE project=?", (EXAMPLE,))
            for uid, session, pointer, anchor, note in EXAMPLES:
                self.db.execute("INSERT INTO book_entry(project,uid,session,pointer,anchor) VALUES(?,?,?,?,?)",
                                (EXAMPLE, uid, session, pointer, anchor))
                self.db.execute("INSERT INTO m4_excerpt VALUES(?,?,?)", (EXAMPLE, uid, note))
            for uid, query in TEACHINGS:
                self.db.execute("INSERT INTO book_judgment VALUES(?,?,?,?)", (EXAMPLE, uid, query, "有用"))
            self.db.execute("UPDATE m4_project SET examples=1 WHERE name=?", (EXAMPLE,))
        self.invalidate()

    def _require(self, uid):
        if not self.db.execute("SELECT 1 FROM book_entry WHERE project=? AND uid=?",
                               (self.project, valid_text(uid))).fetchone():
            raise ValueError("当前项目找不到该来源，请刷新")

    def feedback(self, uid, question, label):
        self._require(uid)
        super().feedback(uid, check_query(question), label)
        if label != "有用":
            self.cached.pop(phrase(question), None)
        self.invalidate_index()

    def invalidate_index(self):
        self.memory = None
        self.bm = None
        self.version = None
        self.entries, self.notes, self.descriptions, self.groups = [], {}, [], []

    def deprecate(self, uid, hidden=True):
        super().deprecate(uid, hidden)
        self.invalidate()

    def forget(self, uid):
        removed = super().forget(uid)
        self.invalidate()
        return removed

    def state(self):
        with self.db:
            self.db.execute("BEGIN")
            projects = [row[0] for row in self.db.execute("SELECT name FROM m4_project ORDER BY rowid")]
            language = self.db.execute("SELECT language FROM m4_project WHERE name=?", (self.project,)).fetchone()[0]
            judgments = defaultdict(list)
            for uid, query, label in self.db.execute("""SELECT uid,question,label FROM book_judgment
                    WHERE project=? ORDER BY rowid DESC""", (self.project,)):
                judgments[uid].append(dict(query=query, label=label))
            rows = []
            for uid, session, pointer, anchor, hidden, note in self.db.execute("""SELECT e.uid,e.session,
                    e.pointer,e.anchor,e.hidden,coalesce(x.note,'') FROM book_entry e
                    LEFT JOIN m4_excerpt x USING(project,uid) WHERE e.project=? ORDER BY e.rowid""", (self.project,)):
                rows.append(dict(uid=uid, session=session, pointer=pointer, anchor=anchor, hidden=bool(hidden),
                                 note=note, feedback=judgments[uid]))
        return dict(project=self.project, projects=projects, language=language, rows=rows, modes=MODES,
                    demo=self.project == EXAMPLE, suggestions=SUGGESTIONS if self.project == EXAMPLE else ())

    def _snapshot(self):
        with self.db:
            self.db.execute("BEGIN")
            version = self.db.total_changes, self.db.execute("PRAGMA data_version").fetchone()[0]
            if version == self.version:
                return
            language = self.db.execute("SELECT language FROM m4_project WHERE name=?", (self.project,)).fetchone()[0]
            entries, notes = [], {}
            for uid, session, pointer, anchor, note in self.db.execute("""SELECT e.uid,e.session,
                    e.pointer,e.anchor,coalesce(x.note,'') FROM book_entry e
                    LEFT JOIN m4_excerpt x USING(project,uid) WHERE e.project=? AND e.hidden=0 ORDER BY e.rowid""",
                                                                      (self.project,)):
                entries.append(Entry(uid, session, pointer, anchor))
                notes[uid] = note
            keys = defaultdict(list)
            for uid, query in self.db.execute("""SELECT uid,question FROM book_judgment
                    WHERE project=? AND label='有用' ORDER BY rowid""", (self.project,)):
                keys[uid].append(query)
        groups, descriptions = [], []
        for entry in entries:
            distinct = {}
            for value in [entry.anchor, *keys[entry.uid]]:
                distinct.setdefault(phrase(value), value)
            groups.append(list(distinct))
            descriptions.append(list(distinct.values()))
        if self.language != language:
            self.cached.clear()
        active = {key for group in groups for key in group}
        self.cached = {key: vector for key, vector in self.cached.items() if key in active}
        self.entries, self.notes = entries, notes
        self.language, self.version, self.memory = language, version, None
        self.bm = None
        self.groups, self.descriptions = groups, descriptions

    def _index(self, model):
        if self.memory is None:
            words = [key for group in self.groups for key in group]
            missing = list(dict.fromkeys(key for key in words if key not in self.cached))
            if missing:
                encoded = model(missing)
                self.cached.update({key: value.copy() for key, value in zip(missing, encoded, strict=True)})
            self.memory = Memory(self.groups, np.stack([self.cached[key] for key in words]))
        return self.memory

    def _model(self, mode):
        if mode not in self._loaded:
            if mode in ("adaptive", "affine"):
                self._loaded[mode] = Reranker.load(self.seed, mode)
            elif mode == "retention":
                self._loaded[mode] = retention_model(self.seed)
            elif mode in ("gate", "linear"):
                self._loaded[mode] = Judge.load(self.seed, mode)
            else:
                self._loaded[mode] = first_reader(mode, self.seed)
        return self._loaded[mode]

    def search(self, query, mode="equal", limit=4):
        started = perf_counter()
        query = check_query(query)
        if mode not in MODES or type(limit) is not int or not 1 <= limit <= 32:
            raise ValueError("未知读取方式或数量")
        self._snapshot()
        payload = dict(query=query, mode=mode, rows=[], project=self.project, trace=None,
                       truncated=len(phrase(query)) == 32)
        if not self.entries:
            return payload
        key = phrase(query)
        if mode == "bm25":
            if self.bm is None:
                self.bm = self.memory.bm if self.memory is not None else IncrementalBM25(self.groups)
            order = self.bm.top(key, limit)
            choices = [(int(pos), None) for pos in order if pos >= 0]
        else:
            model = self.models.get(self.language)
            index = self._index(model)
            batch = index.compare([key], model([key]))
            initial = int(batch.prior[0])
            updated = int(batch.latest[0])
            order = rank(batch.new.equal, limit)
            if mode == "initial":
                order = rank(batch.old.equal, limit)
            if mode in ("gate", "linear"):
                odds = batch.odds(batch.features(), self._model(mode))
                order = promote(order, batch.prior, odds+np.log(1.5) > 0)
            if mode in ("plain", "guard"):
                order = rank(batch.plain(self._model(mode)), limit)
            if mode in ("affine", "adaptive", "retention"):
                order = self._model(mode).order(batch, limit)
            if mode == "pin_affine":
                predicted = self._model("affine").order(batch, limit)
                order = pin(order, predicted, index.now.sizes)
            chosen = int(order[0, 0])
            payload["trace"] = dict(initial=self.entries[initial].session, updated=self.entries[updated].session,
                                    chosen=self.entries[chosen].session, conflict=initial != updated,
                                    old_id=self.entries[initial].uid, new_id=self.entries[updated].uid,
                                    promoted=chosen == initial and initial != updated and mode in ("gate", "linear"))
            choices = []
            for pos in order[0]:
                start = index.now.starts[pos]
                end = start+index.now.sizes[pos]
                scores = batch.new.dense_keys[0, start:end] + batch.new.word_keys[0, start:end]
                nearest = 0 if mode == "initial" else int(scores.argmax())
                choices.append((int(pos), nearest))
        for number, (position, nearest) in enumerate(choices, 1):
            entry = self.entries[position]
            teaching = self.descriptions[position][nearest] if nearest else None
            payload["rows"].append(dict(rank=number, uid=entry.uid, session=entry.session, pointer=entry.pointer,
                                        note=self.notes[entry.uid], anchor=entry.anchor,
                                        keys=len(self.groups[position])-1, teaching=teaching))
        payload["ms"] = round(1000*(perf_counter()-started), 1)
        return payload

    def find(self, query, *, limit=4, mode="equal"):
        return self.search(query, mode, limit)["rows"]
