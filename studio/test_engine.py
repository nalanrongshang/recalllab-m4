"""Public demo and temporary databases only. Never opens the user's memory file."""
from pathlib import Path
import tempfile
import unittest

from studio.engine import EXAMPLE, LocalBook, Models, MODES, SUGGESTIONS
from studio.assessment import assess
from studio.service import Workspace


class TestBook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = Models()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"book.sqlite"
        self.book = LocalBook(self.path, EXAMPLE, self.models)
        self.book.examples()
        self.addCleanup(self.book.close)

    def test_overlap(self):
        query = SUGGESTIONS[0]
        record = self.book.search(query)
        self.assertEqual(record["trace"]["old_id"], "weekly-meeting")
        self.assertEqual(record["trace"]["new_id"], "weekly")
        for mode in MODES:
            rows = self.book.find(query, mode=mode)
            self.assertEqual(len({item["uid"] for item in rows}), 4)
            self.assertTrue(all(row["pointer"] and row["session"] for row in rows))
        self.assertEqual(self.book.find(query, mode="adaptive")[0]["uid"], "weekly")
        self.assertEqual(self.book.find(query, mode="initial")[0]["uid"], "weekly-meeting")

    def test_reversible(self):
        query = "部署前要备份哪些配置文件"
        self.book.add("备份验收", "手册", "系统回滚", uid="recover")
        before = {mode: self.book.find(query, mode=mode) for mode in MODES}
        self.book.feedback("recover", query, "有用")
        self.assertEqual(self.book.find(query)[0]["uid"], "recover")
        self.book.feedback("recover", query, "有用")
        self.assertEqual(len(self.book.history("recover")), 1)
        self.assertEqual(self.book.find(query)[0]["teaching"], query)
        for label in ("不相关", "无用", None):
            self.book.feedback("recover", query, label)
            self.assertEqual({mode: self.book.find(query, mode=mode) for mode in MODES}, before)
        self.assertEqual(self.book.history("recover"), [])

    def test_restart_and_isolation(self):
        self.book.feedback("browser", "另一个问法", "有用")
        with LocalBook(self.path, EXAMPLE, self.models) as second:
            self.assertIn(("另一个问法", "有用"), second.history("browser"))
            second.find("浏览器文件")
            self.book.deprecate("browser")
            self.assertNotIn("browser", [row["uid"] for row in second.find("浏览器文件", limit=16)])
            self.book.deprecate("browser", False)
            self.assertIn("browser", [row["uid"] for row in second.find("浏览器文件", limit=16)])
        with LocalBook(self.path, "另一个项目", self.models) as other:
            self.assertEqual(other.find("浏览器文件"), [])
            with self.assertRaises(ValueError):
                other.feedback("browser", "调用网页", "有用")
            other.add("另一份", "入口", "另一个问法", uid="browser")
            self.assertEqual(other.history("browser"), [])
            self.assertTrue(self.book.forget("browser"))
            self.assertEqual(self.book.history("browser"), [])
            self.assertEqual(other.find("调用网页")[0]["session"], "另一份")
            self.assertNotIn("browser", [row["uid"] for row in self.book.state()["rows"]])

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.book.feedback("weekly", "   ", "有用")
        with self.assertRaises(ValueError):
            self.book.feedback("weekly", "样例", "不允许")
        with self.assertRaises(ValueError):
            self.book.search("样例", "不存在")
        with self.assertRaises(ValueError):
            self.book.search("样例", limit=True)
        self.assertEqual(self.book.find("absentToken908", mode="bm25"), [])

    def test_modes_stay_local(self):
        with LocalBook(self.path, "English", self.models) as other:
            other.set_language("en")
            other.add("Manual", "Notes", "How to print a test receipt", uid="receipt")
            for mode in MODES:
                rows = other.find("print a receipt", mode=mode)
                self.assertEqual([item["uid"] for item in rows], ["receipt"])
            self.assertEqual(other.state()["language"], "en")
            self.assertEqual(self.book.state()["language"], "zh")
            other.feedback("receipt", "How to print a test receipt", "有用")
            self.assertEqual(other.find("print")[0]["keys"], 0)
            other.deprecate("receipt")
            self.assertEqual(other.find("print", mode="adaptive"), [])
            with self.assertRaises(ValueError):
                other.examples(True)

    def test_example_and_reset(self):
        service = Workspace(self.path, self.models)
        self.addCleanup(service.close)
        with self.assertRaises(ValueError):
            service.request({"action": "reset", "project": "我的项目"})
        service.request({"action": "visibility", "project": EXAMPLE, "uid": "weekly", "hidden": True})
        self.assertTrue(self.book.state()["rows"][0]["hidden"])
        service.request({"action": "reset", "project": EXAMPLE})
        self.assertFalse(self.book.state()["rows"][0]["hidden"])

    def test_review_does_not_teach(self):
        state = self.book.state()
        version = self.book.db.total_changes
        before = self.book.find(SUGGESTIONS[0], mode="affine")
        details = assess(self.book)
        self.assertEqual(details["count"], 3)
        self.assertEqual(set(details["outcomes"]), {"initial", "equal", "affine", "retention", "pin_affine"})
        self.assertEqual(version, self.book.db.total_changes)
        self.assertEqual(state, self.book.state())
        self.assertEqual(before, self.book.find(SUGGESTIONS[0], mode="affine"))
        for row in details["outcomes"].values():
            self.assertLessEqual(row["first"], row["four"])
            self.assertEqual(row["first"]-details["outcomes"]["initial"]["first"], row["gained"]-row["lost"])

    def test_review_excludes_conflicts(self):
        with LocalBook(self.path, "独立实验", self.models) as other:
            other.add("测试一", "位置一", "问法 A", uid="a")
            other.add("测试二", "位置二", "问法 B", uid="b")
            other.feedback("a", "问法Ｂ", "有用")
            other.feedback("a", "共同问题", "有用")
            other.feedback("b", "共同问题", "有用")
            other.feedback("a", "不同问题", "不相关")
            self.assertEqual(assess(other)["excluded"], 2)
            expected = {mode: int(other.find("独立问题", mode=mode)[0]["uid"] == "b")
                        for mode in ("initial", "equal", "affine", "retention", "pin_affine")}
            other.feedback("b", "独立问题", "有用")
            report = assess(other)
            self.assertEqual(report["count"], 1)
            self.assertEqual({mode: row["first"] for mode, row in report["outcomes"].items()}, expected)
            other.deprecate("b")
            self.assertEqual(assess(other)["count"], 0)


if __name__ == "__main__":
    unittest.main()
