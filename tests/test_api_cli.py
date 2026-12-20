import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from arabic_llm_eval import EvaluationAPI, create_wsgi_app
from arabic_llm_eval.cli import main as cli_main
from arabic_llm_eval.models import Example


def call_wsgi(app, method, path, payload=None):
    body = json.dumps(payload or {}).encode("utf-8")
    captured = {}

    def start_response(status, headers):
        captured["status"] = status
        captured["headers"] = dict(headers)

    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "CONTENT_LENGTH": str(len(body)),
        "wsgi.input": io.BytesIO(body),
    }
    raw = b"".join(app(environ, start_response))
    return captured["status"], json.loads(raw.decode("utf-8"))


class TestAPI(unittest.TestCase):
    def test_facade(self):
        api = EvaluationAPI()
        health = api.health()
        self.assertEqual(health["status"], "ok")
        self.assertIn("builtin", [s["name"] for s in api.suites()["suites"]])
        self.assertEqual(api.score("القاهره", "القاهرة")["exact_match"], 1.0)
        normalized = api.normalize("إِنَّ الْعِلْمَ نُورٌ")
        self.assertEqual(normalized["normalized"], "ان العلم نور")
        self.assertEqual(normalized["arabic_ratio"], 1.0)
        self.assertTrue(api.safety("نص نظيف")["safe"])
        report = api.evaluate_suite("oracle", "qa")
        self.assertEqual(report.mean_primary, 1.0)
        board = api.leaderboard()
        self.assertEqual(board["entries"][0]["model"], "oracle")
        stats = api.dataset_stats([Example("سؤال", "جواب")])
        self.assertEqual(stats["n"], 1)

    def test_wsgi_routes(self):
        app = create_wsgi_app()
        status, payload = call_wsgi(app, "GET", "/health")
        self.assertEqual(status, "200 OK")
        self.assertEqual(payload["status"], "ok")
        status, payload = call_wsgi(app, "GET", "/suites")
        self.assertEqual(status, "200 OK")
        self.assertTrue(payload["suites"])
        status, payload = call_wsgi(app, "GET", "/metrics")
        self.assertIn("token_f1", payload["metrics"])
        status, payload = call_wsgi(app, "POST", "/score",
                                    {"prediction": "القاهرة", "reference": "القاهرة"})
        self.assertEqual(payload["scores"]["exact_match"], 1.0)
        status, payload = call_wsgi(app, "POST", "/normalize",
                                    {"text": "أنا عايز أروح دلوقتي"})
        self.assertEqual(payload["dialect"], "egyptian")
        status, payload = call_wsgi(app, "POST", "/evaluate",
                                    {"provider": "oracle", "suite": "qa"})
        self.assertEqual(payload["mean_primary"], 1.0)
        self.assertNotIn("results", payload)
        status, payload = call_wsgi(app, "GET", "/leaderboard")
        self.assertEqual(status, "200 OK")

    def test_wsgi_errors(self):
        app = create_wsgi_app()
        status, payload = call_wsgi(app, "GET", "/nope")
        self.assertEqual(status, "404 Not Found")
        self.assertIn("error", payload)
        status, payload = call_wsgi(app, "POST", "/score", {"prediction": "x"})
        self.assertEqual(status, "400 Bad Request")
        status, _ = call_wsgi(app, "POST", "/evaluate",
                              {"provider": "nope", "suite": "qa"})
        self.assertEqual(status, "400 Bad Request")


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_suites_and_metrics(self):
        code, out, _ = self.run_cli(["suites"])
        self.assertEqual(code, 0)
        self.assertIn("builtin", out)
        code, out, _ = self.run_cli(["metrics"])
        self.assertIn("chrf", out)

    def test_score_and_normalize(self):
        code, out, _ = self.run_cli(
            ["score", "--prediction", "القاهره", "--reference", "القاهرة"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["exact_match"], 1.0)
        code, out, _ = self.run_cli(["normalize", "إسلام"])
        self.assertEqual(json.loads(out)["normalized"], "اسلام")

    def test_eval_and_leaderboard_and_demo(self):
        code, out, _ = self.run_cli(
            ["eval", "--provider", "oracle", "--suite", "qa"])
        self.assertEqual(code, 0)
        self.assertIn("mean_primary=1.0000", out)
        code, out, _ = self.run_cli(
            ["eval", "--provider", "rule-based", "--suite", "qa",
             "--format", "json"])
        self.assertIn('"model"', out)
        code, out, _ = self.run_cli(
            ["leaderboard", "--providers", "oracle,echo", "--suite", "qa"])
        self.assertIn("oracle", out)
        code, out, _ = self.run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("تقرير تقييم", out)

    def test_eval_dataset_and_out_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "d.jsonl"
            dataset.write_text(
                '{"prompt": "ما عاصمة مصر؟", "reference": "القاهرة", "task": "qa"}\n',
                encoding="utf-8")
            out_path = Path(tmp) / "report.md"
            code, out, err = self.run_cli(
                ["eval", "--provider", "rule-based", "--dataset", str(dataset),
                 "--out", str(out_path), "--judge"])
            self.assertEqual(code, 0)
            self.assertTrue(out_path.exists())
            code, out, _ = self.run_cli(["validate", str(dataset)])
            self.assertEqual(code, 0)
            self.assertIn('"n": 1', out)

    def test_validate_problems_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "bad.jsonl"
            dataset.write_text(
                '{"prompt": "س", "reference": "", "task": "sentiment"}\n',
                encoding="utf-8")
            code, _, _ = self.run_cli(["validate", str(dataset)])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
