import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from arabic_llm_eval.config import EvalConfig
from arabic_llm_eval.datasets import (
    dataset_stats, deduplicate, filter_by_task, load_dataset, sample,
    save_csv, save_jsonl, train_test_split,
)
from arabic_llm_eval.errors import ConfigError, DatasetError, ValidationError
from arabic_llm_eval.models import Example, TaskType
from arabic_llm_eval.prompts import (
    PromptTemplate, build_prompt, chat_messages, few_shot_prompt, format_choices,
)
from arabic_llm_eval.validation import validate_examples


def sample_examples():
    return [
        Example("ما عاصمة مصر؟", "القاهرة", TaskType.QA),
        Example("ما عاصمة مصر؟", "القاهرة", TaskType.QA),
        Example("هذا رائع", "إيجابي", TaskType.SENTIMENT),
        Example("اختر", "أ", TaskType.MCQ, choices=["أ", "ب"]),
    ]


class TestDatasets(unittest.TestCase):
    def test_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save_jsonl(sample_examples(), Path(tmp) / "d.jsonl")
            loaded = load_dataset(path)
            self.assertEqual(len(loaded), 4)
            self.assertEqual(loaded[3].choices, ["أ", "ب"])
            self.assertEqual(loaded[0].reference, "القاهرة")

    def test_json_and_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "d.json"
            json_path.write_text(json.dumps(
                [{"prompt": "سؤال", "reference": "جواب", "task": "qa"}],
                ensure_ascii=False), encoding="utf-8")
            self.assertEqual(load_dataset(json_path)[0].reference, "جواب")
            csv_path = save_csv(sample_examples(), Path(tmp) / "d.csv")
            loaded = load_dataset(csv_path)
            self.assertEqual(len(loaded), 4)
            self.assertEqual(loaded[3].choices, ["أ", "ب"])

    def test_load_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text("{not json}\n", encoding="utf-8")
            with self.assertRaises(DatasetError):
                load_dataset(bad)
            with self.assertRaises(DatasetError):
                load_dataset(Path(tmp) / "x.txt")
            missing_field = Path(tmp) / "m.jsonl"
            missing_field.write_text('{"reference": "x"}\n', encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_dataset(missing_field)

    def test_deduplicate_and_filter(self):
        examples = sample_examples()
        self.assertEqual(len(deduplicate(examples)), 3)
        self.assertEqual(len(filter_by_task(examples, "sentiment")), 1)
        self.assertEqual(len(filter_by_task(examples, TaskType.QA)), 2)

    def test_split_and_sample_deterministic(self):
        examples = [Example(f"سؤال {i}", f"جواب {i}") for i in range(20)]
        train_a, test_a = train_test_split(examples, 0.25, seed=7)
        train_b, test_b = train_test_split(examples, 0.25, seed=7)
        self.assertEqual([e.id for e in test_a], [e.id for e in test_b])
        self.assertEqual(len(train_a) + len(test_a), 20)
        self.assertEqual(len(sample(examples, 5, seed=1)), 5)
        with self.assertRaises(DatasetError):
            train_test_split(examples, 1.5)

    def test_dataset_stats_and_validation(self):
        stats = dataset_stats(sample_examples())
        self.assertEqual(stats["n"], 4)
        self.assertEqual(stats["tasks"]["qa"], 2)
        self.assertGreater(stats["mean_arabic_ratio"], 0.5)
        problems = validate_examples([Example("", "x"), Example("س", "", TaskType.SENTIMENT)])
        self.assertGreaterEqual(len(problems), 2)
        with self.assertRaises(ValidationError):
            validate_examples([Example("", "x")], strict=True)
        mcq_problems = validate_examples([Example("س", "ج", TaskType.MCQ, choices=["أ"])])
        self.assertTrue(any("choices" in p for p in mcq_problems))


class TestConfigAndPrompts(unittest.TestCase):
    def test_config_defaults_and_validation(self):
        config = EvalConfig().validate()
        self.assertEqual(config.batch_size, 16)
        with self.assertRaises(ConfigError):
            EvalConfig(metrics=["nope"]).validate()
        with self.assertRaises(ConfigError):
            EvalConfig(temperature=5).validate()
        with self.assertRaises(ConfigError):
            EvalConfig.from_dict({"unknown_key": 1})

    def test_config_file_and_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = EvalConfig(model="m1", batch_size=4).save(Path(tmp) / "c.json")
            loaded = EvalConfig.from_json_file(path)
            self.assertEqual((loaded.model, loaded.batch_size), ("m1", 4))
            with self.assertRaises(ConfigError):
                EvalConfig.from_json_file(Path(tmp) / "missing.json")
        with mock.patch.dict(os.environ, {"ARABIC_EVAL_BATCH_SIZE": "8",
                                          "ARABIC_EVAL_USE_JUDGE": "true",
                                          "ARABIC_EVAL_METRICS": "token_f1,chrf"}):
            config = EvalConfig.from_env()
            self.assertEqual(config.batch_size, 8)
            self.assertTrue(config.use_judge)
            self.assertEqual(config.metrics, ["token_f1", "chrf"])

    def test_prompt_template(self):
        template = PromptTemplate("السؤال: {q}\nالسياق: {ctx}")
        self.assertEqual(template.fields, ["q", "ctx"])
        self.assertIn("ما؟", template.render(q="ما؟", ctx="نص"))
        with self.assertRaises(ValidationError):
            template.render(q="ما؟")

    def test_build_prompt_and_chat(self):
        example = Example("ما العاصمة؟", "القاهرة", TaskType.MCQ,
                          choices=["القاهرة", "الرياض"])
        prompt = build_prompt(example)
        self.assertIn("أ) القاهرة", prompt)
        self.assertIn("ب) الرياض", prompt)
        self.assertEqual(format_choices(["x"]), "أ) x")
        messages = chat_messages(example)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        few = few_shot_prompt(Example("س3", ""), [Example("س1", "ج1"), Example("س2", "ج2")])
        self.assertIn("إجابة: ج1", few)
        self.assertTrue(few.rstrip().endswith("إجابة:"))


if __name__ == "__main__":
    unittest.main()
