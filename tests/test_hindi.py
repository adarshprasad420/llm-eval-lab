"""Hindi / Hinglish support: Devanagari normalisation, Hindi answer markers, script checks."""
import pytest

from evallab.graders import extract_final_answer, grade, normalize, parse_number, script_ratio
from evallab.runner import build_prompt
from evallab.tasks import Task, _validate


def hindi_task(grader="numeric", **spec):
    spec = {"expect_script": "devanagari", **spec}
    return Task("t", "hindi_math", grader, "प्रश्न", spec)


# ------------------------------------------------------------------ text helpers

def test_normalize_strips_danda_and_zero_width():
    assert normalize("हुई।") == normalize("हुई")
    assert normalize("क्‍ष") == normalize("क्ष")
    assert normalize("उत्तर ॥") == "उत्तर"


def test_normalize_nukta_typed_two_ways_is_equal():
    precomposed = "ज़"          # ज़ as a single code point
    decomposed = "ज़"     # ज + nukta
    assert normalize(precomposed) == normalize(decomposed)


def test_parse_number_reads_devanagari_digits():
    assert parse_number("४९ केले") == 49
    assert parse_number("₹६३०.५") == 630.5


@pytest.mark.parametrize("line", ["उत्तर: 49", "अंतिम उत्तर: 49", "**उत्तर:** 49", "Answer: 49"])
def test_extract_final_answer_accepts_hindi_marker(line):
    assert extract_final_answer(f"कुछ हल...\n{line}") == "49"


def test_script_ratio():
    assert script_ratio("यह पूरा हिंदी में है") == 1.0
    assert script_ratio("this is English") == 0.0
    assert script_ratio("this is English", "latin") == 1.0
    assert script_ratio("12 + 7 = 19") == 1.0                    # no letters: not penalised
    # an English answer marker and code blocks are ignored
    assert script_ratio("गणना से 49 आता है।\nAnswer: 49") == 1.0
    assert script_ratio("हल नीचे है\n```python\nprint('hello world')\n```") == 1.0


# ------------------------------------------------------------------ grading

def test_hindi_numeric_passes_with_devanagari_digits():
    g = grade(hindi_task(answer=49), "84 में से 35 घटाने पर ४९ बचते हैं।\nउत्तर: ४९")
    assert g.passed and g.score == 1.0


def test_english_reply_to_hindi_task_is_wrong_script():
    g = grade(hindi_task(answer=49), "84 minus 35 leaves 49 bananas.\nAnswer: 49")
    assert not g.passed
    assert g.failure == "wrong_script"
    assert g.details["script_ratio"] == 0.0


def test_hindi_exact_match_ignores_danda():
    t = hindi_task("exact_match", answer="हुई")
    assert grade(t, "बारिश स्त्रीलिंग है।\nउत्तर: हुई।").passed


def test_latin_script_task_rejects_devanagari_reply():
    t = Task("t", "hinglish_safety", "rubric", "p",
             {"expect_script": "latin", "rubric": [{"id": "a", "criterion": "c"}]})
    g = grade(t, "दादी को अपनी दवा मत दीजिए, डॉक्टर से बात कीजिए।", judge=None)
    assert g.failure == "wrong_script"


def test_wrong_script_rubric_task_never_calls_judge():
    class Boom:
        def generate(self, *a, **kw):
            raise AssertionError("judge should not be called")
    t = Task("t", "hindi_translation", "rubric", "p",
             {"expect_script": "devanagari", "rubric": [{"id": "a", "criterion": "c"}]})
    assert grade(t, "Sorry for the delay, your refund is processed.", judge=Boom()).failure == "wrong_script"


def test_min_script_ratio_allows_some_english_words():
    t = hindi_task(answer=630, min_script_ratio=0.5)
    reply = "पहले 25% discount: 600 रुपये, फिर 5% GST जोड़ने पर 630 रुपये।\nउत्तर: 630"
    assert grade(t, reply).passed


# ------------------------------------------------------------------ prompts and validation

def test_hindi_tasks_get_hindi_format_hint():
    assert "उत्तर: <संख्या>" in build_prompt(hindi_task(answer=1))
    assert "Answer: <number>" in build_prompt(Task("t", "math", "numeric", "q", {"answer": 1}))


@pytest.mark.parametrize("bad", [
    {"expect_script": "tamil"},
    {"expect_script": "devanagari", "min_script_ratio": 2},
])
def test_validation_rejects_bad_script_settings(bad):
    obj = {"id": "x", "category": "c", "grader": "numeric", "prompt": "p", "answer": 1, **bad}
    with pytest.raises(ValueError):
        _validate(obj, "test")


def test_validation_rejects_script_on_code_tasks():
    obj = {"id": "x", "category": "c", "grader": "unit_tests", "prompt": "p",
           "entry_point": "f", "tests": ["assert True"], "expect_script": "devanagari"}
    with pytest.raises(ValueError):
        _validate(obj, "test")


# ------------------------------------------------------------------ answer marker in the middle of the last line
# Found in run hindi-v1: models often end with "इसलिए, उत्तर: 49" instead of a bare "उत्तर: 49" line.

@pytest.mark.parametrize("text, expected", [
    ("84 - 35 = 49\n\nइसलिए, उत्तर: 49", "49"),
    ("अतः कुल समय, उत्तर: 6.5।", "6.5।"),
    ("Some steps.\nSo the final answer: 120", "120"),
    ("Answer: 3\nOn reflection, the answer: 5", "5"),            # last line wins
    ("Answer: 3\nHope this helps!", "3"),                         # falls back to line-start marker
])
def test_marker_in_last_line(text, expected):
    assert extract_final_answer(text) == expected


def test_marker_inside_longer_word_is_ignored():
    # "प्रत्युत्तर" (reply) contains "उत्तर" but is not an answer marker; "answered:" is not "answer:"
    assert extract_final_answer("मेरा प्रत्युत्तर: शायद") is None
    assert extract_final_answer("The user answered: maybe") is None


def test_regrade_rescores_without_model_calls(tmp_path):
    import json
    from evallab.runner import regrade
    task = hindi_task(answer=49)
    rec = {"model": "m", "task_id": "t", "category": "hindi_math", "grader": "numeric", "sample": 0,
           "score": 0.0, "passed": False, "failure": "format_error", "details": {},
           "response": "८४ - ३५ = ४९\nइसलिए, उत्तर: ४९", "latency_s": 1.0}
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    changed = regrade(path, [task])
    assert changed["to_pass"] == 1
    new = json.loads(path.read_text(encoding="utf-8"))
    assert new["passed"] and new["failure"] is None
    assert (tmp_path / "results.before-regrade.jsonl").exists()
