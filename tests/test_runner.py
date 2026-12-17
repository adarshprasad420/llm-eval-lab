import json

from evallab.models import ScriptedModel
from evallab.runner import run
from evallab.tasks import Task

TASKS = [Task("q1", "math", "numeric", "1+1?", {"answer": 2}),
         Task("q2", "math", "numeric", "2+2?", {"answer": 4})]


def test_run_writes_records_and_resumes(tmp_path):
    model = ScriptedModel("demo", answers={"q1": ["Answer: 2", "Answer: 3"], "q2": "no idea"})
    path = run([model], TASKS, tmp_path, k=2, workers=2, progress=False)
    recs = [json.loads(l) for l in path.read_text().splitlines()]
    assert len(recs) == 4
    by = {(r["task_id"], r["sample"]): r for r in recs}
    assert by[("q1", 0)]["passed"] and not by[("q1", 1)]["passed"]
    assert by[("q2", 0)]["failure"] == "format_error"

    # second run with the same output folder does no new work
    run([model], TASKS, tmp_path, k=2, progress=False)
    assert len(path.read_text().splitlines()) == 4
