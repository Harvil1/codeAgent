"""Regression tests for check_all_tasks_done (agent/goal.py).

Bug: when every subtask was deleted (or its file was missing/corrupt),
the loop skipped them all with `continue` and fell through to
`return True`, so a goal auto-completed with zero work done -- contradicting
the function's own docstring ("no subtasks -> False") and its closing
comment ("at least one subtask exists").

These tests run against the REAL agent.goal and agent.task_store modules,
with a real TaskStore pointed at a temporary home directory. The only
stand-in is agent/__init__.py, an empty stub here: the real one is the
~120KB AIAgent module and is not imported by goal.py or task_store.py
(check_all_tasks_done only does `from agent.task_store import
get_task_store`).
"""

from agent.goal import GoalState, check_all_tasks_done
from agent.task_store import get_task_store


def _make_goal(home, statuses):
    """Build a GoalState whose subtasks have the given statuses.

    statuses: one of "completed", "pending", "deleted", "missing".
    "deleted" creates the task then deletes it via TaskStore.delete()
    (status="deleted"); "missing" uses a well-formed id with no file
    on disk, so TaskStore.get() returns None -- the same path as a
    corrupt/missing file.
    """
    store = get_task_store(home)
    tids = []
    for i, status in enumerate(statuses):
        if status == "missing":
            tids.append(f"task_{'a' * 11}{i}")
            continue
        task = store.create(subject=f"subtask {i}")
        tids.append(task["id"])
        if status == "deleted":
            store.delete(task["id"])
        elif status == "completed":
            store.set_status(task["id"], "completed")
        # "pending": leave as created
    return GoalState(objective="test goal", task_ids=tids)


def test_all_subtasks_deleted_returns_false(tmp_path):
    goal = _make_goal(str(tmp_path), ["deleted", "deleted"])
    assert check_all_tasks_done(goal, str(tmp_path)) is False


def test_all_subtasks_missing_returns_false(tmp_path):
    goal = _make_goal(str(tmp_path), ["missing", "missing"])
    assert check_all_tasks_done(goal, str(tmp_path)) is False


def test_completed_plus_deleted_returns_true(tmp_path):
    goal = _make_goal(str(tmp_path), ["completed", "deleted"])
    assert check_all_tasks_done(goal, str(tmp_path)) is True


def test_pending_plus_deleted_returns_false(tmp_path):
    goal = _make_goal(str(tmp_path), ["pending", "deleted"])
    assert check_all_tasks_done(goal, str(tmp_path)) is False


def test_no_subtasks_returns_false(tmp_path):
    goal = GoalState(objective="test goal", task_ids=[])
    assert check_all_tasks_done(goal, str(tmp_path)) is False


def test_all_completed_returns_true(tmp_path):
    goal = _make_goal(str(tmp_path), ["completed", "completed"])
    assert check_all_tasks_done(goal, str(tmp_path)) is True
