"""Date formats must not leak between script-driven regression tests."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from financepy.utils.date_format import DateFormatTypes, get_date_format, set_date_format


@pytest.mark.parametrize("fail_first", [False, True])
def test_runner_isolates_date_format(monkeypatch, fail_first):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts import run_all_regression_tests as runner

    seen = []

    def import_module(name):
        seen.append(get_date_format())
        set_date_format(DateFormatTypes.US_SHORT)
        if fail_first and name == "regression_test_a":
            raise ValueError("failed regression test")
        return SimpleNamespace(test_cases=SimpleNamespace())

    monkeypatch.setattr(
        runner.glob, "glob", lambda pattern: ["regression_test_a.py", "regression_test_b.py"]
    )
    monkeypatch.setattr(runner, "__import__", import_module, raising=False)
    set_date_format(DateFormatTypes.BLOOMBERG)

    runner.main()

    assert seen == [DateFormatTypes.UK_LONG, DateFormatTypes.UK_LONG]
    assert get_date_format() == DateFormatTypes.BLOOMBERG
