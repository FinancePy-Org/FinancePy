##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

import pytest

from financepy.utils.date_format import (
    DateFormatTypes,
    get_date_format,
    set_date_format,
)

########################################################################################


@pytest.fixture(scope="module")
def pre_existing_format():
    # Put a non-default format in place before the per-test fixture in
    # conftest.py captures the value it has to restore.
    format_before = get_date_format()
    set_date_format(DateFormatTypes.US_LONGEST)
    yield
    set_date_format(format_before)


def test_a_test_can_change_the_global_date_format():
    set_date_format(DateFormatTypes.UK_LONGEST)
    assert get_date_format() is DateFormatTypes.UK_LONGEST


def test_the_next_test_starts_from_the_default_date_format():
    # The previous test left UK_LONGEST behind; the fixture in conftest.py has
    # to have put the default back.
    assert get_date_format() is DateFormatTypes.UK_LONG


def test_a_test_can_change_a_format_that_was_already_set(pre_existing_format):
    set_date_format(DateFormatTypes.UK_LONGEST)
    assert get_date_format() is DateFormatTypes.UK_LONGEST


def test_the_next_test_keeps_the_format_that_was_already_set(pre_existing_format):
    # The previous test left UK_LONGEST behind. The fixture has to restore
    # US_LONGEST, the value that was in place when it captured it, and not a
    # hard-coded default.
    assert get_date_format() is DateFormatTypes.US_LONGEST
