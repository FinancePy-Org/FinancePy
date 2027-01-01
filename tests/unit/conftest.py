##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

import pytest

from financepy.utils.date_format import get_date_format, set_date_format

########################################################################################


@pytest.fixture(autouse=True)
def restore_date_format():
    """Restore the global date format after every test.

    The date format is process-wide state. A test that changes it, or a module
    that changes it while it is being imported, would otherwise change how every
    later test in the same run renders a date.
    """
    format_before = get_date_format()
    yield
    set_date_format(format_before)
