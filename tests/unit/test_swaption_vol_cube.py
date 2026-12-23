import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.swaption_vol_cube import SwaptionVolCube
from financepy.models.bachelier import Bachelier
from financepy.models.black import Black
from financepy.models.black_shifted import BlackShifted
from financepy.models.sabr_shifted import SABRShifted
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes, VolFuncTypes

ANCHOR_DT = Date(16, 1, 2026)
EXPIRY_TENORS = ["3M", "1Y", "2Y", "5Y"]
EXPIRY_DTS = ANCHOR_DT.add_tenor(EXPIRY_TENORS)
SWAP_TENORS = ["1Y", "5Y", "10Y"]
OFFSETS = np.array([-0.010, -0.005, 0.0, 0.005, 0.010])

FWD_SWAP_RATES = np.array(
    [
        [0.0310, 0.0330, 0.0350],
        [0.0320, 0.0335, 0.0355],
        [0.0330, 0.0345, 0.0360],
        [0.0360, 0.0365, 0.0370],
    ]
)

# At-the-money vols by expiry and tenor plus a smile that is the same for all
ATM_VOLS = np.array(
    [
        [0.300, 0.280, 0.260],
        [0.290, 0.270, 0.250],
        [0.270, 0.255, 0.240],
        [0.240, 0.230, 0.220],
    ]
)
SMILE = np.array([0.060, 0.022, 0.0, 0.004, 0.018])
VOL_GRID = ATM_VOLS[:, :, None] + SMILE[None, None, :]


def _cube(**changes):
    args = {
        "anchor_dt": ANCHOR_DT,
        "expiry_dts": EXPIRY_DTS,
        "swap_tenors": SWAP_TENORS,
        "fwd_swap_rates": FWD_SWAP_RATES,
        "strike_offsets": OFFSETS,
        "vol_grid": VOL_GRID,
    }
    args.update(changes)
    return SwaptionVolCube(**args)


def _swaption(k, expiry_dt, maturity_dt):
    return IborSwaption(
        ANCHOR_DT, expiry_dt, maturity_dt, SwapTypes.PAY, k, FrequencyTypes.ANNUAL, DayCountTypes.THIRTY_E_360
    )


def test_quotes_are_returned_exactly():
    cube = _cube()

    for i, expiry_dt in enumerate(EXPIRY_DTS):
        for j, swap_tenor in enumerate(SWAP_TENORS):
            for m, offset in enumerate(OFFSETS):
                k = FWD_SWAP_RATES[i, j] + offset
                vol = cube.vol_from_strike_dt(k, expiry_dt, expiry_dt.add_tenor(swap_tenor))
                assert vol == pytest.approx(VOL_GRID[i, j, m], abs=1e-14)
                assert cube.vol_from_strike_tenor(k, EXPIRY_TENORS[i], swap_tenor) == vol


@pytest.mark.parametrize("expiry_days", [120, 400, 1000, 1825])
@pytest.mark.parametrize("swap_months", [18, 60, 97])
@pytest.mark.parametrize("k", [0.027, 0.0345, 0.0405])
def test_interpolation_between_quotes(expiry_days, swap_months, k):
    """Compare with the linear grid interpolator in SciPy."""
    expiry_dt = ANCHOR_DT.add_days(expiry_days)
    maturity_dt = expiry_dt.add_months(swap_months)

    t_exp = np.array([dt - ANCHOR_DT for dt in EXPIRY_DTS]) / 365.0
    tenor_days = [expiry_dt.add_tenor(tenor) - expiry_dt for tenor in SWAP_TENORS]
    point = [expiry_days / 365.0, maturity_dt - expiry_dt]

    fwd_swap_rate = RegularGridInterpolator((t_exp, tenor_days), FWD_SWAP_RATES)(point)[0]
    smile_vols = RegularGridInterpolator((OFFSETS,), np.moveaxis(VOL_GRID, 2, 0))([k - fwd_swap_rate])[0]
    variance = RegularGridInterpolator((t_exp, tenor_days), smile_vols**2 * t_exp[:, None])(point)[0]
    expected = np.sqrt(variance / point[0])

    vol = _cube().vol_from_strike_dt(k, expiry_dt, maturity_dt)
    assert vol == pytest.approx(expected, abs=1e-13)


def test_total_variance_increases_with_expiry():
    """The quotes at each tenor and offset have increasing total variance, so
    the cube has it for each expiry. Strikes move with the forward."""
    cube = _cube(fwd_swap_rates=np.full((4, 3), 0.035))

    for offset in [-0.02, -0.0075, 0.0, 0.0125]:
        previous = 0.0
        for days in range(10, 2200, 10):
            expiry_dt = ANCHOR_DT.add_days(days)
            vol = cube.vol_from_strike_dt(0.035 + offset, expiry_dt, expiry_dt.add_tenor("7Y"))
            assert vol * vol * days > previous
            previous = vol * vol * days


def test_nearest_quote_is_used_outside_the_grid():
    cube = _cube()

    # The forward and the vol of the nearest expiry and tenor
    assert cube.vol_from_strike_tenor(0.031, "1M", "6M") == pytest.approx(VOL_GRID[0, 0, 2])
    assert cube.vol_from_strike_tenor(0.037, "30Y", "30Y") == pytest.approx(VOL_GRID[3, 2, 2])

    # The first and the last offset
    assert cube.vol_from_strike_tenor(0.001, "1Y", "5Y") == pytest.approx(VOL_GRID[1, 1, 0])
    assert cube.vol_from_strike_tenor(0.200, "1Y", "5Y") == pytest.approx(VOL_GRID[1, 1, 4])

    # A swaption that expires today
    maturity_dt = ANCHOR_DT.add_tenor("1Y")
    assert cube.vol_from_strike_dt(0.031, ANCHOR_DT, maturity_dt) == pytest.approx(VOL_GRID[0, 0, 2])


@pytest.mark.parametrize(
    "model",
    [Black, lambda vol: BlackShifted(vol, 0.02), Bachelier],
    ids=["Black", "BlackShifted", "Bachelier"],
)
def test_flat_cube_prices_like_a_flat_vol(model):
    flat_vol = 0.2
    cube = _cube(vol_grid=np.full((4, 3, 5), flat_vol))
    discount_curve = FlatDiscountCurve(ANCHOR_DT, 0.035)
    expiry_dt = Date(20, 10, 2027)
    maturity_dt = Date(20, 4, 2034)

    for k in [0.01, 0.034, 0.08]:
        swaption = _swaption(k, expiry_dt, maturity_dt)
        vol = cube.vol_from_strike_dt(k, expiry_dt, maturity_dt)
        value = swaption.value(ANCHOR_DT, discount_curve, model(vol))
        assert value == pytest.approx(swaption.value(ANCHOR_DT, discount_curve, model(flat_vol)), rel=1e-12)


def test_forward_swap_rate_can_be_passed_in():
    cube = _cube()
    expiry_dt = ANCHOR_DT.add_tenor("18M")
    maturity_dt = expiry_dt.add_tenor("5Y")

    # The interpolated forward is between 3.35% and 3.45%
    atm_vol = cube.vol_from_strike_dt(0.036, expiry_dt, maturity_dt, fwd_swap_rate=0.036)
    assert VOL_GRID[2, 1, 2] < atm_vol < VOL_GRID[1, 1, 2]
    assert cube.vol_from_strike_dt(0.0, expiry_dt, maturity_dt, 0.0) == pytest.approx(atm_vol)
    assert cube.vol_from_strike_dt(0.036, expiry_dt, maturity_dt) > atm_vol


def test_negative_rates():
    fwd_swap_rates = FWD_SWAP_RATES - 0.036
    cube = _cube(fwd_swap_rates=fwd_swap_rates, vol_grid=VOL_GRID / 30.0)

    vol = cube.vol_from_strike_tenor(fwd_swap_rates[1, 0] - 0.005, "1Y", "1Y")
    assert vol == pytest.approx(VOL_GRID[1, 0, 1] / 30.0)


def test_single_quote_is_flat():
    cube = _cube(
        expiry_dts=EXPIRY_DTS[:1],
        swap_tenors=SWAP_TENORS[:1],
        fwd_swap_rates=np.array([[0.03]]),
        strike_offsets=np.array([0.0]),
        vol_grid=np.array([[[0.25]]]),
    )
    assert cube.vol_from_strike_tenor(0.05, "7Y", "20Y") == pytest.approx(0.25)


def test_sabr_smiles_are_fitted():
    """Quotes made with SABR give the vols of the model back, also between the
    quoted strikes. A shift is added to the forwards and to the strikes."""
    shift = 0.03
    fwd_swap_rates = FWD_SWAP_RATES - shift
    models = [
        SABRShifted(0.052, 0.5, -0.20, 0.9, shift),
        SABRShifted(0.050, 0.5, -0.25, 0.7, shift),
        SABRShifted(0.048, 0.5, -0.30, 0.5, shift),
    ]

    def model_vol(i, j, offset):
        f = fwd_swap_rates[i, j]
        return models[j].black_vol(f, f + offset, (EXPIRY_DTS[i] - ANCHOR_DT) / 365.0)

    vol_grid = np.zeros((4, 3, 5))
    for i in range(4):
        for j in range(3):
            vol_grid[i, j] = [model_vol(i, j, offset) for offset in OFFSETS]

    cube = _cube(
        fwd_swap_rates=fwd_swap_rates + shift, vol_grid=vol_grid, vol_func_type=VolFuncTypes.SABR_BETA_HALF
    )

    for i, expiry_tenor in enumerate(EXPIRY_TENORS):
        for j, swap_tenor in enumerate(SWAP_TENORS):
            f = fwd_swap_rates[i, j] + shift

            for offset in [-0.0075, -0.0025, 0.0, 0.003, 0.009]:
                vol = cube.vol_from_strike_tenor(f + offset, expiry_tenor, swap_tenor)
                assert vol == pytest.approx(model_vol(i, j, offset), abs=1e-4)

            # Flat beyond the first and the last offset, also below a zero strike
            for offset, last_offset in [(-0.05, -0.01), (0.05, 0.01)]:
                vol = cube.vol_from_strike_tenor(f + offset, expiry_tenor, swap_tenor)
                assert vol == pytest.approx(model_vol(i, j, last_offset), abs=1e-4)


def test_check_calibration(capsys):
    cube = _cube(vol_func_type=VolFuncTypes.SABR_BETA_HALF)

    expected = 0.0
    for i, expiry_tenor in enumerate(EXPIRY_TENORS):
        for j, swap_tenor in enumerate(SWAP_TENORS):
            for m, offset in enumerate(OFFSETS):
                vol = cube.vol_from_strike_tenor(FWD_SWAP_RATES[i, j] + offset, expiry_tenor, swap_tenor)
                expected = max(expected, abs(vol - VOL_GRID[i, j, m]))

    assert 1e-4 < cube.check_calibration(False) < 0.01
    assert cube.check_calibration(False) == pytest.approx(expected, abs=1e-12)
    assert capsys.readouterr().out == ""

    cube.check_calibration(True, tol=1.0)
    report = capsys.readouterr().out
    assert report.count("SWAP TENOR") == 3
    assert "*" not in report

    # The quotes are not fitted
    assert _cube().check_calibration(False) == 0.0


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"expiry_dts": []}, "needs an expiry date"),
        ({"swap_tenors": []}, "needs an expiry date"),
        ({"strike_offsets": np.array([])}, "needs an expiry date"),
        ({"vol_grid": VOL_GRID.tolist()}, "argument 'vol_grid' expected"),
        ({"fwd_swap_rates": FWD_SWAP_RATES.T}, "Forward swap rates must be a grid"),
        ({"vol_grid": VOL_GRID.T}, "Vol grid must be a grid"),
        ({"expiry_dts": [ANCHOR_DT] + EXPIRY_DTS[1:]}, "Expiry dates must be increasing"),
        ({"expiry_dts": EXPIRY_DTS[::-1]}, "Expiry dates must be increasing"),
        ({"expiry_dts": EXPIRY_DTS[:2] + EXPIRY_DTS[1:3]}, "Expiry dates must be increasing"),
        ({"expiry_dts": EXPIRY_TENORS}, "Expiry dates must all be Dates"),
        ({"swap_tenors": ["1Y", "10Y", "5Y"]}, "Swap tenors must be positive and increasing"),
        ({"swap_tenors": ["12M", "1Y", "10Y"]}, "Swap tenors must be positive and increasing"),
        ({"swap_tenors": ["0D", "5Y", "10Y"]}, "Swap tenors must be positive and increasing"),
        ({"strike_offsets": OFFSETS[::-1]}, "Strike offsets must be increasing"),
        ({"strike_offsets": np.array([-0.01, 0.0, 0.0, 0.005, 0.01])}, "Strike offsets must be increasing"),
        ({"strike_offsets": np.array([-0.01, 0.0, 0.005, 0.01, np.inf])}, "Strike offsets must all be"),
        (
            {"strike_offsets": np.array([np.nan]), "vol_grid": VOL_GRID[:, :, :1]},
            "Strike offsets must all be numbers",
        ),
        ({"fwd_swap_rates": FWD_SWAP_RATES * np.nan}, "Forward swap rates must all be numbers"),
        ({"vol_grid": VOL_GRID * np.nan}, "Volatilities must all be positive numbers"),
        ({"vol_grid": VOL_GRID * np.inf}, "Volatilities must all be positive numbers"),
        ({"vol_grid": VOL_GRID * 0.0}, "Volatilities must all be positive numbers"),
        (
            {"fwd_swap_rates": FWD_SWAP_RATES - 0.022, "vol_func_type": VolFuncTypes.SABR_BETA_HALF},
            "Strikes must be positive",
        ),
    ],
)
def test_bad_quotes(changes, message):
    with pytest.raises(FinError, match=message):
        _cube(**changes)


def test_bad_dates():
    cube = _cube()

    with pytest.raises(FinError, match="before the anchor date"):
        cube.vol_from_strike_dt(0.03, ANCHOR_DT.add_days(-1), ANCHOR_DT.add_tenor("5Y"))

    with pytest.raises(FinError, match="must be after the expiry date"):
        cube.vol_from_strike_dt(0.03, EXPIRY_DTS[1], EXPIRY_DTS[1])


def test_repr_has_every_quote():
    lines = repr(_cube()).split("\n")

    assert lines[0] == "OBJECT TYPE: SwaptionVolCube"
    assert lines[5].split() == ["TENOR", "FWD", "RATE", "-100.0bp", "-50.0bp", "0.0bp", "50.0bp", "100.0bp"]
    assert lines[6].split() == ["1Y", "0.031000", "0.360000", "0.322000", "0.300000", "0.304000", "0.318000"]
    assert sum(line.split()[:1] == ["10Y"] for line in lines) == 4
