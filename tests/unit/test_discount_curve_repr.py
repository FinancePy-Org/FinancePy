from financepy.market.curves.ns_discount_curve import NSDiscountCurve
from financepy.market.curves.poly_discount_curve import PolyDiscountCurve
from financepy.market.curves.pwf_discount_curve import PWFDiscountCurve
from financepy.market.curves.pwl_discount_curve import PWLDiscountCurve
from financepy.utils.date import Date


def test_discount_curve_subclass_repr():
    dt = Date(1, 1, 2025)
    dts = [dt.add_years(1), dt.add_years(2)]
    curves = [
        NSDiscountCurve(dt, 0.03, -0.01, 0.01, 2.0),
        PolyDiscountCurve(dt, [0.03, 0.001]),
        PWFDiscountCurve(dt, dts, [0.03, 0.04]),
        PWLDiscountCurve(dt, dts, [0.03, 0.04]),
    ]
    for curve in curves:
        assert "DISC FACTORS" in repr(curve)
