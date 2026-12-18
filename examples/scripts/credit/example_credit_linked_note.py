# ============================================================================
# FINANCEPY EXAMPLES - CreditLinkedNote
# ============================================================================
#
# Copyright (C) 2018-2026 Dominic O'Kane
#
# This example demonstrates the valuation of a credit linked note. The note
# pays a fixed coupon and repays its notional unless the issuer or the
# reference entity defaults first. It then terminates and pays the recovery
# rate of the entity that defaulted.
#
# The default times of the two entities are joined by a Gaussian copula. The
# example shows the price, par coupon and credit spread of the note as the
# correlation changes, checks the price against Monte Carlo, and calculates
# the risk measures.
#
# ============================================================================

from financepy.utils.date import Date
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.cds_curve import CDSCurve
from financepy.products.credit.cds import CDS
from financepy.products.credit.credit_linked_note import CreditLinkedNote

value_dt = Date(18, 6, 2026)
maturity_dt = Date(18, 6, 2031)

libor_curve = FlatDiscountCurve(value_dt, 0.03)


def build_cds_curve(spreads, recovery_rate):
    """Survival curve from 1Y, 3Y and 5Y CDS spreads."""
    contracts = [
        CDS(value_dt, value_dt.add_tenor(tenor), spread)
        for tenor, spread in zip(["1Y", "3Y", "5Y"], spreads)
    ]
    return CDSCurve(value_dt, contracts, libor_curve, recovery_rate)


issuer_recovery_rate = 0.40
ref_recovery_rate = 0.25

issuer_curve = build_cds_curve([0.0080, 0.0100, 0.0120], issuer_recovery_rate)
ref_curve = build_cds_curve([0.0150, 0.0200, 0.0260], ref_recovery_rate)

note = CreditLinkedNote(value_dt, maturity_dt, 0.05)
print(note)

print("\nCORR    CLEAN PRICE    MC PRICE    MC STD ERR    PAR COUPON %    SPREAD BP")

for corr in [-1.0, -0.5, 0.0, 0.5, 1.0]:

    market = (
        value_dt,
        issuer_curve,
        ref_curve,
        issuer_recovery_rate,
        ref_recovery_rate,
        corr,
    )

    clean_price = note.clean_price(*market)
    par_cpn = note.par_coupon(*market)
    spread = note.credit_spread(*market)

    mc = note.value_mc(*market, num_trials=100_000, seed=1967)
    mc_price = 100.0 * mc.value / note.notional
    mc_std_err = 100.0 * mc.std_err / note.notional

    print(
        f"{corr:5.2f} {clean_price:13.4f} {mc_price:11.4f} {mc_std_err:13.4f}"
        f" {par_cpn * 100.0:15.4f} {spread * 10000.0:12.2f}"
    )

market = (value_dt, issuer_curve, ref_curve, issuer_recovery_rate, ref_recovery_rate, 0.30)

print("\nRISK MEASURES AT A CORRELATION OF 30%")
print(f"{'Interest rate DV01':<32}: {note.ir_dv01(*market):12.2f}")
print(f"{'Issuer CS01':<32}: {note.issuer_cs01(*market):12.2f}")
print(f"{'Reference CS01':<32}: {note.ref_cs01(*market):12.2f}")
print(f"{'Issuer recovery DV01':<32}: {note.issuer_recovery_dv01(*market):12.2f}")
print(f"{'Reference recovery DV01':<32}: {note.ref_recovery_dv01(*market):12.2f}")
print(f"{'Correlation sensitivity':<32}: {note.corr_sensitivity(*market):12.2f}")
