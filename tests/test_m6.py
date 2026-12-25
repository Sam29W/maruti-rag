"""Tests for the M6 calculator with hand-worked values."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from calculator import calculate, CalculatorError  # noqa: E402


def test_zero_interest():
    # ex_showroom=100000, down_payment=20000, rate=0, tenure=10
    # loan=80000, emi=8000, interest=0, total=100000
    r = calculate(ex_showroom_price=100000, down_payment=20000, rate=0, tenure=10)
    assert r["on_road_price"] == 100000
    assert r["loan_amount"] == 80000
    assert r["emi"] == 8000
    assert r["total_interest"] == 0
    assert r["total_amount_payable"] == 100000
    assert r["label"] == "estimate"


def test_with_interest_hand_worked():
    # loan=100000, rate=12% annual (r=0.01/month), tenure=12
    # emi = 100000*0.01*(1.01)^12 / ((1.01)^12 - 1)
    # (1.01)^12 = 1.1268250301319698
    # emi = 1000 * 1.12682503 / 0.12682503 = 8884.88
    r = calculate(ex_showroom_price=100000, rate=12, tenure=12)
    assert r["loan_amount"] == 100000
    assert abs(r["emi"] - 8884.88) < 0.05, r["emi"]
    assert r["total_interest"] > 0


def test_on_road_with_charges_discount_exchange():
    # 1000000 + 50000 + 40000 + 10000 - 30000 - 100000 = 970000
    r = calculate(
        ex_showroom_price=1000000, rto=50000, insurance=40000,
        other_charges=10000, discount=30000, exchange_value=100000,
        down_payment=0, rate=0, tenure=1,
    )
    assert r["on_road_price"] == 970000


def test_invalid_negative_price():
    try:
        calculate(ex_showroom_price=-1000, rate=0, tenure=12)
    except CalculatorError:
        pass
    else:
        raise AssertionError("expected CalculatorError for negative price")


def test_down_payment_exceeds_on_road():
    try:
        calculate(ex_showroom_price=100000, down_payment=200000, rate=0, tenure=12)
    except CalculatorError:
        pass
    else:
        raise AssertionError("expected CalculatorError for down payment > on-road")


def test_tenure_zero_rejected():
    try:
        calculate(ex_showroom_price=100000, rate=0, tenure=0)
    except CalculatorError:
        pass
    else:
        raise AssertionError("expected CalculatorError for zero tenure")


def test_emi_decreases_with_longer_tenure():
    short = calculate(ex_showroom_price=120000, down_payment=20000, rate=10, tenure=12)
    long = calculate(ex_showroom_price=120000, down_payment=20000, rate=10, tenure=24)
    assert long["emi"] < short["emi"]
