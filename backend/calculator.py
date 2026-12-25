"""On-road price and EMI calculator (M6).

Plain Python, no LLM math. All monetary values in rupees.

Inputs (all from the user):
  ex_showroom_price, rto, insurance, other_charges, discount,
  exchange_value, down_payment, rate (annual %), tenure (months)

Outputs:
  on_road_price, loan_amount, emi, total_interest, total_amount_payable,
  label "estimate"

Rules:
  - on_road_price = ex_showroom + rto + insurance + other - discount - exchange
  - loan_amount = on_road_price - down_payment (clamped >= 0)
  - EMI = P * r * (1+r)^n / ((1+r)^n - 1), r = rate/(12*100), n = tenure
  - 0% interest: emi = loan_amount / tenure
  - reject invalid values (negative price/tenure/rate, down_payment > on_road,
    tenure <= 0)
"""

from __future__ import annotations


class CalculatorError(ValueError):
    pass


def calculate(
    ex_showroom_price: float,
    rto: float = 0,
    insurance: float = 0,
    other_charges: float = 0,
    discount: float = 0,
    exchange_value: float = 0,
    down_payment: float = 0,
    rate: float = 0,
    tenure: int = 0,
) -> dict:
    # Validate
    for name, val in [
        ("ex_showroom_price", ex_showroom_price),
        ("rto", rto),
        ("insurance", insurance),
        ("other_charges", other_charges),
        ("discount", discount),
        ("exchange_value", exchange_value),
        ("down_payment", down_payment),
        ("rate", rate),
    ]:
        if val is None or val < 0:
            raise CalculatorError(f"{name} must be >= 0")
    if tenure is None or tenure <= 0:
        raise CalculatorError("tenure must be > 0")
    if rate > 100:
        raise CalculatorError("rate must be between 0 and 100")

    on_road_price = (
        ex_showroom_price + rto + insurance + other_charges - discount - exchange_value
    )
    if on_road_price < 0:
        raise CalculatorError("on-road price cannot be negative after discount/exchange")

    if down_payment > on_road_price:
        raise CalculatorError("down payment cannot exceed on-road price")

    loan_amount = on_road_price - down_payment

    if rate == 0:
        emi = loan_amount / tenure
    else:
        r = rate / (12 * 100)
        n = tenure
        emi = loan_amount * r * (1 + r) ** n / ((1 + r) ** n - 1)

    total_interest = emi * tenure - loan_amount
    total_amount_payable = down_payment + emi * tenure

    return {
        "on_road_price": round(on_road_price, 2),
        "loan_amount": round(loan_amount, 2),
        "emi": round(emi, 2),
        "total_interest": round(max(total_interest, 0), 2),
        "total_amount_payable": round(total_amount_payable, 2),
        "label": "estimate",
    }
