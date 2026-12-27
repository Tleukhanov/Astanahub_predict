"""Synthetic single supplier. All quantities are integer grams."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from heapq import heappop, heappush, heapify


@dataclass(frozen=True)
class Supply:
    stock: int | None
    reserve: int
    pack: int
    minimum: int
    # (day offset from forecast origin, grams, confirmed)
    receipts: tuple = ()
    unit: str = "g"
    # Optional breakdown of stock: (last usable day, grams).
    lots: tuple = ()


def order(needs, supply, arrival=2, *, policy="lost_sales"):
    """Coverage ends immediately before the next delivery slot, len(needs)+1."""
    if policy not in ("lost_sales", "backorder"):
        raise ValueError("Unknown unmet demand policy")
    s = supply
    if s.stock is None:
        raise ValueError("Unknown stock")
    if s.unit != "g" or s.pack <= 0 or not 1 <= arrival <= len(needs):
        raise ValueError("Invalid unit, package or delivery date")
    if min(s.stock, s.reserve, s.minimum, *needs) < 0:
        raise ValueError("Negative quantity")
    lots = list(s.lots or ((len(needs), s.stock),))
    if sum(q for _, q in lots) != s.stock or any(q < 0 for _, q in lots):
        raise ValueError("Invalid lot balance")
    heapify(lots)
    incoming = early = expired = outstanding = lost = 0
    first = None
    bridge = 0
    for day, need in enumerate(needs, 1):
        while lots and lots[0][0] < day:
            expired += heappop(lots)[1]
        for offset, qty, confirmed in s.receipts:
            if qty < 0:
                raise ValueError("Negative delivery")
            if confirmed and offset == day:
                heappush(lots, (len(needs), qty))
                incoming += qty
        outstanding += need
        while lots and outstanding:
            expiry, qty = heappop(lots)
            if qty > outstanding:
                heappush(lots, (expiry, qty-outstanding))
            outstanding = max(0, outstanding-qty)
        if outstanding and first is None:
            first = day
        if day < arrival:
            early = max(early, outstanding)
            if policy == "lost_sales":
                lost += outstanding
                outstanding = 0
        else:
            # From arrival onward, the proposed order can still cover this demand.
            bridge = max(bridge, outstanding)
    balance = sum(q for _, q in lots) - outstanding
    deficit = max(bridge, s.reserve - balance)
    packs = (max(s.minimum, deficit) + s.pack - 1) // s.pack if deficit else 0
    return dict(policy=policy, lost_sales_g=lost,
                need_g=sum(needs), stock_g=s.stock, incoming_g=incoming, expired_g=expired,
                reserve_g=s.reserve, deficit_g=deficit, early_g=early,
                shortage_day=first, pack_g=s.pack, minimum_g=s.minimum,
                packs=packs, order_g=packs*s.pack, surplus_g=balance+packs*s.pack-s.reserve)


RECIPES = {
    "CALAMARI": {"squid": 180}, "FISCH": {"fish": 170},
    "GARNELEN": {"shrimp": 140}, "HAEHNCHEN": {"chicken": 200},
    "KOEFTE": {"beef": 150}, "LAMM": {"lamb": 190}, "STEAK": {"beef": 250},
}
SUPPLIES = {name: Supply(3000, 500, 1000, 2000) for name in
            ("squid", "fish", "shrimp", "chicken", "lamb")}
SUPPLIES["beef"] = Supply(5000, 2000, 2000, 4000, ((2, 1000, True),))


def expand(dish, recipes, supplies, path=()):
    if dish in path:
        raise ValueError(f"Recipe cycle: {dish}")
    if not recipes.get(dish) or dish in supplies:
        raise ValueError(f"Missing or ambiguous recipe: {dish}")
    totals = {}
    for item, grams in recipes[dish].items():
        if type(grams) is not int or grams <= 0:
            raise ValueError(f"Invalid norm: {dish}/{item}")
        if item in supplies and item not in recipes:
            parts = {item: Decimal(grams)}
        else:
            # Subrecipes specify gross inputs per 1000 g of usable output.
            parts = {k: v*grams/1000 for k, v in
                     expand(item, recipes, supplies, path+(dish,)).items()}
        for key, value in parts.items():
            totals[key] = totals.get(key, 0)+value
    return totals


def draft(forecast, recipes=RECIPES, supplies=SUPPLIES, *, policy="lost_sales"):
    if forecast.isna().any().any() or (forecast < 0).any().any():
        raise ValueError("Incomplete forecast")
    contributions = {}
    for dish, portions in forecast.items():
        for ingredient, grams in expand(dish, recipes, supplies).items():
            contributions.setdefault(ingredient, {})[dish] = [
                Decimal(str(q))*grams for q in portions]
    for item, parts in contributions.items():
        daily = [int(sum(day).to_integral_value(rounding=ROUND_CEILING))
                 for day in zip(*parts.values())]
        yield dict(ingredient=item, synthetic=True,
                   contributions_g="; ".join(f"{k}: {sum(v)}" for k, v in parts.items()),
                   **order(daily, supplies[item], policy=policy))
