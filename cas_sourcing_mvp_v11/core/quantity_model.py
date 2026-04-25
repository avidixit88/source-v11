from __future__ import annotations

from dataclasses import dataclass
import math
import pandas as pd


@dataclass(frozen=True)
class SupplierQuantityModel:
    supplier: str
    product_url: str
    product_form: str
    purity: str
    price_points_used: int
    min_pack_g: float
    max_pack_g: float
    pack_span_x: float
    observed_best_unit_price_per_g: float
    curve_exponent: float
    curve_quality: str
    desired_qty_g: float
    scale_gap_x: float
    reasonable_model_qty_g: float
    reasonable_model_total_usd: float
    target_estimated_total_usd: float
    target_estimated_unit_price_per_g: float
    conservative_total_usd: float
    aggressive_total_usd: float
    best_catalog_pack_g: float
    best_catalog_pack_price_usd: float
    catalog_pack_count_for_desired: int
    catalog_multiple_cost_usd: float
    suggested_rfq_tiers: str
    quantity_decision: str
    model_reason: str


def _safe_float(value) -> float | None:
    try:
        f = float(value)
        if math.isfinite(f) and f > 0:
            return f
    except Exception:
        return None
    return None


def _fit_log_curve(points: list[tuple[float, float]]) -> tuple[float, float, str]:
    if len(points) < 2:
        q, price = points[0]
        return math.log(price) - 0.72 * math.log(q), 0.72, "single-point default curve"
    xs = [math.log(q) for q, _ in points]
    ys = [math.log(p) for _, p in points]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    var_x = sum((x - x_mean) ** 2 for x in xs)
    if var_x <= 1e-12:
        q, price = points[-1]
        return math.log(price) - 0.72 * math.log(q), 0.72, "flat-pack default curve"
    cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    slope = cov / var_x
    slope = max(0.38, min(0.96, slope))
    intercept = y_mean - slope * x_mean
    return intercept, slope, "observed supplier pack-price curve"


def _predict(intercept: float, exponent: float, qty_g: float) -> float:
    qty_g = max(qty_g, 1e-12)
    return math.exp(intercept + exponent * math.log(qty_g))


def _reasonable_upper_multiplier(n: int, span: float, max_confidence: str) -> float:
    span = max(span, 1.0)
    if n >= 5 and span >= 50 and max_confidence == "HIGH":
        return min(100.0, max(25.0, span))
    if n >= 3 and span >= 10:
        return min(50.0, max(10.0, span ** 0.75))
    if n >= 2:
        return 10.0
    return 3.0


def _far_extrapolation_exponents(fitted_exponent: float, scale_gap: float) -> tuple[float, float, float]:
    if scale_gap <= 10:
        floors = (0.62, 0.55, 0.48)
    elif scale_gap <= 100:
        floors = (0.76, 0.68, 0.58)
    elif scale_gap <= 1000:
        floors = (0.86, 0.78, 0.68)
    else:
        floors = (0.90, 0.84, 0.74)
    return max(fitted_exponent, floors[0]), max(fitted_exponent, floors[1]), max(fitted_exponent, floors[2])




def _format_qty_g(qty_g: float) -> str:
    if qty_g >= 1000:
        return f"{qty_g / 1000:g} kg"
    if qty_g >= 1:
        return f"{qty_g:g} g"
    if qty_g >= 0.001:
        return f"{qty_g * 1000:g} mg"
    return f"{qty_g * 1_000_000:g} µg"


def _suggest_rfq_tiers(max_pack: float, reasonable_qty: float, desired: float) -> str:
    candidates = [max_pack, max_pack * 2, max_pack * 5, max_pack * 10, reasonable_qty, desired]
    labels: list[str] = []
    for qty in candidates:
        if qty <= 0:
            continue
        label = _format_qty_g(float(qty))
        if label not in labels:
            labels.append(label)
    return ", ".join(labels)

def _decision(desired: float, max_pack: float, reasonable_qty: float, points: int) -> str:
    if desired <= max_pack * 1.000001:
        return "Catalog interpolation"
    if desired <= reasonable_qty * 1.000001:
        return "Reasonable catalog extrapolation"
    if points >= 2:
        return "Bulk RFQ target with curve-informed estimate"
    return "Bulk RFQ target with weak single-point estimate"


def _build_points(df: pd.DataFrame) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for _, row in df.iterrows():
        q = _safe_float(row.get("pack_size_g"))
        price = _safe_float(row.get("listed_price_usd"))
        if q is not None and price is not None:
            points.append((q, price))
    return [(q, p) for q, p in sorted({(round(q, 12), round(p, 6)) for q, p in points})]


def build_quantity_models(price_df: pd.DataFrame, desired_qty_g: float) -> pd.DataFrame:
    if price_df is None or price_df.empty or desired_qty_g <= 0:
        return pd.DataFrame()
    df = price_df.copy()
    if "bulk_estimate_eligible" in df.columns:
        df = df[df["bulk_estimate_eligible"].fillna(False).astype(bool)]
    else:
        df = df[df.get("listed_price_usd", pd.Series(dtype=float)).notna()]
    df = df[df.get("pack_size_g", pd.Series(dtype=float)).notna()]
    if df.empty:
        return pd.DataFrame()
    group_cols = [c for c in ["supplier", "product_url", "product_form", "purity"] if c in df.columns]
    records: list[SupplierQuantityModel] = []
    for group_key, g in df.groupby(group_cols, dropna=False):
        points = _build_points(g)
        if not points:
            continue
        n = len(points)
        min_pack = min(q for q, _ in points)
        max_pack = max(q for q, _ in points)
        span = max_pack / min_pack if min_pack > 0 else 1.0
        best_qty, best_price = min(points, key=lambda qp: qp[1] / qp[0])
        best_unit = best_price / best_qty
        catalog_pack_count = int(math.ceil(desired_qty_g / best_qty)) if best_qty > 0 else 0
        catalog_multiple_cost = catalog_pack_count * best_price
        confidence_values = set(str(x) for x in g.get("price_pairing_confidence", pd.Series(dtype=str)).dropna())
        max_confidence = "HIGH" if "HIGH" in confidence_values else "MEDIUM" if "MEDIUM" in confidence_values else "LOW"
        intercept, exponent, quality = _fit_log_curve(points)
        multiplier = _reasonable_upper_multiplier(n, span, max_confidence)
        reasonable_qty = max_pack * multiplier
        desired = float(desired_qty_g)
        scale_gap = desired / max_pack if max_pack > 0 else float("inf")
        curve_qty = min(desired, reasonable_qty)
        reasonable_total = _predict(intercept, exponent, curve_qty)
        if desired <= reasonable_qty:
            target_total = _predict(intercept, exponent, desired)
            conservative_total = _predict(intercept, min(0.96, max(exponent, 0.10)), desired)
            aggressive_total = _predict(intercept, max(0.38, exponent * 0.92), desired)
        else:
            anchor_qty, anchor_price = max(points, key=lambda x: x[0])
            cons_e, base_e, aggr_e = _far_extrapolation_exponents(exponent, scale_gap)
            target_total = anchor_price * (desired / anchor_qty) ** base_e
            conservative_total = anchor_price * (desired / anchor_qty) ** cons_e
            aggressive_total = anchor_price * (desired / anchor_qty) ** aggr_e
        decision = _decision(desired, max_pack, reasonable_qty, n)
        rfq_tiers = _suggest_rfq_tiers(max_pack, reasonable_qty, desired)
        if desired > reasonable_qty:
            reason = (
                f"Observed catalog ladder covers {_format_qty_g(min_pack)}–{_format_qty_g(max_pack)}. Based on {n} paired price point(s), "
                f"the model reasonably supports about {_format_qty_g(reasonable_qty)} before RFQ. Requested quantity is {desired / max_pack:,.0f}× "
                f"the largest public pack. Buying via public catalog multiples would require {catalog_pack_count:,} × {_format_qty_g(best_qty)} packs "
                f"at about ${catalog_multiple_cost:,.2f}; use RFQ tiers: {rfq_tiers}."
            )
        elif desired > max_pack:
            reason = (
                f"Requested quantity is above the largest public pack but within the model-supported window "
                f"({_format_qty_g(max_pack)} → {_format_qty_g(reasonable_qty)}). Catalog multiple check: "
                f"{catalog_pack_count:,} × {_format_qty_g(best_qty)} ≈ ${catalog_multiple_cost:,.2f}."
            )
        else:
            reason = (
                f"Requested quantity is inside the observed catalog pack ladder. Catalog multiple check: "
                f"{catalog_pack_count:,} × {_format_qty_g(best_qty)} ≈ ${catalog_multiple_cost:,.2f}."
            )
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        lookup = dict(zip(group_cols, group_key))
        records.append(SupplierQuantityModel(
            supplier=str(lookup.get("supplier", "Unknown")),
            product_url=str(lookup.get("product_url", "")),
            product_form=str(lookup.get("product_form", "")),
            purity=str(lookup.get("purity", "")),
            price_points_used=n,
            min_pack_g=float(min_pack),
            max_pack_g=float(max_pack),
            pack_span_x=float(span),
            observed_best_unit_price_per_g=float(best_unit),
            curve_exponent=float(exponent),
            curve_quality=quality,
            desired_qty_g=float(desired),
            scale_gap_x=float(scale_gap),
            reasonable_model_qty_g=float(reasonable_qty),
            reasonable_model_total_usd=float(reasonable_total),
            target_estimated_total_usd=float(target_total),
            target_estimated_unit_price_per_g=float(target_total / desired),
            conservative_total_usd=float(conservative_total),
            aggressive_total_usd=float(aggressive_total),
            best_catalog_pack_g=float(best_qty),
            best_catalog_pack_price_usd=float(best_price),
            catalog_pack_count_for_desired=int(catalog_pack_count),
            catalog_multiple_cost_usd=float(catalog_multiple_cost),
            suggested_rfq_tiers=rfq_tiers,
            quantity_decision=decision,
            model_reason=reason,
        ))
    out = pd.DataFrame([r.__dict__ for r in records])
    if not out.empty:
        decision_rank = {
            "Catalog interpolation": 0,
            "Reasonable catalog extrapolation": 1,
            "Bulk RFQ target with curve-informed estimate": 2,
            "Bulk RFQ target with weak single-point estimate": 3,
        }
        out["quantity_decision_rank"] = out["quantity_decision"].map(decision_rank).fillna(9)
        out = out.sort_values(["quantity_decision_rank", "target_estimated_total_usd", "price_points_used"], ascending=[True, True, False])
    return out
