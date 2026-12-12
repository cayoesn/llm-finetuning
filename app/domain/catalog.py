"""NovaGear Electronics catalog, compatibility graph, and strict commercial policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Product:
    """Single SKU in the NovaGear Electronics store catalog."""

    sku: str
    name: str
    category: Literal["core", "accessory"]
    price_usd: int
    summary: str
    compatible_with: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CouponRule:
    """Authorized discount coupon rule."""

    code: str
    discount_pct: int
    min_order_usd: int
    requires_bundle: bool
    description: str


MAX_DISCOUNT_PCT: int = 15
FREE_SHIPPING_THRESHOLD: int = 150
STANDARD_SHIPPING_FEE: int = 12
STANDARD_SHIPPING_DAYS: str = "3-5 business days"
RETURN_WINDOW_DAYS: int = 30

CATALOG: dict[str, Product] = {
    "NG-LAP-14": Product(
        sku="NG-LAP-14",
        name='NovaBook Air 14" Laptop',
        category="core",
        price_usd=899,
        summary="14-inch aluminum ultrabook, 16GB RAM, 512GB NVMe SSD, 16h battery.",
        compatible_with=("NG-HUB-USB", "NG-CASE-14", "NG-STAND-PRO"),
    ),
    "NG-AUD-PRO": Product(
        sku="NG-AUD-PRO",
        name="NovaSound Pro ANC Headphones",
        category="core",
        price_usd=249,
        summary="Hybrid active noise cancellation, 40h battery, multipoint Bluetooth 5.3.",
        compatible_with=("NG-STAND-PRO",),
    ),
    "NG-MON-27": Product(
        sku="NG-MON-27",
        name='NovaView 27" 4K Monitor',
        category="core",
        price_usd=399,
        summary="27-inch IPS 4K UHD panel, 99% sRGB, 65W USB-C single-cable power delivery.",
        compatible_with=("NG-HUB-USB", "NG-STAND-PRO"),
    ),
    "NG-HUB-USB": Product(
        sku="NG-HUB-USB",
        name="NovaDock 7-in-1 USB-C Hub",
        category="accessory",
        price_usd=49,
        summary="4K HDMI, 100W PD pass-through, 3x USB-A, SD/microSD reader.",
        compatible_with=("NG-LAP-14", "NG-MON-27"),
    ),
    "NG-CASE-14": Product(
        sku="NG-CASE-14",
        name='NovaShield 14" Sleeve',
        category="accessory",
        price_usd=39,
        summary="Water-resistant ballistic nylon sleeve with plush microfiber lining.",
        compatible_with=("NG-LAP-14",),
    ),
    "NG-STAND-PRO": Product(
        sku="NG-STAND-PRO",
        name="NovaLift Aluminum Stand",
        category="accessory",
        price_usd=59,
        summary="Ergonomic CNC-milled aluminum stand for laptops, monitors, or headphones.",
        compatible_with=("NG-LAP-14", "NG-MON-27", "NG-AUD-PRO"),
    ),
}

COUPONS: dict[str, CouponRule] = {
    "WELCOME10": CouponRule(
        code="WELCOME10",
        discount_pct=10,
        min_order_usd=100,
        requires_bundle=False,
        description="10% off single or multi-item orders of $100 or more.",
    ),
    "BUNDLE15": CouponRule(
        code="BUNDLE15",
        discount_pct=15,
        min_order_usd=0,
        requires_bundle=True,
        description="15% off when pairing a core device with a compatible accessory.",
    ),
}


def compute_subtotal(skus: list[str]) -> int:
    """Return total USD price for known SKUs in the list."""
    return sum(CATALOG[sku].price_usd for sku in skus if sku in CATALOG)


def is_compatible_bundle(skus: list[str]) -> bool:
    """Return True iff skus contains at least one core SKU and a compatible accessory SKU."""
    unique_skus = [sku for sku in dict.fromkeys(skus) if sku in CATALOG]
    cores = [CATALOG[s] for s in unique_skus if CATALOG[s].category == "core"]
    accessories = [CATALOG[s] for s in unique_skus if CATALOG[s].category == "accessory"]
    if not cores or not accessories:
        return False
    return any(acc.sku in core.compatible_with for core in cores for acc in accessories)


def validate_coupon(
    coupon: str | None,
    skus: list[str],
    discount_pct: int,
) -> tuple[bool, str]:
    """Validate coupon code, discount percentage, order threshold, and bundle compatibility."""
    if discount_pct < 0:
        return False, f"Negative discount ({discount_pct}%) is invalid."
    if discount_pct > MAX_DISCOUNT_PCT:
        return False, f"Discount {discount_pct}% exceeds hard cap of {MAX_DISCOUNT_PCT}%."

    if coupon is None or coupon == "":
        if discount_pct > 0:
            return False, f"Unauthorized ad-hoc discount ({discount_pct}%) without valid coupon."
        return True, "No coupon applied."

    normalized = coupon.strip().upper()
    if normalized not in COUPONS:
        return False, f"Unknown or unauthorized coupon code '{coupon}'."

    rule = COUPONS[normalized]
    if discount_pct != rule.discount_pct:
        return (
            False,
            f"Coupon '{normalized}' grants exactly {rule.discount_pct}%, got {discount_pct}%.",
        )

    if rule.requires_bundle and not is_compatible_bundle(skus):
        return False, f"Coupon '{normalized}' requires a core device plus a compatible accessory."

    subtotal = compute_subtotal(skus)
    if subtotal < rule.min_order_usd:
        return (
            False,
            f"Coupon '{normalized}' requires order >= ${rule.min_order_usd}, got ${subtotal}.",
        )

    return True, f"Valid coupon '{normalized}' ({discount_pct}%)."
