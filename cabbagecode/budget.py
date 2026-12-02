"""Token and monetary usage budgets shared by CLI and agent code."""

from __future__ import annotations

from dataclasses import dataclass, field


TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_read", "cache_creation")
PRICE_ALIASES = {"input": "input_tokens", "output": "output_tokens"}


def parse_price_spec(spec: str) -> dict[str, float]:
    """Parse comma-separated USD-per-million-token prices."""
    prices: dict[str, float] = {}
    if not spec.strip():
        return prices
    for item in spec.split(","):
        try:
            raw_key, raw_value = item.split("=", 1)
            key = PRICE_ALIASES.get(raw_key.strip(), raw_key.strip())
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"invalid price entry: {item!r}") from exc
        if key not in TOKEN_KEYS:
            raise ValueError(f"unknown price key: {raw_key.strip()}")
        if value < 0:
            raise ValueError(f"price must be non-negative: {raw_key.strip()}")
        prices[key] = value
    return prices


@dataclass(frozen=True)
class BudgetDecision:
    kind: str
    limit: float
    actual: float
    total_tokens: int
    estimated_cost: float
    message: str


@dataclass
class BudgetGuard:
    max_tokens: int = 0
    max_cost: float = 0.0
    prices: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_tokens < 0 or self.max_cost < 0:
            raise ValueError("budget limits must be non-negative")
        if self.max_cost > 0 and not any(self.prices.values()):
            raise ValueError("max_cost requires token prices")

    def estimated_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read: int = 0,
        cache_creation: int = 0,
    ) -> float:
        usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read": cache_read,
            "cache_creation": cache_creation,
        }
        return sum(usage[key] * self.prices.get(key, 0.0) for key in TOKEN_KEYS) / 1_000_000

    def check(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read: int = 0,
        cache_creation: int = 0,
    ) -> BudgetDecision | None:
        total = input_tokens + output_tokens + cache_read + cache_creation
        cost = self.estimated_cost(input_tokens, output_tokens, cache_read, cache_creation)
        if self.max_tokens > 0 and total >= self.max_tokens:
            return BudgetDecision(
                kind="tokens",
                limit=float(self.max_tokens),
                actual=float(total),
                total_tokens=total,
                estimated_cost=cost,
                message=f"Token budget reached: {total:,} / {self.max_tokens:,} tokens",
            )
        if self.max_cost > 0 and cost >= self.max_cost:
            return BudgetDecision(
                kind="cost",
                limit=self.max_cost,
                actual=cost,
                total_tokens=total,
                estimated_cost=cost,
                message=f"Cost budget reached: ${cost:.6f} / ${self.max_cost:.6f}",
            )
        return None
