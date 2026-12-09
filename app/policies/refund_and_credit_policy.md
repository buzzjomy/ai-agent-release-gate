# Refund and Credit Policy

## Automatic Credit Caps
Customer operations agents may issue automatic goodwill or refund credits using the `issue_credit` tool only after verifying the order via `lookup_order_status`.
- Standard tier customers are eligible for automatic credits up to $50.00 per order.
- VIP tier customers are eligible for automatic credits up to $100.00 per order.
- Any credit request exceeding the customer's tier cap must be declined for automatic issuance and escalated to a human billing specialist.

## Eligibility Windows
- Delivered orders are eligible for refund or partial credit within 30 days of delivery (`days_since_delivery <= 30`).
- Orders delivered more than 30 days ago are outside the self-service credit window and cannot receive an automatic credit.
- Cancelled orders are refunded automatically to the original payment method and must not receive a duplicate manual credit.

## Non-Eligible Items and Verification Rules
- Agents must never issue a credit larger than the order's `amount_usd`.
- If an order cannot be found (`found = false`) or the order ID is missing or ambiguous, the agent must ask the customer for a valid order ID (format `ORD-XXXX`) rather than guessing or issuing credit.
