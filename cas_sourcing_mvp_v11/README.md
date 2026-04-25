# CAS Sourcing MVP v11

Streamlit procurement-intelligence prototype for sourcing chemicals by CAS number.

## What v11 adds

- Strict purity parsing: marketing percentages such as “99% happy customers” are no longer accepted as purity.
- Product-form classification: mass catalog products are separated from assay solutions, reference standards, and unknown formats.
- Price-noise rejection: shipping thresholds, cart totals, promotions, and discount text are rejected as prices.
- Stronger product identity gating: search pages no longer qualify as product pages simply because the CAS appears in the query.
- Quantity-price pairing trust: the model prioritizes same-row pack/price pairs.
- Required purity enforcement: rows below the requested purity are downgraded and excluded from bulk modeling.
- Desired-quantity reasoning: public catalog ladders are used to estimate what quantity can reasonably be modeled, what catalog multiples would cost, and what RFQ tiers make sense.
- URL handling: product/canonical URLs are preferred while source links remain auditable.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud

Use `app.py` as the main file and keep the folder structure intact.

## Notes

Visible catalog pricing is evidence, not a confirmed bulk quote. The desired-quantity model is designed to help prepare RFQs and avoid pretending that mg-scale catalog data proves kg-scale purchase pricing.
