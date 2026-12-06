# Drift monitoring

Reference profile: development partition (10500 rows, 10 quantile bins, PSI).

| Window | Status | Rows |
| --- | --- | --- |
| Stable synthetic window | normal | 500 |
| Shifted synthetic window | alert | 500 |
| Too-small window | insufficient_data | 50 |

Thresholds: PSI warn ≥ 0.10, alert ≥ 0.25, minimum window 200 rows.
A drift signal is not proof of lost accuracy; outcome labels are required for that.
