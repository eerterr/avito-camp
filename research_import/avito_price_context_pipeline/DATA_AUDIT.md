# Data audit (2026-12-20)

This audit was run against the CSV files included in this archive. It does not modify them.

| Split | Rows | Unique chat_id | Duplicate chat_id groups | Groups with conflicting targets |
|---|---:|---:|---:|---:|
| train | 19,876 | 19,866 | 10 | 3 |
| validation | 3,621 | 3,621 | 0 | 0 |
| test | 3,349 | 3,349 | 0 | n/a |

All 10 duplicated train groups contain identical payloads. Seven groups repeat the same target; three groups contain contradictory labels for the exact same payload:

- `28268150693`: targets `200` and `NONE` (Transport)
- `14217036246`: targets `200` and `NONE` (Services)
- `37997838323`: targets `90` and `NONE` (Transport)

The other seven duplicated groups have identical payload and target. No `chat_id` overlap was found between train/validation, train/test, or validation/test.

**Important:** the pilot metrics in `outputs/selected_pilot/metrics.json` were produced before this audit was documented. The pilot split was sampled from train/validation and is not the full validation set. The current training/experiment code does not yet implement an audited duplicate/conflict policy for the full training dataset. Do not treat the pilot as a final evaluation until the three contradictory groups are explicitly handled and the experiment is rerun with a documented policy.
