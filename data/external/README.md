# External data (public, version-controlled)

## `santander_p3_2q2026_cr6_firb_corporates_other.csv`

Transcribed by hand from a public regulatory disclosure, for the Step 10 real-world check.

| Field | Value |
|---|---|
| Document | Banco Santander, S.A., *Q2 2026 Pillar 3 Disclosures Report* (English) |
| Reference date | 30 June 2026 |
| URL | https://www.santander.com/content/dam/santander-com/en/documentos/informe-con-relevancia-prudencial/2026/Santander_P3_2Q_2026_EN_v260831.pdf |
| Page | 53 (printed page number and PDF page) |
| Table | CR6 - FIRB approach - Credit risk exposures by exposure class and PD range (EUR million, 2026) |
| Rows | "Corporates - Other": every PD band and sub-band, "100.00 (Default)", "Subtotal (exposure class)", and the "Total (all exposures classes FIRB)" line |
| Accessed | 14 December 2026 |

Notes:
- Columns a-l of the table, in order. Value adjustments are shown in the report in brackets and stored as negative numbers here.
- The report prints "—" for the RWA and RW of defaulted exposures; they are stored as 0 RWA and an empty RW.
- Average maturity is printed as a whole number of years.
- `row_type`: `band` (main PD band), `sub_band` (split of a band), `default`, `subtotal`, `total_firb`.
- The report's own note says that figures are rounded, so sums may differ from totals by a few units. `bc4.steps.step10_stress_benchmark` checks that the bands add up to the subtotal within that rounding.
