# Dataset Setup

This project uses the **ULB Credit Card Fraud** dataset (284,807 transactions; 492 frauds, 0.173% fraud rate; 30 numerical features: `Time`, `V1`–`V28`, `Amount`, target `Class`).

Because `creditcard.csv` (~144 MB) exceeds GitHub's 100 MB file size limit, it is listed in `.gitignore` and not committed to the repository.

## Obtaining the Dataset

Choose either option:

1. **Manual download (recommended for offline / fast runs):**
   - Download `creditcard.csv` from [Kaggle (`mlg-ulb/creditcardfraud`)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
   - Place the file at `data/creditcard.csv`.
2. **Automatic fallback:**
   - Scripts automatically fetch the identical row-for-row dataset from **OpenML (dataset ID `42175`)** when `data/creditcard.csv` is absent.
   - Do **not** use OpenML ID `1597` (missing the `Time` column).

## Common Split

`data/split_indices.npz` stores the official stratified 60% / 20% / 20% split (seed `42`) generated from Task 1:

- `train`: 170,883 transactions (295 frauds)
- `val`: 56,962 transactions (98 frauds)
- `test`: 56,962 transactions (99 or 98 frauds depending on rounding; exact indices locked in `split_indices.npz`)
