# Design notes for Day 2 (synthetic data)

## Balance sheet (per bank)
Assets:
- loans (to firms)
- interbank_lending
- securities (split across asset classes)
- liquid_assets (cash and reserves)

Liabilities and capital:
- deposits
- interbank_borrowing
- capital

Rule: total assets = total liabilities + capital. The test must check this.

## Sizes
- Total assets per bank: random between 100 and 1000 (arbitrary units)
- Capital ratio at start: about 10-14% of assets (limit is 8%)
- Liquid assets at start: about 12-18% of assets (limit is 10%)
- Securities: about 20-30% of assets
- Loans: whatever remains after the other assets

## Interbank network
- Directed graph with N_BANKS nodes
- Edge density about 20-30%
- Edge i -> j means bank i lends to bank j; edge weight = exposure
- For each bank, sum of weights on outgoing edges = interbank_lending
- For each bank, sum of weights on incoming edges = interbank_borrowing
- Across the whole system, total lending equals total borrowing

## Asset classes
- 3 asset classes (for example: government bonds, corporate bonds, equities)
- Each bank holds securities in 2-3 of them
- Banks holding the same class are linked through fire-sale price impact

## Tests to write tomorrow
1. Assets equal liabilities plus capital for every bank
2. Total interbank lending equals total interbank borrowing
3. All values are non-negative
4. The same seed gives the same system