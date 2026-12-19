# Entity resolution accuracy

Hand-written mention → entity pairs checked against the demo database with
`verity.resolve.resolver.resolve`. "Top-1" is the resolver's first candidate;
all 20 pairs are auto-accepted under the config thresholds (`score >= 92`).

| # | Mention | Expected | Top-1 | Score | Hard case |
|---|---|---|---|---|---|
| 1 | W 34 St & 8 Ave | W 34 St & 8 Ave | W 34 St & 8 Ave | 100.00 | |
| 2 | West 34th Street / Eighth Avenue | West 34th Street / Eighth Avenue | West 34th Street / Eighth Avenue | 100.00 | |
| 3 | W 4 St & 7 Ave | W 4 St & 7 Ave | W 4 St & 7 Ave | 100.00 | |
| 4 | west 4th and 7th | W 4 St & 7 Ave | W 4 St & 7 Ave | 100.00 | number words + abbreviations |
| 5 | W4 St | W 4 St & 7 Ave | W 4 St & 7 Ave | 100.00 | abbreviation + partial name |
| 6 | W 42 St & Bway | W 42 St & Broadway | W 42 St & Broadway | 100.00 | abbreviation |
| 7 | Broadway and West 100th Street | Broadway & W 100th St | Broadway & W 100th St | 100.00 | swapped word order + abbreviations |
| 8 | Metropoltan Ave & Berry St | Metropolitan Ave & Berry St | Metropolitan Ave & Berry St | 97.14 | typo |
| 9 | Times Sq | Times Sq-42 St | Times Sq-42 St | 100.00 | partial name + abbreviation |
| 10 | Marcus Garvey | Marcus Garvey Park | Marcus Garvey Park | 100.00 | partial name |
| 11 | West Side | West Side | West Side | 100.00 | substring of another neighborhood |
| 12 | Upper West Side | Upper West Side | Upper West Side | 100.00 | contains substring neighborhood |
| 13 | St. Marks Place / 2nd Avenue | St. Marks Place / 2nd Avenue | St. Marks Place / 2nd Avenue | 100.00 | |
| 14 | Canal Street / 6th Ave | Canal Street / 6th Ave | Canal Street / 6th Ave | 100.00 | |
| 15 | Wall St & Broad St | Wall St & Broad St | Wall St & Broad St | 100.00 | |
| 16 | Grand Central - 42 St | Grand Central - 42 St | Grand Central - 42 St | 100.00 | |
| 17 | W 125 St & Lenox Ave | W 125 St & Lenox Ave | W 125 St & Lenox Ave | 100.00 | |
| 18 | W 72 St & Broadway | W 72 St & Broadway | W 72 St & Broadway | 100.00 | |
| 19 | Bedford Avenue & N 7th St | Bedford Avenue & N 7th St | Bedford Avenue & N 7th St | 100.00 | |
| 20 | Marcus Garvey Park | Marcus Garvey Park | Marcus Garvey Park | 100.00 | |

Top-1 auto-accept accuracy: **20 / 20 (100%)**.

Threshold spot checks (not counted above):

- `Wall St` — 100.00, tied between `Wall St & Broad St` and
  `Wall Street / Broad Street` → ambiguous (clarification requested).
- `Bedfrd Ave & N 7 St` — 95.24, tied between `Bedford Ave & N 7 St` and
  `Bedford Avenue & N 7th St` → ambiguous.
- `Jupiter Station` — top score 63.64, below 70 → no match.
