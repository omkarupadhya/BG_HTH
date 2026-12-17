# Ranking rules re-tuned for 1,072 schemes (B7, offline, zero API calls)

Moving from 131 to 1,072 schemes (835 of them state schemes) dropped the 63-query
tuning set from R@5 0.95 to 0.65: with no state chosen, state versions of a scheme
(old-age pension in Goa, Puducherry, Himachal...) pushed the national one down.

Two deterministic changes (no model):
1. If the question names a state ("in UP", "राजस्थान में", "ગુજરાતમાં"), use it as the
   state filter (src/state_detect.py, a word list in 10 scripts). Only explicit names
   count; the language of the question is never used to guess the state.
2. CENTRAL_BOOST 0.02 -> 0.08 when no state is chosen or named.

Checked on BOTH query sets, because they pull in opposite directions: generic
all-India questions favour central schemes, most held-out questions expect a state one.

| Central boost | Tuning (63) R@5 / MRR | Held-out (48) R@5 / MRR |
|---|---|---|
| 0.02 (old) | 0.65 / 0.51 | 0.96 / 0.85 |
| 0.06 | 0.81 / 0.67 | 0.94 / 0.84 |
| **0.08 (chosen)** | **0.86 / 0.68** | **0.94 / 0.83** |
| 0.10 | 0.90 / 0.70 | 0.90 / 0.82 |
| 0.15 | 0.90 / 0.70 | 0.88 / 0.79 |

FAQ penalty (0.03-0.08) and second-best weight (0-0.2) were also swept: mean MRR
stays within 0.74-0.77 (a plateau), so they were left unchanged.

No expected answers were changed. Remaining misses are real weaknesses: "husband
died" is not linked strongly to widow pension; business-loan questions rank Stand-Up
India / credit-guarantee schemes above PM Mudra; PM Vishwakarma loses to other
skill-training schemes; a few Gujarati, Kannada and Marathi queries miss.
