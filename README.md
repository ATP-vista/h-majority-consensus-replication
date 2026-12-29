# Programs for "More samples can delay consensus"

Python 3.10 or later. `certificates.py` uses only the standard library, `search.py` needs numpy, and the other programs need python-flint 0.7 or later.

| Program | What it does | Output | Time |
|---|---|---|---|
| `certificates.py` | Table 1, the expected times and the other numbers of Section 3, in exact integer arithmetic | `certificates.txt` | seconds |
| `certificates.py --large` | the example with 30 nodes in Section 3, exact | `certificates_large.txt` | one minute |
| `search.py` | all initial configurations of small populations, in floating point; gives the candidates for the largest drop, which `certificates.py` then confirms exactly | `search.txt` | ten minutes |
| `one_leader.py` | Lemma 8, conditions (10) and (11) for h = 4 to 45: all coefficients are nonnegative integers | `one_leader.txt` | seconds |
| `one_leader_second.py` | the same polynomials, built from the identity of Lemma 4 | `one_leader_second.txt` | seconds |
| `two_leaders.py` | Lemma 14, odd h from 5 to 45: signs by Bernstein coefficients in exact rationals | `two_leaders.txt` | seconds |
| `two_leaders_second.py` | the same polynomials from the identity of Lemma 4, signs by isolation of the roots | `two_leaders_second.txt` | seconds |

`certificates.py`, `one_leader.py` and `two_leaders.py` contain controls that must fail, for example h = 3 in Lemma 8. The proofs of Theorems 1 and 2 use no computation.
