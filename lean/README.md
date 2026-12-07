# lean: Machine-checked purity statements

## Question

Can Lean 4 and Mathlib check the algebraic purity arguments of the paper?

## Method

`unflattening/Purity.lean` mirrors `unflattening/utils/purity.py`, the other modules build on it.

| File | Theorem | Paper | Statement |
| --- | --- | --- | --- |
| `Purity` | `matchgatePurity_band` | Eq. (productform) | n-1 <= P_g <= n for every angle configuration |
| `Purity` | `purityZ_eq_dZ` | Floor criterion | P_g(\|b><b\|) = d_Z(g) for every bitstring b and every set of basis strings |
| `Purity` | `dZ_offdiag`, `purityZ_offdiag` | Floor-free regime | d_Z(g_od) = 0, so the off-diagonal purity is zero at computational-basis inputs |
| `OffdiagDim` | `card_offdiagBasis`, `dX_offdiag` | Floor-free regime | dim g_od = n(n-1) and d_X(g_od) = n-1 for every n |
| `Matchgate` | `purityRy_matchgate`, `card_matchgateBasis` | Eq. (productform) | Summing the squared R_y product-state expectations over the matchgate basis telescopes to (n-1) + prod_k cos^2 phi_k, and the basis has n(2n-1) = dim so(2n) strings |
| `UniformMean` | `offdiagMean_eq`, `offdiagMean_sub_le` | Eq. (offdiag-mean) | mu_n = n/3 - 5/9 + c_n 2^-n exactly, with c_n = 5/9 for even n and 4/9 for odd n, so \|mu_n - (n/3 - 5/9)\| <= (5/9) 2^-n |
| `UniformMean` | four `example`s | Background | mu_1 = 0, mu_2 = 1/4, mu_3 = 1/2, mu_4 = 13/16, evaluated by the kernel |
| `Acceptance` | `accept_prob_ge`, `accept_prob_bound_eq` | Eq. (fixedq-prob) | Markov step: for X in [0, n-1] with mean mu_n and mu_n/2 < n-1, Pr[X >= mu_n/2] >= (mu_n/2)/(n-1-mu_n/2) |
| `Acceptance` | `geometric_trials_mean`, `expected_trials_eq`, `expected_trials_le` | Acceptance test | E[draws] = 1/p for a geometric number of draws, and 1/p <= 2(n-1)/mu_n - 1 whenever p is at least the Markov bound |
| `Acceptance` | `accept_prob_tendsto_offdiag`, `expected_trials_tendsto_offdiag` | Acceptance test | With the exact mu_n, the Markov bound tends to 1/5 and the expected-trials bound to 5, both defined for n >= 2 |

Inputs, not derived: the single-qubit expectation tables (`Pauli.expZ`, `Pauli.expRy`), the Pauli-basis listings of i g_od and i so(2n), the range [0, n-1] and mean mu_n of the dataset-mean purity in the acceptance test, and the geometric model of independent rejection sampling.

## Reproduce

Install [elan](https://github.com/leanprover/elan), then:

```sh
cd lean
lake exe cache get   # once, downloads prebuilt Mathlib (about 8 GB in .lake/)
lake build
```

If `cache get` fails with `curl: error while loading shared libraries: libz.so.1`, the system
`curl` is loading the toolchain's bundled `libz`. Run it through a shim that clears the path:

```sh
mkdir -p /tmp/curlshim
printf '#!/bin/sh\nunset LD_LIBRARY_PATH\nexec /usr/bin/curl "$@"\n' > /tmp/curlshim/curl
chmod +x /tmp/curlshim/curl
PATH=/tmp/curlshim:$PATH lake exe cache get
```

For interactive use, the editor needs `lake serve` as language server and a goal view (`$/lean/plainGoal`).

`.lake/` is gitignored.
