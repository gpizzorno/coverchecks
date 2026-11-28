# Naming Conventions

The result files and the code keep the names used to produce the results, even though some differ from the terms ultimately used in the papers. The table below correlates both sets.

| Code and results | Papers |
|---|---|
| `gt_` columns (`gt_omega`, `gt_onmi`, `gt_f1`) | Accuracy against the reference cover, planted or not, under each index. |
| `onmi`, `onmi_max` | NMI_max. |
| The protocols `oracle`, `heldout_graph`, `heldout_mu`, `default`, `median_setting`; `gt_omega_lottery` | The matched protocol, held-out selection (by graph and by mixing), the documented default, the median setting; the unmatched protocol. |
| `arm` | A configuration, that is, a method with or without the edge weights, or under a weighting. |
| `werw` | WERW-Kpath, De Meo et al.'s weighting scheme. |
| `slparaw` | SLPA without its size-shaping stage, the unshaped configuration. |
| `debris`, `debris_pct` | Very small communities (five members or fewer), and their share. |
| `substantive`, `k_above_floor` | Communities above the size floor (20 members). |
| `realisation`, `realised_mu` | A realization, and the realized mixing parameter. |
| `battery`: `weighted_battery`, `realistic_battery` | The reference-free diagnostics on the weighted planted suite, and on the real-weight suite. |
| `channel`, `weight_mu` | The edge weights, and the parameter that sets how far they favour within-community edges. |
| `cd_dawn_program.json` | The comparison with CD-DAWN's binary. |
| Run-folder prefixes (`wbat_`, `pext_`, …) | The sweeps of one design ([`data/README.md`](../data/README.md) names the planted families by prefix). |

The two papers are the **criteria paper** and the **comparison paper** in the documents, and `criteria` and `comparison`
in the code.
