# Stage 2: Why the GAT-GRU Ignores Wind, and a Proposed Wind-Gated Message-Passing Design

**Status:** design proposal for team review. **Nothing in this document is implemented or trained.**

The evidence comes from two sources:
- **Inference on the trained wind-dynamic seeds**, using fold_3 validation ([edge sensitivity](../experiments/stage1_gat_gru/edge_sensitivity.py)).
- **Linear checks on fold_3 training data only** ([advection signal](../experiments/stage1_gat_gru/advection_signal.py)).

T1 and T2 were not used.

---

## 1. How wind currently enters the model (`scripts/gnn/model.py`, `EdgeGATv2`)

For each hour τ separately, with node embeddings h = input_proj(x(τ)):

```
e_ji   = a_k · LeakyReLU( W_s h_j + W_d h_i + W_e · w_ji(τ) )     (per head k)
e_ji   = −∞ if edge j→i is invalid (an endpoint lacks inputs at τ)
α_ji   = softmax over j ∈ N(i) ∪ {i} of e_ji      (self-loop attribute 1.0)
h_i'   = W_o Σ_j α_ji W_s h_j + b
h_i   ← LayerNorm( h_i + Dropout(ELU(h_i')) )                   → GRU over τ
```

The wind weight w_ji(τ) ∈ [0, 1) appears **in one place only**: as the rank-1 additive term W_e·w inside the attention logit.

## 2. Why the model ignores wind and its neighbours

### 2.1 Architectural reasons
1. **Wind is a soft bias, never a gate.** When w_ji = 0 (wind blowing away from the target, or calm), the edge still carries a message: only its logit shifts. Validity (`edge_ok`) depends on data availability, not on wind.
   - The network can therefore learn W_e ≈ 0 at no cost.
   - It apparently did: the trained models are unchanged when w is replaced by static weights, 0 or 1 (|Δ RMSE| ≤ 0.03 µg/m³).
2. **Softmax normalisation removes magnitude.** The α_ji sum to 1, so a strong wind cannot increase the total amount of upwind information arriving. It can only reweight which neighbour dominates.
3. **The self-loop competes in the softmax.** It has the larger fixed attribute (1.0 against a typical active w of about 0.1), and it is always valid.
4. **The residual path lets the graph branch fade.** Because of `LayerNorm(h + branch)`, the optimiser can shrink W_o and use the node's own features. Removing all neighbour edges changes 6 h RMSE by only −0.04 to +0.07 µg/m³.
5. **The receptive field is one hop, at the same hour.** The GAT mixes input projections of the same hour τ before the GRU. Neighbours' hidden states are never exchanged across time, so information cannot propagate further than about 5 km (the longest edge) per window.
   - At 6 h ahead and about 5 km/h wind, an air parcel moves about 30 km, which is beyond one hop.
   - Note that the GRU still sees 24 consecutive one-hop mixes, so a lagged *one-hop* signal is available to it. Multi-hop paths are not.

### 2.2 Data reasons (training data, linear, so indicative rather than proof)
The table measures the incremental R² for the future residual r_h = pm(t+h) − pm(t). The neighbour term is the weighted mean of (pm_nbr − pm_i) at time t.

| h | Own history only (pm_t, pm_t−1, 24 h mean) | + static neighbour term | + wind-gated term (after static) | + **time-shuffled** wind (after static) |
|---|---|---|---|---|
| 1 | 0.164 | **+0.044** | +0.0010 | +0.0001 |
| 6 | 0.559 | +0.0009 | +0.0001 | +0.0001 |
| 12 | 0.310 | +0.0086 | +0.0000 | +0.0001 |
| 24 | 0.172 | +0.0096 | +0.0000 | +0.0000 |

What the table shows:
- **At 6 h, the node's own history dominates.** It explains R² 0.56, much of which is the diurnal cycle.
- **Neighbours add almost nothing at 6 h.** They matter at 1 h (+4.4 %).
- **Wind direction adds nothing measurable beyond distance at any horizon.** Its contribution is the same as that of *time-shuffled* wind, which is a negative control.

Likely causes of the data limitation:
- There are only **6 distinct Open-Meteo wind series** for 54 stations. These are coarse reanalysis grid cells, so neighbouring stations share the same wind.
- Edges are short (median 2.2 km). Over this distance, PM differences are dominated by sensor offsets and local sources rather than transport.
- Only 33.6 % of edge-hours are valid.
- The model has no wind *after* t, so transport during the forecast window is unknown.

**Conclusion.** The insensitivity is partly **architectural**: wind never gates messages, and messages are normalised. It is partly a **property of the data**: at 6 h, wind-directional neighbour information carries little linear signal. An architectural fix can make wind *used* and *interpretable*. It cannot create information that the wind data does not contain.

## 3. Proposed design: the Wind-Gated Advective Graph-GRU (WAG-GRU)

The design draws on PM2.5-GNN (Wang et al., 2020) and DCRNN (Li et al., 2018): **physically gated, un-normalised message passing inside the recurrence.**

At every input hour τ = t−23 … t, each node i updates its hidden state H_i:

```
S_ji(τ) = w_ji(τ)                      stage-05 coefficient for edge j→i (source j's wind);
                                       0 when upwind/calm/invalid. FIXED, not learned.
m_ji(τ) = S_ji(τ) · φ( [H_j(τ−1), H_j(τ−1) − H_i(τ−1), x_j(τ)] )       (φ: 2-layer MLP)
M_i(τ)  = Σ_{j∈N(i)} m_ji(τ)                                            (un-normalised sum)
       [optional transport balance: − Σ_{k} S_ik(τ) · φ_out(H_i(τ−1))]
H_i(τ)  = GRUCell( [x_i(τ), M_i(τ)], H_i(τ−1) )
ŷ_i     = Linear(H_i(t)) → residuals for h = 1, 6, 12, 24      (unchanged heads and loss)
```

**Properties, each checkable by a unit test:**
1. **Hard physical gate.** S = 0 makes the message exactly zero. Wind direction and speed therefore change which neighbours contribute and how much, by construction.
2. **Magnitude is preserved.** The sum is not softmax-normalised, so stronger downwind flow carries more influence.
3. **Multi-hop transport.** Messages use H_j(τ−1), which already contains j's own upwind inflow. Over 24 steps, information can travel along wind-consistent paths of up to 24 hops.
4. **Causality.** The model uses only x and S at times ≤ t. No future wind is used.
5. **Explainability.** The contribution ‖m_ji(τ)‖ is a physically meaningful "transported influence" that can be mapped. It is more faithful than attention weights.

**Controlled comparison inside the same class.** The variants differ only in S:

| Variant | S_ji(τ) |
|---|---|
| WAG-wind (proposed) | w_ji(τ) |
| WAG-static | exp(−d_ji/λ), symmetric and constant |
| WAG-none | 0, which reduces the model exactly to a per-node GRU with the same parameters |
| *Optional negative control (needs a team decision, since it was removed earlier)* | w_ji at a randomly permuted training hour |

Everything else stays the same as now:
- folds, grid size, seeds and early stopping
- residual target and masks
- scalers
- the bootstrap and Holm procedure

The original GAT-GRU results are kept and reported unchanged. The extension is labelled as a **post-hoc, development-only architecture revision**.

## 4. Expected benefits
- Wind sensitivity becomes guaranteed and testable, and "wind-aware" becomes a structural claim rather than one about a feature.
- The receptive field is wider than one hop.
- The explanation of each forecast can be traced to physically gated flows (useful for the explainability chapter).
- A possible gain at **1 h**, where the data analysis shows real neighbour signal (+4.4 % R²).

## 5. Limitations and risks
1. **Expected accuracy gain at 6 h is small or none.** The data analysis shows that wind adds no measurable linear signal beyond distance. H2 is likely to remain null, and this should be stated before training.
2. **Researcher degrees of freedom.** This is a second design chosen after seeing validation results. Mitigations:
   - fix the design and grid **now**, before any run
   - use development folds only
   - report both architectures
   - count the extension in the test-time comparisons
3. **Wind data resolution (6 series) stays the binding constraint.** A more promising lever is data:
   - **archived NWP wind forecasts issued at t for t…t+h.** This is a new download that must be issued-time correct and respect the cutoff, so it needs a separate provenance decision.
   - station anemometers, if any exist.
4. **Compute.** The GRU recurrence is sequential over 24 steps, but the sparse sum (E = 204) is cheaper than the dense N×N attention. An epoch should take a similar or shorter time.
   - Equal budget: 3 variants × 4 configurations × 3 folds = 36 selection runs, plus 15 seed runs.
   - That is roughly 10–14 h at 3 workers on this machine, or about 7–9 h if the grid is reduced to the two d64 configurations.
5. **Instability.** An un-normalised sum can explode. Mitigations: LayerNorm on M_i, bounded S ∈ [0, 1), and gradient clipping, which is already in place.

## 6. Decisions requested from the team
1. Approve WAG-GRU as specified, including or excluding the transport-balance (outflow) term.
2. Choose the grid: the same 2×2 grid (equal to the original), or d64 only to save time.
3. Decide whether to reinstate a time-shuffled-wind negative control for this extension only.
4. Decide whether to evaluate an archived-forecast wind input as a separate future data experiment, outside this deadline.
