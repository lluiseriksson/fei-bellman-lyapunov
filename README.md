# Sharp Bellman–Lyapunov Potentials for the Fourier Entropy–Influence (FEI) Conjecture

Companion verification repository for **Lluis Eriksson (2026)**, *Sharp Bellman–Lyapunov Potentials for the Fourier Entropy–Influence Conjecture: Closing the Read-Once Gap, Strict Decision-Tree Separation, and Product-Measure Bounds*.

## Headline Results
- **Read-Once Formulas ($\{\mathrm{AND}_2,\mathrm{OR}_2,\mathrm{NOT}\}$):** Two-term potential $W_0(p) = \frac{809}{125} + \frac{814}{125}(\frac{h_2(p)}{4p(1-p)}-1)$ proves $H[\widehat{F}^2] \le 6.472\,I[F]$; $C^\infty$ 4-term potential proves $C_{\mathrm{ROF}}^* \le 6.469$ (slashing Shmalo Nov.\ 2026's $9.2135$ bits / O'Donnell–Tan 2013's $10$–$12$ bits down to within $0.22\%$ of Hod's $6.454784$).
- **Read-Once Decision Trees ($\mathrm{RODT}$):** Improves O'Donnell–Wright–Zhou (ICALP 2011, Thm. 3)'s 15-year record $4.88$ by $12.8\%$ to $C_{\mathrm{RODT}}^* \le 4.257$ ($C^\infty$ deg-4) and $4.278$ (2-term), paired with explicit finite $\mathrm{RODT}$ witnesses beating the $\mathrm{AND}_k$ limit $4.0$ (2-node exact-integer $4.159265$, 3-node $4.231942$, depth-37 $p=4/256$ $4.23946887$) — collapsing the $\mathrm{RODT}$ gap by $50\times$ and sharpening the $\mathrm{RODT}/\mathrm{ROF}$ separation to:
  $$4.239468 < C_{\mathrm{RODT}}^* \le 4.257 < 6.302233 < 6.454784 < C_{\mathrm{ROF}}^* \le 6.469.$$
- **Balanced Subtractive & Heterogeneous Product-Measure FEI:** $H[\widehat{F}^2] \le 6.469\,(I[F]-1)$ for every balanced read-once formula, and $H^{(\mathbf{p})}[\widehat{F}^2] \le \sum_i W(p_i)\operatorname{Inf}_i^{(\mathbf{p})}[F]$ under arbitrary product measures $\mu_{\mathbf{p}}$.
- **Golden-Ratio Bottleneck & All 256 3-Bit Gates:** Exact proof that $W(\phi) \ge 6.57595379\ldots$, plus exhaustive 14-class NPN partition of all 256 3-bit gates with exact integer interval certification at $C = 6.50$.

## Reproduction
```bash
# 1. Exact zero-float 64-bit integer interval verification (AST-audited)
python python/verify_fei_lyapunov.py
pytest -v python/test_fei_lyapunov.py

# 2. Standalone Lean 4.36.0 formalization (20 theorems, 0 sorry, 0 Classical.choice)
cd lean && lean -DwarningAsError=true FEILyapunovCore.lean

# 3. Figures (300 DPI)
python python/generate_figures.py
```

## License
Code and Lean 4 formalization: MIT License. Manuscript: CC-BY-4.0.
