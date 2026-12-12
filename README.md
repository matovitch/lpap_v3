# LPAP v3

Layout-agnostic, single-stage end-to-end LPAP (`energizer + SoftLPAP τ + resolvers + restorers + renderer`) using `SoftLPAPSurrogate` (learnable per-tier `τ`) and Reverse-Cascade Bayesian `Resolver`.

- Foundational contracts: [`FOUNDATION.md`](FOUNDATION.md)
- Terminology contract: [`GLOSSARY.md`](GLOSSARY.md)
- Explainers: [`docs/soft_lpap_surrogate.html`](docs/soft_lpap_surrogate.html), [`docs/reverse_cascade_resolver.html`](docs/reverse_cascade_resolver.html)

## Local development

```bash
pixi run test
pixi run lint
pixi run notebook
pixi run inspect
```
