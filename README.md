# LPAP v3

Layout-agnostic, single-stage end-to-end LPAP (`energizer + SoftLPAP τ + resolvers + restorers + renderer`) using `SoftLPAPSurrogate` (learnable per-tier `τ`) and Reverse-Cascade Bayesian `Resolver`.

- Foundational contracts & terminology: [`docs/FOUNDATION.md`](docs/FOUNDATION.md)

## Local development

```bash
pixi run test
pixi run lint
pixi run notebook
pixi run inspect
```
