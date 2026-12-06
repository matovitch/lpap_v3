# LPAP v3

Layout-agnostic, non-flow LPAP reboot using a frozen exact-PCA progressive teacher (Phase 1), an additive tapered lifter stack with 10 upper-triangular LPAP passes (Phase 2), single-energizer distillation + raw end-to-end post-training (Phase 3), and optional exact-LPAP backend polish (Phase 4).

- Design spec: [`DESIGN.md`](DESIGN.md)
- Foundational contracts: [`FOUNDATION.md`](FOUNDATION.md)
- Terminology contract: [`GLOSSARY.md`](GLOSSARY.md)
- Interactive architecture diagram: [`docs/lpap_v3_architecture.html`](docs/lpap_v3_architecture.html)

## Local development

```bash
pixi run test
pixi run lint
pixi run notebook
```
