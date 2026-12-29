# awmodel

Unified Aither World Model facade joining `awpredict` (AWWM v2 / JEPA), `awm` tabular dynamics, and live world-model transition journals behind one Python API and CLI.

## Architecture Planes

- **Local JEPA Plane (`awpredict >= 0.3.1`):** H-JEPA, LV-JEPA CVaR risk-sensitive rollouts, Object-Slot C-JEPA, and Causal Value-of-Information (VoI).
- **Tabular Dynamics (`awm`):** Scoped remembered-state outcome prediction from prior runs.
- **Slow Journal Plane:** Persistent transition buffer and online training journal so predictions improve over time.

## Install

```bash
# Lightweight facade CLI
pip install awmodel

# Full world-model stack (awpredict + awm + awgym)
pip install 'awmodel[all]'
```

## Quickstart

```bash
# Inspect live world-model planes and available backends
awmodel status

# Verify plane readiness and dependencies
awmodel doctor

# Run a multi-candidate CVaR latent rollout
awmodel imagine --state "0.1,0.2,0.3,0.4" --actions "[[0.5,0.0],[0.0,0.5]]"

# Predict outcome and surprise for a (state, action) pair
awmodel predict --state "0.1,0.2,0.3,0.4" --action "[0.5,0.0]"
```

## How It Fits the `aw*` Stack

- Feeds `awengine` (`tick` / `dream`) and `awneuron` (risk/rollout neurons) with unified state-action predictions.
- Zero-GPU CPU mode works out of the box across mesh nodes (`AITHER_WM_DEVICE=cpu`), keeping dGPU VRAM free for inference and rendering.

## Links

- Repository: https://github.com/Aitherium/awmodel
- Stack integration guide: https://developer.aitherium.com/developers/aw-stack-integration

License: Apache-2.0
