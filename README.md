<!-- FLYWHEEL — white-label. No personal or company identifiers in this file by design. -->

<p align="center">
  <img src="assets/hero.svg" alt="FLYWHEEL" width="100%">
</p>

<h1 align="center">⚙️ FLYWHEEL</h1>

When your team keeps choosing between the same approaches, record how well each worked. Flywheel uses those results to recommend what to try next for that type of job.

## Which approach has worked best so far?

The demo gives one option scores of 0.90, 0.80 and 0.85. The other two tried options score 0.50 and 0.30. On a fresh run, the first option leads with a **0.85 average** and three recorded attempts.

- **Choose a prompt** — Track how many required fields each extraction prompt gets right. Use the ranked history to choose a starting point for the next similar document.
- **Evaluate a workflow** — Compare two ways to prepare a report using the same review checklist. Check how many trials each has before favoring one.

> [!TIP]
> In a fresh copy, run `node examples/demo.cjs`. Read the sample count `n` and `avgReward` beside the recommendation.

The example uses invented scores to illustrate ranking. Keep scores comparable within each kind of task and collect fresh results when conditions change.

## Keep a tentative grade from steering future choices

A team collecting feedback in chat might give an uncertain first impression the same weight as a carefully reviewed result when choosing a default template.

**Worked example** — Record a confirmed outcome for a short troubleshooting guide, then save the current ranking for that task type. A second reviewer likes the same template but has seen only the opening page. Record a reward of 1 with confidence 0.4. That falls below the 0.55 threshold. Look for `low_conf` in the history and `policy_updated` set to false.

**What you gain** — The note remains available for follow-up while the action’s recorded sample count stays unchanged. Check it again after a complete review with a reliable score.

**When to keep it simple** — A simple vote works for a one-time choice. Recommendations depend on comparable scores and honest confidence estimates.

[Compare related tools](../../../genesis-suite/blob/codex/initial-release/TOOLS.md) · [Test against your current workflow](../../../genesis-suite/blob/codex/initial-release/WORKFLOWS.md)

<details>
<summary><strong>Technical overview</strong></summary>

<p align="center">
  <b>A tiny, dependency-free RL brain that learns which approach wins for each task type — and recommends the best next move.</b><br>
  <sub>Turn every outcome into a policy update. FLYWHEEL generalizes proven bandit math (win-rate·0.6 + avg-reward·0.4 + exploration + count-decay) from 'which model wins' to 'which action wins for THIS task type', so each thing your agent does biases the next decision. Recall the best past approach; reward outcomes; exploit and explore. Zero dependencies, atomic writes, never throws.</sub>
</p>

</details>

<p align="center">
<img src="https://img.shields.io/badge/license-MIT-F5A623" alt="MIT">
<img src="https://img.shields.io/badge/node-%3E%3D18-F5A623" alt="node >= 18">
<img src="https://img.shields.io/badge/self--hosted-%240%20to%20run-F5A623" alt="$0 to run">
</p>

<p align="center">
<code>reinforcement-learning</code> · <code>bandit</code> · <code>grpo</code> · <code>policy</code> · <code>zero-deps</code> · <code>self-improving</code>
</p>

---

## Why FLYWHEEL

Most agents throw away their own results. FLYWHEEL keeps them: it maintains a small on-disk policy that scores each action per task type from real rewards, blends exploitation with principled exploration (UCB-style, plus a nudge to re-sample stale winners), and decays old counts so it stays adaptive. Ask it what to do; tell it how it went; watch it get better. The GRPO group-advantage primitive lets you score K variants tried on the same task, critic-free.

---

## What it does

| Module | What it does | Signal |
|---|---|---|
| **policy brain** | Scores each action per task type from real rewards (win-rate·0.6 + avg·0.4 + explore + decay) | exploit + explore |
| **group-advantage** | Critic-free GRPO normalization Â = (R−μ)/σ over K variants tried on one task | pure, deterministic |

---

## Architecture

```mermaid
flowchart LR
    T["task + action"] --> R["record(reward)"]
    R --> P["policy update\nwin·0.6 + avg·0.4 + explore"]
    P --> Q["recommend()"]
    Q -->|exploit / explore| T
    G["K variants"] --> GA["GRPO advantage\nÂ = (R−μ)/σ"]
    GA --> R
    classDef acc fill:#3a2c0e,stroke:#F5A623,color:#fff;
    class P acc;
```

---

## Quickstart

```bash
# 1. no install needed — pure Node builtins
node lib/group-advantage.cjs      # runs the GRPO self-test

# 2. watch the policy learn from rewards
node examples/demo.cjs

# 3. inspect / drive the brain from the CLI
node lib/flywheel.cjs recommend build react vue svelte
node lib/flywheel.cjs record build react 0.9 "shipped clean"
node lib/flywheel.cjs policy build
```

> State persists to ./data (JSON + append-only JSONL), created on first write and gitignored. Everything is $0, dependency-free, and safe to call in a hot path — it never throws.

---

## See it run

<p align="center">
  <img src="assets/product.svg" alt="FLYWHEEL — product shot" width="100%">
</p>

---

## Repository layout

```
flywheel/
├── lib/
│   ├── flywheel.cjs         ← the policy brain (record / recommend / policyFor)
│   └── group-advantage.cjs  ← critic-free GRPO advantage (pure math + self-test)
├── examples/
│   └── demo.cjs             ← reward a few actions, watch recommend() shift
└── data/                    ← policy + observation log (gitignored, auto-created)
```

---

## Concepts

| Concept | Meaning |
|---|---|
| **Grounded reward** | A 0-1 outcome you record after real work — a passed test, a conversion, a shipped artifact. No simulated scores. |
| **Policy score** | Per (task type, action): win-rate·0.6 + avg-reward·0.4 + an exploration bonus, decayed over time. |
| **Win rate** | How often an action beat the alternatives for this task type — the strongest exploit signal. |
| **Staleness decay** | Old rewards fade, so the policy tracks what wins now, not what won last quarter. |
| **Exploit vs explore** | The recommendation usually exploits the leader but keeps probing underdogs enough to notice regime change. |
| **Group advantage (GRPO)** | Critic-free normalization Â = (R−μ)/σ over K variants of one task — relative quality without training a critic. |

---

## Design principles

1. **Learn from what actually happened.** Every score traces to real rewards you fed it — no hand-tuned priors.
2. **Exploit, but never stop exploring.** Under-sampled and stale actions get a bounded bonus so the policy can't ossify.
3. **Bounded + adaptive.** Counts decay (N-cap) so recent outcomes matter more than ancient ones.
4. **Never throws.** Atomic writes, fail-open reads — safe to call inline in any hot path.

---

<p align="center"><sub>FLYWHEEL · record · reinforce · recommend · MIT</sub></p>
