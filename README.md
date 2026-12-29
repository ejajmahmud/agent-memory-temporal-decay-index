# Agent Memory Temporal Decay ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Agent Memory Temporal Decay Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/agent-memory-temporal-decay-index/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/agent-memory-temporal-decay-index?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/agent-memory-temporal-decay-index/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Agent Memory Temporal Decay** is a production-ready developer tool and connector: Ebbinghaus temporal decay, access reinforcement, and conflict superseding for agent memory stores.

---

## 🚀 Problem Statement

Flat vector memory stores treat stale episodic logs and superseded preferences as equally valid forever, causing agents to recall outdated decisions or clutter working memory with forgotten events.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Write["New Memory Write"] --> Conflict{"Matches Subject + Predicate?"}
    Conflict -- "Yes" --> Supersede["Mark Prior Record Superseded"]
    Conflict -- "No" --> Store["Active Memory Store"]
    Supersede --> Store
    Query["Recall Query + Now"] --> Decay["Ebbinghaus Decay & Access Boost"]
    Store --> Decay
    Decay --> Rank["Relevance x Retention Ranker"]
```

---

## 📊 Performance Benchmarks

| Metric | Static FIFO Buffer | Unweighted Vector Store | Temporal Decay Index | Improvement |
|---|---|---|---|---|
| Contradictory Fact Recall | Returns both | Returns higher-sim old fact | Supersedes prior `(subject, pred)` | **Zero stale contradictions** |
| High-Frequency Rule Retention | Evicted after N turns | Decays uniformly | Access reinforcement slows decay | **Durable core habits** |
| Ephemeral Noise Cleanup | Manual purge | Unbounded growth | Threshold pruning (`R < min`) | **Bounded memory footprint** |

---

## 🛠️ Installation & Quickstart

```bash
pip install agent_memory_temporal_decay_index
```

### Python API

```python
from agent_memory_temporal_decay_index import TemporalMemoryIndex

idx = TemporalMemoryIndex()
m1 = idx.add("Deploy target is staging", kind="semantic", subject="deploy", predicate="env", now=0.0)
m2 = idx.add("Deploy target is production", kind="semantic", subject="deploy", predicate="env", now=12.0)
idx.reinforce(m2.memory_id, now=24.0)
hits = idx.search("deploy target", now=36.0)
print(hits[0].record.content, round(hits[0].retention_score, 3))
```

### CLI Usage

```bash
agent-memory-temporal-decay-index --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
