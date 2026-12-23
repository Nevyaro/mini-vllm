# Roadmap: upcoming work

Planned work, in suggested order. These are plans, **not results**. Effort figures are rough estimates. Nothing here is claimed on a resume until it has been built and measured.

| # | Item | Why | Effort (estimate) |
|---|---|---|---|
| 01 | [CUDA graphs](01-cuda-graphs.md) | Remove the remaining launch overhead in the decode step | 1 to 2 days |
| 02 | [Fuse small operations](02-fused-small-operations.md) | Fewer kernels per step | 2 to 4 days |
| 03 | [Sampling support](03-sampling-support.md) | Needed for chat use and for reinforcement learning rollouts | 1 to 2 days |
| 04 | [Tests and CI](04-tests-and-ci.md) | Make correctness checks automatic | 1 to 2 days |
| 05 | [Wider benchmarks](05-wider-benchmarks.md) | One small benchmark is thin evidence | 1 day |
| 06 | [Speculative decoding in the server](06-speculative-decoding-in-server.md) | Currently single-request only | 3 to 5 days |
| 07 | [Package structure](07-package-structure.md) | Move from notebook cells to importable modules | 2 to 3 days |
| 08 | [More models](08-more-models.md) | Show the engine is not tied to one model | 2 to 4 days |

Project 2 (GRPO post-training) is a separate repo and is tracked outside this one.
