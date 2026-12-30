# Running the package on a Kaggle T4

The package has been tested on CPU with a tiny random model only. These cells are its first test on a real GPU.
Settings: **GPU T4**, **Internet on**. Run the cells in this order; vLLM must come last because installing it replaces PyTorch.

**Cell 1: get the code, check correctness, compare preemption**
```
!git clone https://github.com/Nevyaro/mini-vllm
%cd mini-vllm
!pip install -q -e . && python bench/gpu_check.py && python bench/preempt_compare.py
```
Expected from `gpu_check.py`: `4/4 match` on all three lines, with pauses above 0 on the last two. If not, stop here.

**Cell 2: benchmark mini-vLLM on two models**
```
!bash bench/run_matrix.sh mini Qwen/Qwen2.5-1.5B-Instruct
!bash bench/run_matrix.sh mini Qwen/Qwen2.5-0.5B-Instruct
```

**Cell 3: the same with vLLM, then one table**
```
!pip install -q vllm
!bash bench/run_matrix.sh vllm Qwen/Qwen2.5-1.5B-Instruct
!bash bench/run_matrix.sh vllm Qwen/Qwen2.5-0.5B-Instruct
!python bench/compare.py bench/results/*.json
```

Download `bench/results/` before the session ends. The long workload is meant to overfill the KV pool, so pauses are expected there.
