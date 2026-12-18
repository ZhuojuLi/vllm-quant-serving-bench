# vllm-quant-serving-bench [![CI](https://github.com/ZhuojuLi/vllm-quant-serving-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ZhuojuLi/vllm-quant-serving-bench/actions/workflows/ci.yml)
20 GiB 显存共驻多语种 OCR + INT4 vLLM 视觉翻译服务运行时，以及 Qwen2.5-7B 5 配置 × 9 负载量化与 Prefix-Cache 推理基准（[English README](README.md)）。

| 配置 (`Qwen2.5-7B`, A100-80GB) | 权重 (GiB) | C=1 tok/s | C=8 tok/s | C=32 tok/s | P50 TTFT@1K | 缓存开 / 关 P99 TTFT@4K,C32 | WikiText-2 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 14.19 | 94.6 | 720.9 | 2397.9 | 78.6 ms | 8781.8 / 8659.6 ms | 7.1977 (ref) |
| GPTQ-INT8 | 8.25 | 142.3 | 1088.6 | 3325.5 | 104.1 ms | 751.2 ms / — | 7.2044 (+0.09%) |
| GPTQ-INT4 (Marlin) | 5.19 | 192.6 | 1458.8 | 3767.8 | 91.6 ms | 802.4 / 10573.5 ms (13.2×) | 7.6839 (+6.75%) |
| AWQ-INT4 (`naive`) | 5.19 | **20.6** | 161.8 | 622.4 | 117.0 ms | 709.4 ms / — | 7.5040 (+4.26%) |
| AWQ-Marlin (`awq_marlin`) | 5.19 | **192.6 (9.33×)** | **1439.3** | **3798.4** | 92.6 ms | 758.7 ms / — | 7.5040 (同权重) |
| AutoRound-INT4 (Marlin) | 5.19 | 194.8 | 1454.8 | 3747.1 | 90.2 ms | 781.4 ms / — | 7.6142 (+5.79%) |

```bash
pip install -e ".[dev]"
python examples/run_offline_summary.py
pytest -q
```

## 项目简介

`vllm-quant-serving-bench` 包含两部分紧密关联的生产推理工程资产：
1. **Qwen2.5-7B-Instruct vLLM 量化与 Prefix-Cache 基准（56 组实测）**：覆盖 5 种精度配置 × 9 组 `prompt × concurrency` 负载（45 组主矩阵 + 9 组 `AWQ-Marlin` kernel 单变量对照 + 2 组 `--no-enable-prefix-caching` 对照）及双栈 PPL 交叉校验。
2. **20 GiB 单卡共驻视觉翻译运行时**：在同一显存预算内协同运行 ONNX Runtime PP-OCRv6 与进程内 INT4 `target-mt-7b` vLLM 引擎，具备 `2560×2560` 零坐标偏移尺寸分桶、BFCArena OOM 自愈降级链、逐行二分容错与价格原像素保护。

## 设计动机

在 20 GiB 显存上限内共驻高分辨率多语种 OCR 与 7B 翻译模型时，线上稳定性瓶颈主要来自显存分配器碎片、多进程 CUDA 上下文叠加以及量化 kernel 误配，而非单一模型困惑度。同时，固定随机种子与默认开启的 Prefix Caching 会在长上下文基准中产生显著的 KV 容量复用混杂。本仓库将上述陷阱的单变量 A/B 实测数据与工程自愈机制统一沉淀，并提供纯 CPU 秒级离线验证。

## 快速开始（纯 CPU < 1 秒）

无需 GPU 或模型权重，直接解析 56 组原始实验数据并运行 17 项离线单元测试：

```bash
pip install -e ".[dev]"
python examples/run_offline_summary.py
pytest -q
```

如需运行 GPU 在线服务或复现完整 vLLM 压测矩阵，请参考 [config.example.yaml](config.example.yaml) 与 [quantization-benchmark/README.md](quantization-benchmark/README.md)。

## 系统架构与核心结果

- **同一 AWQ 权重 9.33× Kernel 差距**：显式指定 `--quantization awq` 会强制回退 naive kernel（`C=1, p=1024` 仅 `20.6 tok/s`，带宽利用率 `3.9%`）；切换 `--quantization awq_marlin` 后恢复 **`192.6 tok/s`（`C=1` `9.33×`、`C=8` `8.90×`、`C=32` `6.10×`）**，与 `GPTQ-INT4`（`192.6 tok/s`）偏差 `< 0.04%`。
- **Prefix-Cache 基准混杂（`p=4096, C=32`）**：默认开启缓存时 `BF16` P99 TTFT 为 `8781.8 ms`、`GPTQ-INT4` 为 `802.4 ms`（表面差距 `10.94×`）；关闭缓存后 `GPTQ-INT4` P99 TTFT 放大 **`13.18×` 至 `10573.5 ms`**（耗时 `26.17 s → 113.86 s`），而 `BF16` 保持不变（`8659.6 ms`，`105.95 s`），证实差距源于权重量化释放的 KV 池容量（`66 GiB vs 55.19 GiB`）而非 INT4 prefill 更快。
- **双栈 PPL 一致性与 1 GiB Arena 极限自愈**：`vLLM prompt_logprobs` 与 HuggingFace `transformers` 双栈 WikiText-2 PPL 偏差 **`< 0.03%`**（`GPTQ-INT8` 相对 `BF16` 仅 `+0.09%`）；将检测长边 `> 2048` 图像统一右下补零至 `2560×2560`（零坐标偏移）并配合 ORT 会话重建与 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，在 **`1 GiB` ORT Arena 极端压测下 `90/90` 零未捕获异常**；离线 CPU 单测 **`17/17` 全部通过**。

## 局限说明

- 仓库仅开源推理框架、配置模板与基准数据，不包含模型权重（`.safetensors` / `.onnx`）、字体文件及测试图像。
- 量化压测基于 NVIDIA A100-SXM4-80GB（W4A16 Marlin / cuBLAS），在支持原生 FP8 / W4A8 Tensor Core 的 Hopper 架构上加速比会有所不同。

## 许可证

Apache-2.0（详见 [LICENSE](LICENSE)）。
