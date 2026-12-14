# DPO 训练记录：ModelScope + ms-swift

用 ms-swift 4.6.2 的 DPO，在 ModelScope Notebook 免费 GPU 上对 Qwen2.5-0.5B-Instruct 做一次小规模 LoRA 偏好对齐，跑通完整链路。

## 输入配置

- **模型**：`Qwen/Qwen2.5-0.5B-Instruct` + LoRA（rank 8，alpha 32，`all-linear`）
- **数据集**：`swift/orca_dpo_pairs`，取 500 条，`split_dataset_ratio 0.2` → **400 训练 / 100 评估**
  - 字段映射：`question → query`、`chosen → response`、`rejected → rejected_response`
  - 按 `max_length 1024` + `truncation_strategy delete` 过滤后，实际 **385 训练 / 97 评估**（约 4% 超长样本被丢弃）
- **DPO 超参**：
  - `--rlhf_type dpo`
  - `torch_dtype float16`（`fp16 true`），不使用 bf16
  - `per_device_train_batch_size 2`、`gradient_accumulation_steps 8`
  - `max_steps 50`、`max_length 1024`
  - `learning_rate 1e-5`、`beta 0.1`
  - `per_device_eval_batch_size 4`
  - `eval_steps 50`、`save_steps 25`
  - `seed 42`

## 环境

- ModelScope Notebook 免费 GPU：NVIDIA **A10 24GB**，8 vCPU / 32GB
- `torch 2.13.0+cu130`，`ms-swift 4.6.2`
- 单次会话上限 **≤ 4 小时**
- 云电脑仅做编排与代码准备，实际训练在 Notebook 完成
- GRPO / DPO 训练均**不消耗魔粒**（魔粒只用于 API-Inference 与 AIGC 训练）

## 运行命令

`run_dpo_train.sh` 的核心 `swift rlhf` 命令（不含任何密钥）：

```bash
swift rlhf \
  --rlhf_type dpo \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --tuner_type lora \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --dataset 'swift/orca_dpo_pairs#500' \
  --split_dataset_ratio 0.2 \
  --torch_dtype float16 \
  --fp16 true \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --max_steps 50 \
  --max_length 1024 \
  --learning_rate 1e-5 \
  --beta 0.1 \
  --per_device_eval_batch_size 4 \
  --eval_strategy steps \
  --eval_steps 50 \
  --save_strategy steps \
  --save_steps 25 \
  --save_total_limit 2 \
  --logging_steps 1 \
  --logging_dir output/dpo-train/tensorboard \
  --report_to tensorboard \
  --output_dir output/dpo-train \
  --no_add_version \
  --seed 42
```

Notebook 使用方式见 dpo_demo.ipynb。

## 输出

| 指标 | 值 |
| --- | --- |
| `train_runtime` | 224.8 s（3m45s） |
| `train_loss`（全程均值） | 0.2122 |
| 末步 loss | 0.0265 |
| 末步 rewards/chosen | -0.52 |
| 末步 rewards/rejected | -1.97 |
| 末步 rewards/accuracies | 1.0 |
| 末步 rewards/margins | 1.44 |
| eval（97 条）loss | 0.1201 |
| eval rewards/accuracies | 0.98 |
| eval rewards/margins | 3.66 |
| checkpoint | `checkpoint-50`（LoRA adapter） |

## 观察

- 末步训练集偏好准确率 1.0、eval 偏好准确率 0.98，margin 从训练 1.44 到评估 3.66。
- 这是 **385 条训练样本 + 50 步** 的小样本演示，eval accuracy 0.98 很容易过拟合，**不代表泛化能力**。
- 0.5B 小模型 + 少量数据仅作 DPO 机制演示，不代表该方法的性能上限。

## 文件说明

- `dpo_curve.png`：loss / rewards / accuracy / margin 四联图（1800×1125）
- `logging.jsonl`：逐 step 指标（50 个 train step + eval + train_runtime，共 53 行）；含 `NaN` 字面量，Python `json.loads` 可直接解析
- `dpo_demo.ipynb`：完整 Notebook 流程（环境检查、依赖安装、smoke、后台训练、日志与曲线）
