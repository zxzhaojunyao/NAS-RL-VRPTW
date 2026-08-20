# NAS-RL-VRPTW — Neural Architecture Search for Vehicle Routing with Time Windows

用进化算法自动搜 DQN 网络结构，解带时间窗的车辆路径问题（VRPTW）。A100 跑了 16 小时，5 轮实验，Solomon 基准验证。

> Group project (CDS526) · Lingnan University  
> 4 人小组：周伯健 / 刘耕宇 / 蓝春喜 / 赵钧尧  
> 本人负责：VRPTW 环境动作掩码 + 进化搜索引擎模块

## 结构

```
├── NAS_RL_VRPTW_v7_CDS526.ipynb   # 完整实验 Notebook
├── docs/
│   ├── final-report.pdf            # 项目报告
│   └── presentation.pdf            # 演示文稿
├── results/                        # 5 轮实验数据 + 收敛曲线 + 泛化对比图
│   ├── results_*.json              # 每轮实验原始结果
│   ├── multi_run_convergence.png   # 多轮收敛趋势
│   ├── solomon_generalization.png  # Solomon 基准泛化
│   └── ...
└── README.md
```

## 我写的部分

**SECTION 3 — VRPTW 环境动作掩码**：Gymnasium 环境，给 DQN 做动作屏蔽——已经访问过的客户、超容量的、超时间窗的，全部把 Q 值打成 -∞，不让智能体瞎选。v7 能收敛全靠这个。

**SECTION 6 — 进化搜索引擎**：随机排序（Stochastic Ranking）+ Fitness Sharing + 确定性拥挤 + 自适应算子选择（AOS）。整个 NAS 的搜索逻辑一半是老子写的。

## 跑

```bash
# 推荐 Colab A100 GPU
# 打开 notebook 按顺序跑 Cell 1-11
# Cell 4 进化搜索约 3h/轮，5 轮约 16h
# 有 checkpoint 续跑，Colab 断了也不怕
```

## 技术栈

PyTorch · Gymnasium · 进化算法（EA） · DQN · VRPTW · Solomon Benchmark