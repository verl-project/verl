# Ascend使用教程

## 简介

昇腾全面支持verl使用与开发，本文档全面介绍了如何在华为昇腾芯片NPU上使用verl。

Last updated: 12/22/2026.

## 目录结构

```text
zh/
├── get_start/                     # 快速入门指南
├── feature_support/               # 特性支持说明
├── model_support/                 # 模型支持说明
├── dev_guide/                     # 开发指南
├── faq/                           # 常见问题解答
└── contribution_guide/            # 社区贡献指南
```

## 最新消息

- [verl-ascend-recipe建仓](https://github.com/verl-project/verl-ascend-recipe) - 新增昇腾recipe
- [verl on Ascend 2026Q2 roadmap](https://github.com/verl-project/verl/issues/5526) - 2026Q2 roadmap已发布

## 快速开始

> SGLang 1.0.0 镜像仅支持 A3 和 A5（950）。A2（910B）请使用 `latest-vllm-910b-ubuntu`。
> 如需使用 SGLang，请选择[包含 SGLang 0.5.10 的 verl v0.9.1 发布镜像](./get_start/dockerfile_build_guidance.rst)。

- [昇腾镜像说明](./get_start/dockerfile_build_guidance.rst) - 构建并使用昇腾环境的Docker镜像  
- [昇腾安装指南](./get_start/install_guidance.rst) - 在昇腾NPU上自定义安装verl                                                    
- [昇腾快速上手说明](./get_start/quick_start.rst) - 快速上手在昇腾NPU上运行verl
- [昇腾安装指南(Ascend 950PR&950DT系列产品)](./get_start/install_guidance_950.rst) - Ascend 950PR&950DT 系列产品安装指南
- [基于 CANN 基础镜像的源码安装](./get_start/container_source_install.rst) - 在 A3 Ubuntu 容器中准备环境并执行源码安装

## 特性支持说明

- [训练配置参数与指标说明](./dev_guide/model_dev/parameter_and_metrics.md) - 支持的verl框架特性/参数列表
- [NPU高级特性指南](./feature_support/npu_advance_features.md) - NPU相关常用特性/环境变量说明
- [昇腾后端特性指南](./feature_support/ascend_backend_features.md) - NPU 上 verl 后端特性支持说明

## 模型支持说明

- [NPU模型与算法支持情况](./model_support/model_and_algorithm_support.md) - 支持的模型/算法列表
- [最佳实践示例](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/zh/model_support/examples) - 最佳实践与模型部署示例

## 开发指南

- [模型开发](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/zh/dev_guide/model_dev)
    - [模型迁移至NPU指南](./dev_guide/model_dev/transfer_to_npu_guide.md) - 模型迁移指南
    - [训练配置参数与指标说明](./dev_guide/model_dev/parameter_and_metrics.md) - 训练参数与指标
    - [模型评测](./dev_guide/model_dev/evaluation.md) - 模型评测指南
- [精度调试](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/zh/dev_guide/precision_analysis)
    - [精度对齐指南](./dev_guide/precision_analysis/precision_alignment.md) - 精度对齐指南
    - [精度调试器](../en/dev_guide/precision_analysis/precision_debugger.md) - 精度问题排查工具
- [性能调优](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/zh/dev_guide/performance)
    - [昇腾性能分析指南](./dev_guide/performance/ascend_performance_analysis_guide.md) - 性能分析指南
    - [昇腾性能调优指南](./dev_guide/performance/perf_tuning_on_ascend.rst) - 性能调优指南
    - [Profiling采集指导](./dev_guide/performance/ascend_profiling.rst) - profiling工具使用指南

## 支持与反馈

如果您在使用过程中遇到问题，欢迎通过以下方式获取帮助：

1. 查看 [NPU常见问题解答](./faq/faq.rst)
2. 在GitHub Issues中提交问题
3. 联系昇腾技术支持

## 贡献指南

- [verl社区贡献](https://github.com/verl-project/verl/blob/main/CONTRIBUTING.md) - verl社区贡献指南
- [NPU-CI添加指导](./contribution_guide/ascend_ci_guide.rst) - 昇腾环境CI配置与测试

## 相关资源

- [verl官方文档](https://verl.readthedocs.io/)
- [昇腾开发者社区](https://www.hiascend.com/)
