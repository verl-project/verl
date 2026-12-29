# Ascend Tutorial

## Introduction

Ascend fully supports the usage and development of verl. This document comprehensively describes how to use verl on Huawei Ascend NPUs.

Last updated: 12/22/2026.

## Directory structure

```text
zh/
├── get_start/                     # Quick Start Guide
├── feature_support/               # Feature Support
├── model_support/                 # Model Support
├── dev_guide/                     # Development Guide
├── faq/                           # Frequently Asked Questions
└── contribution_guide/            # Community Contribution Guide
```

## Latest News

- [verl-ascend-recipe repository creation](https://github.com/verl-project/verl-ascend-recipe) - Added Ascend recipe
- [verl on Ascend 2026Q2 roadmap](https://github.com/verl-project/verl/issues/5526) - Published the 2026Q2 roadmap

## Quick Start

> The SGLang 1.0.0 image supports only A3 and A5 (950). For A2 (910B), use `latest-vllm-910b-ubuntu`.
> To use SGLang, select the [verl v0.9.1 release image that includes SGLang 0.5.10](./get_start/dockerfile_build_guidance.rst).

- [Ascend Image Guide](./get_start/dockerfile_build_guidance.rst) - Build and use Docker images for the Ascend environment  
- [Ascend Installation Guide](./get_start/install_guidance.rst) - Customize the installation of verl on Ascend NPUs                                                    
- [Ascend Quick Start Guide](./get_start/quick_start.rst) - Get started quickly with running verl on Ascend NPUs
- [Ascend Installation Guide (Ascend 950PR&950DT products)](./get_start/install_guidance_950.rst) - Installation guide for Ascend 950PR&950DT products
- [Source Installation Based on the CANN Base Image](./get_start/container_source_install.rst) - Prepare the environment and perform a source installation in an A3 Ubuntu container

## Feature Support Description

- [Training Configuration Parameters and Metrics](./dev_guide/model_dev/parameter_and_metrics.md) - List of supported verl framework features and parameters
- [NPU Advanced Features Guide](./feature_support/npu_advance_features.md) - Description of common NPU-related features and environment variables
- [Ascend Backend Features Guide](./feature_support/ascend_backend_features.md) - Description of verl backend feature support on the NPU

## Model Support

- [NPU Model and Algorithm Support](./model_support/model_and_algorithm_support.md) - List of supported models and algorithms
- [Best Practice Examples](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/en/model_support/examples) - Best practices and model deployment examples

## Development Guide

- [Model Development](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/en/dev_guide/model_dev)
    - [Model Migration to NPU Guide](./dev_guide/model_dev/transfer_to_npu_guide.md) - Model migration guide
    - [Training Configuration Parameters and Metrics Description](./dev_guide/model_dev/parameter_and_metrics.md) - Training parameters and metrics
    - [Model Evaluation](./dev_guide/model_dev/evaluation.md) - Model evaluation guide
- [Precision Debugging](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/en/dev_guide/precision_analysis)
    - [Precision Alignment Guide](./dev_guide/precision_analysis/precision_alignment.md) - Precision alignment guide
    - [Precision Debugger](../en/dev_guide/precision_analysis/precision_debugger.md) - Precision troubleshooting tool
- [Performance Tuning](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/en/dev_guide/performance)
    - [Ascend Performance Analysis Guide](./dev_guide/performance/ascend_performance_analysis_guide.md) - Performance analysis guide
    - [Ascend Performance Tuning Guide](./dev_guide/performance/perf_tuning_on_ascend.rst) - Performance tuning guide
    - [Profiling Collection Guide](./dev_guide/performance/ascend_profiling.rst) - Profiling tool usage guide

## Support and Feedback

If you encounter any issues during use, you can get help through the following methods:

1. View the [NPU FAQ](./faq/faq.rst)
2. Submit an issue in GitHub Issues
3. Contact Ascend technical support

## Contributing Guide

- [verl Community Contribution](https://github.com/volcengine/verl/blob/main/CONTRIBUTING.md) - verl community contribution guide
- [NPU-CI Addition Guide](./contribution_guide/ascend_ci_guide.rst) - CI configuration and testing in the Ascend environment

## Related Resources

- [verl official documentation](https://verl.readthedocs.io/)
- [Ascend Developer Community](https://www.hiascend.com/)
