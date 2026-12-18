# Ascend Performance Analysis Guide

Last updated: 11/17/2026.

Images use direct resource addresses. When network access is restricted, you can download the corresponding image repository and tool manuals on a network-connected machine and use them offline. For msLeaks/msMemScope operations, select the manual that matches the installed CANN version. The msLeaks introduction link below is for version 8.5 reference.

## Background

Following the release of DeepSeek-R1, reinforcement learning (RL) training for large language models has attracted widespread attention. In the Ascend NPU environment, the verl framework has accumulated extensive experience in performance tuning. This guide systematically summarizes the methodology, including performance data collection and analysis. It aims to help developers use the MindStudio toolchain more efficiently and achieve performance optimization in reinforcement learning scenarios.

### Reinforcement Learning Computation Flow Overview

1. **Rollout**: The policy (actor) model performs inference based on the input prompt sequence to generate responses (response sequences).
2. **ref logprob**: Based on the prompt and the generated response, the reference model calculates the ref logprob for computing KL divergence.
3. **logprob**: Based on the prompt and the generated response, the actor model calculates the logprob for importance sampling.
4. **reward**: Based on the prompt and the generated response, the reward model evaluates the reward value R_N.
5. **update**: Based on the calculated R_N, ref logprob, and logprob, the system calculates the optimization function and policy gradient to update the actor model.

![rl_data_stream](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/rl_data_stream.png)

## Enabling the profiling tool

### Enabling method

For enablement and configuration tutorials, refer to the [Profiling Collection Guide](./ascend_profiling.rst).

## Performance Analysis Methodology

### Overall Performance Overview Analysis

#### 1. Long-Running Task and Resource Bubble Analysis

- **Operation**: Use MindStudio Insight to load profiling data, automatically identify different computation stages, and locate time-consuming tasks and NPU resource bubbles through the RL tab pipeline graph.
- **Value**: Quickly understand the time distribution across different stages.
- **Demonstration**:

![Bubble_analysis](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/Bubble_analysis.png)

#### 2. Load balancing analysis

- **Operation**: View MSTX trace data directly through MindStudio Insight to observe the load balancing across different DP Ranks during the Rollout phase
- **Value**: Quickly identify load imbalance issues
- **Result display:**

![Load_Balancing_Analysis](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/Load_Balancing_Analysis.gif)

#### 3. Overall cluster performance analysis

- **Operation**: Use the rl_analysis feature of MSTT to generate a cluster Timeline thumbnail and observe the overall duration of each stage
- **Value**: Gain a macro-level understanding of cluster performance bottlenecks
- **Guide**: Follow the [Profiling Collection Guide](ascend_profiling.rst) to collect the same number of steps on the required ranks, load all rank directories together into MindStudio Insight, and compare the RL stage timelines. The optional MSTT `rl_analysis` extension requires the documentation bundled with the installed MSTT version (in versions that provide this feature, it is `profiler/msprof_analyze/docs/features/rl_analysis.md`); when using offline, also copy the corresponding source code.
- **Effect display**:

![Cluster%20Performance%20Analysis](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/Cluster%20Performance%20Analysis.png)

### Fine-grained analysis

#### Performance Analysis

- **Operation**: You can load Profiling data using the MindStudio Insight Windows or Linux version.
- **Value**: MindStudio Insight supports analyzing task scheduling efficiency, operator execution performance, computing resource utilization, collective communication performance, and so on. Its Timeline view provides task decomposition and Overlap analysis functions (**a core feature exclusive to MindStudio, not available in NV and other competing products, and an essential tool for AI tuning**), and supports mouse-based interactive analysis.
- **Demonstration**:

![performance%20analysis](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/performance%20analysis.png)

#### Memory Analysis

##### **Analyzing system memory changes using profiling combined with call stacks**

- **Operation**: Enable the call stack and memory view functions when collecting data.
- **Value**: Observe the memory allocation and release of the framework and CANN, and trace back to the front-end Python code using the call stack.
- **Demonstration**: Analyze memory changes using the call stack. The effect is as follows:

![in-memory%20analytics](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/in-memory%20analytics.gif)

##### **Performing in-depth memory analysis using the msleaks tool**

- **Procedure**: Refer to the [msleaks tool user guide](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/latest/devaids/msMemScope/docs/en/user_guide/memory_analysis.md).
- **Benefits**: You can view the line chart of total framework memory allocation or memory block charts. These charts map directly to call stacks, enabling in-depth analysis of framework memory usage.
- **Demonstration**:

![msleaks](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/msleaks.gif)

## Performance Analysis Cases

To perform detailed performance analysis, enable **level1** profiling; otherwise, key operator information is missing.

### 1. host bound diagnosis

"host bound" refers to a situation where the total CPU task volume exceeds the NPU execution time, causing bubbles in NPU execution. You can determine this by checking the Host2Device synchronization lines. If the lines are skewed, it indicates that the set signal occurs earlier than the wait signal. The NPU executes as soon as it is ready, which is also device bound:

![host_bound_1](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/host_bound_1.png)

If it is diagnosed as host bound, you can enable the CPU side to find the dispatch time of each operator. Note that you need to find the accumulated CPU time across all layers rather than a single layer, because the first call takes a long time. For example, for GmmSwigluQuant in the figure below, the first call on the CPU takes 1ms, and each subsequent call only takes 200μs.

![host_bound_2](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/host_bound_2.png)

At this point, some operators are bearing the heavy load while others are holding back performance, and the latter outnumber the former. Prioritize **identifying the top operators whose host execution time exceeds the device execution time, as these are the operators holding back performance**, and hand them over to the operator team for focused analysis.

### 2. Networking Rationality Analysis

Sometimes, the model architecture is not constructed in the most efficient way. This issue is easy to identify in profiling. The following section introduces the analysis approach and provides examples.

Generally, the major hot operators in LLMs are the matrix multiplication calculations in Attention and FFN. Together, they may account for over 70% of the computation time during prefill and over 50% during decode. If the overall time proportion does not meet expectations, unfamiliar operators appear in the profiling results, or there are too many concatenation-type operators, it is worth analyzing the model network architecture. Check whether the operators are used incorrectly. Concatenation-type operators in particular are worth analyzing one by one.

Splicing operators such as slice, split, and concat, and conversion operators such as transpose and cast, often exist due to mismatched preceding and succeeding operators. If the preceding operator can directly perform tail processing on the output, you often save the startup overhead of an operator and a redundant read/write operation. However, such a change does not necessarily align with the basic design principles of operators.

As a positive example, suppose a Matmul operation has an output shape of [m, n0 + n1]. You connect two slice operations after it, both taking this [m, n0 + n1] tensor as input and producing outputs of [m, n0] and [m, n1] respectively. The first optimization approach is to replace the two slice operations with a single split operation. This roughly halves the execution time and releases the device memory of the [m, n0 + n1] tensor as early as possible. A further optimization approach is to split the matrix multiplication weights from [k, n0 + n1] into [k, n0] and [k, n1], dividing the original matrix multiplication task into two (provided that the combined execution time of the two tasks does not degrade significantly compared to the original, and the core allocation strategy does not cause issues). This completely eliminates the slice/split operation.

![network_1](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/network_1.png)

Consider a counter-example: Rmsnorm(fp16)+Cast(fp16->fp32)+Matmul(fp32). Although both the input and output of Rmsnorm are fp16, the internal calculation uses fp32 to ensure the precision of accumulation operations. If you fuse Cast into Rmsnorm, Rmsnorm can omit a final fp32->fp16 cast because it already uses fp32 for internal calculations. Together with the eliminated Cast, this saves two casts in total and avoids one precision loss. Although this seems to improve both precision and performance, an Rmsnorm with fp16 input and fp32 output violates the principle (the core input and output must be the same data type). Unless you can frequently find such structures in open-source models to prove their universality, the operator team will not allow creating such an operator.

![network_2](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/network_2.png)

### 3. Preliminary Operator Performance Diagnosis

Analyze `./ASCEND_PROFILER_OUTPUT/op_summary.csv` to determine whether operators have performance issues (the current CANN version exports operator details as op_summary.csv; CANN 8.x and earlier use operator_details.csv).

The Profiling tool collects the average busy time of these pipelines across different cores (xxx_time), divides it by the full kernel execution time of the slowest core (task_duration), and derives the pipeline utilization (xxx_ratio). Although these pipelines have mutual dependencies, and data transfer pipelines compete for bandwidth, operators can overlap each other if they are designed properly. Therefore, we can preliminarily conclude that **when the execution time of an operator is sufficiently large, the operator should become bound on a specific pipeline**, that is, the utilization should reach a certain level. Empirically, when the execution time of a single operator reaches 50μs, you can consider that the operator should be on the bound pipeline, achieving a utilization rate of 80% or higher.

Take the following figure as an example. The first row is an FA operator, and the second row is a Matmul operator. FA achieves a utilization rate of 88.1% on the vec pipeline. The Matmul operator achieves a utilization rate of 89.8% on the mac pipeline. Their performance is considered acceptable.

![Operator%20performance](https://raw.githubusercontent.com/chengminhua/verl_data/main/MindStudio_Insight_use/Operator%20performance.png)

### 4. Affinity Shape Adjustment

For a model, you cannot control the hyperparameters. However, you can control factors such as concurrency, weight format, and sharding strategy to accommodate operators and maximize performance. This section discusses adjustment directions worth trying on the model side, focusing on operator data movement efficiency and load balancing.

#### 4.1 Data movement efficiency-friendly shapes

MTE2 is a pipeline whose efficiency is severely affected by shape. To achieve maximum transfer efficiency with MTE2, you must ensure that at least one of the following two conditions is met:

**(1) The matrix being moved uses nz as the format (optimal)
(2) The tail axis of the matrix being moved is 512-byte aligned and is not an integer multiple of 16 KB (near-optimal)**

For weight matrices, you typically satisfy condition (1) during the inference phase, especially during decoding, and condition (2) during the training phase. **If you cannot satisfy condition (1), you must accommodate condition (2)**. Typical approaches include:

1、If condition (1) is not met, and the leading axis of the matrix is affinity-friendly while the trailing axis is not, transpose it.
2、Adjust the TP sharding strategy to avoid trailing axes that are not affinity-friendly.

#### 4.2 Load Balancing Affinity Shape

When the operator shape is small, constrained by the operator semantics, we might not be able to utilize all cores. Even if all cores are enabled, the load balancing is poor. This subsection mainly analyzes small shapes in the decode phase.

First, determine the number of cores on the current NPU card. If you are unsure, and the profiling output shows numbers like 20 and 40, the card has 20 cores. Otherwise, it has 24 cores. Here, the 24 cores actually represent a group consisting of one cube and two vectors. You can consider one cube as the primary core, with two vectors as secondary cores. If an operator is a pure vector operator, the concept of groups no longer applies. The 40 or 48 vector cores act as primary cores and directly fetch logical tasks independently.

For vector operators in large language models (LLMs), a common core splitting strategy is to split along the highest dimension, that is, the batch dimension. This strategy is common in norm and dynamic quantization operators that perform reduction operations on low dimensions (also known as the tail axis). Another strategy is to flatten the entire operator, which allows the operator to be split very finely, for example, elementwise operators. For the first strategy, you can focus on the load balancing issue on the model side. For example, if you set the batch size to 48, but the hardware has 40 vector cores, these 40 cores will loop twice. In the second loop, most cores will have nothing to do, so this batch size can be considered unfriendly. If you set the batch size to 80 (that is, a multiple of 40), the performance is expected to be lossless. In the same situation, if the card has 48 cores, you can consider a batch size of 48 to be very friendly.

For cube operators, a common core partitioning strategy is to split M and N using base blocks. The K axis is the accumulation axis, and partitioning cores along it introduces determinism issues. The most common block sizes are baseM=128 and baseN=256. In the decode phase, the time consumption is basically spent moving weights. This is because the M dimension of the activation is extremely small, and the M direction is likely split into only one block. Therefore, the right matrix only needs to be moved once. Thus, within the range of M≤128, you can increase M freely, which is basically lossless for performance. If M is greater than 128, you can consider (128, 256] as the next performance tier.
In addition to M, the task of splitting the N axis also affects operator affinity. For example, the MLA preprocessing in deepseekR1 uses the same activation (with the shape [batch_size, 7168]) to perform matrix multiplication with two weights. These weights have the shapes [7168, 1536] and [7168, 576]. When the batch_size is small, even if baseN is shortened to 128, the N axis cannot use all the cores. Therefore, the time consumption of each of these two matrix multiplications is approximately equal to the time consumption of a single matrix multiplication. This single matrix multiplication has the shape [7168, 2112] and is formed by concatenating their weights along the N axis. If you only consider model competitiveness, you should merge these two weights; otherwise, the bandwidth utilization of both small matrix multiplications will be very poor.

For the Attention operator, common core partitioning strategies are q_seqlen, batch_size, and kv_headnum. In the incremental phase, q_seqlen is merged by the MTP and GQA multiples, but it usually does not exceed 128, so a second task cannot be partitioned. Therefore, the parallelism is basically batch_size * kv_headnum.

In summary, you can identify whether an operator has a load balancing issue based on the shape information and operator category. This allows you to predict the splitting strategy selection and the batch strategy for maximum throughput.
