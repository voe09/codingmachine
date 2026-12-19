<!-- markdownlint-disable MD013 MD024 MD029 -->

# 科学空间 + SOTA LLM 阅读路线

更新日期：**2026-12-18**

资料截点：外部论文与作者文章的选读清单截至 **2026-12-18**；Marin 实践案例截至 **2026-12-18**。`前沿`条目优先采用论文、技术报告、官方博客、模型卡和官方仓库；新近工作的证据还在积累，阅读时要把作者自报结果和独立复现分开看。这是一份精选路线，不是对所有新论文的全面盘点。

这份文档的目标，不再是“先看 Su，再看站外论文”，而是把它们**揉成一条可执行的阅读路线**。  
核心思路是：

1. 先用经典论文建立骨架。
2. 再用苏剑林的博客把关键机制真正想明白。
3. 再补截至 2026-12-18 的技术报告与论文，理解 frontier 的主要方向；用下文的 Marin 案例观察研发判断如何落地。
4. 最后对照官方代码仓库和 benchmark，避免停留在“只会读 paper”。

如果只用一句话概括：  
**Su 最强的是把机制讲透；SOTA 论文最强的是告诉你工业界最近到底在做什么。两者必须交叉读。**

## 怎么用这份路线

我统一用下面四种标签：

- `骨架`：建立全局框架，先读。
- `深挖`：苏剑林最有价值的“把问题讲透”的文章。
- `前沿`：2025-2026 还很新的方向或技术报告。
- `代码`：最值得直接读实现的官方 repo / benchmark / trainer。

阅读时最好按每个主题里给出的**顺序**走，不要只挑最新的读。  
你这次提的要求其实很关键：**“最新”不等于“最好入口”**。真正高效的做法是“骨架 -> 深挖 -> 前沿 -> 代码”。

## 一张总图

全篇有九个分支。第 7–9 节可以连读，从模型怎样接受反馈，一直读到系统怎样用反馈改进下一代。

1. Transformer 主干、Decoder-only、位置编码与 RoPE
2. 长上下文与长度外推
3. Attention 效率、MLA、线性注意力、Residual / Hyper-Connection 新结构
4. MoE、训练稳定性、优化器、缩放规律
5. Tokenizer、随机分词、token-free 路线
6. 预训练数据、目标函数、数据配比、continued pretraining / mid-training
7. Post-training：SFT、DPO、online preference、reasoning RL、OPD、SDPO
8. Agentic training、coding agents、agent benchmark、agent training framework
9. 递归自我改进（Recursive Self-Improvement，RSI）

近期选读可以从三篇入手。[第 7 节](#frontier-post-training)的 MiniMax-M4 说明领域专家怎样教同一个学生，[第 8 节](#agentic-training)的 DR Tulu 2 把训练信号追溯到搜索环境，[第 9 节](#rsi)的 Improving the Improver 则检验各代智能体改写后继程序的能力。

## 先看这张对照表

如果你不想一上来就从头顺读，可以先按“我眼下最想搞懂什么”来选主线：

- **主干为什么是 Decoder-only + RoPE？**  
  `AIAYN -> Su 8130 / 8231 / 8265 -> RoFormer -> Su 9529 / 10347 / 9675`
- **长上下文到底怎么扩，RoPE 为什么老是绕不过去？**  
  `Su T7 / T8 / T9 / T12 / T15 / T16 -> YaRN -> LongRoPE -> hybrid 模型长上下文解码 -> yarn 代码`
- **KV cache、attention 效率、MLA、线性注意力最近怎么演化？**  
  `GQA -> Su 10091 -> DeepSeek-V2 -> Su T20 / T21 -> Kimi Linear -> GDN2 / Su 11945 / Stable GDN2 -> TTT / Su 11993 -> Attention Residuals -> DeepSeek-V4 -> Qwen3.8-Next -> DeepSeek-V4.1-Flash -> Continuum Attention / Su 11980`
- **MoE 和大规模训练 recipe 为什么现在又变成重点？**  
  `Switch / GLaM / Mixtral -> Su MoE 环游记 1-9 -> Scaling Laws / Chinchilla -> AdaGrad / Shampoo / SOAP -> Muon / QK-Clip -> Su 炼丹 8-11 / 慢即是快 1-2 -> 有效学习率 / AIR -> 旋转调度 / Su Muon 优化理论 -> Qwen3.8-Next`
- **Tokenizer 还是不是核心问题？**  
  `BPE / SentencePiece -> Su BytePiece / 随机分词 -> ByT5 / MEGABYTE / BLT`
- **pretraining / mid-training 的数据和目标函数怎么读？**
  `The Pile / Dedup / DoReMi -> OLMo / DataComp-LM -> Don’t Stop Pretraining -> 损失重加权 -> DeepSeekMath / Qwen3 -> K2-Horizon 开放资料 -> Su LM Loss`
- **post-training 现在最前沿的主线是什么？**  
  `InstructGPT -> DPO -> DeepSeek-R1 / GRPO -> OPD -> MiniMax-M4 多教师蒸馏 -> CASE 选题 -> OPHD 复用轨迹`
- **agentic training 到底是在训什么？**  
  `Qwen3-Coder-Next -> SWE-Trail -> ProgramGen 的仓库测试 -> WebRelay 的轨迹验证 -> DR Tulu 2 的搜索环境 -> OSCP 的逐步监督`
- **怎样检验一个系统能否改进自己的下一代？**
  `STOP -> Darwin Gödel Machine -> 递归自博弈与能力保留 -> Improving the Improver 的逐代对照`

---

## 1. Transformer 主干、Decoder-only、位置编码与 RoPE

这一支解决的问题是：**今天的 LLM 主干为什么几乎都长成 Decoder-only + RoPE 这一套？**

### 推荐顺序

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) `骨架`  
   Transformer 的起点。
2. [让研究人员绞尽脑汁的Transformer位置编码](https://spaces.ac.cn/archives/8130) `深挖`  
   先把位置编码全景图立起来。
3. [Transformer升级之路：1、Sinusoidal位置编码追根溯源](https://spaces.ac.cn/archives/8231) `深挖`  
   适合建立 Su 后续文章的数学风格。
4. [Transformer升级之路：2、博采众长的旋转式位置编码](https://spaces.ac.cn/archives/8265) `深挖`
5. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) `骨架`  
   这里建议和上面第 4 篇对读。
6. [为什么现在的LLM都是Decoder-only的架构？](https://spaces.ac.cn/archives/9529) `深挖`
7. [《为什么现在的LLM都是Decoder-only的架构？》FAQ](https://spaces.ac.cn/archives/9547) `深挖`
8. [Decoder-only的LLM为什么需要位置编码？](https://spaces.ac.cn/archives/10347) `深挖`
9. [Transformer升级之路：10、RoPE是一种β进制编码](https://spaces.ac.cn/archives/9675) `深挖`  
   这是整条 RoPE 主线最关键的一篇。
10. [Transformer升级之路：12、无限外推的ReRoPE？](https://spaces.ac.cn/archives/9708) `深挖`
11. [Transformer升级之路：16、“复盘”长度外推技术](https://spaces.ac.cn/archives/9948) `深挖`

### 这一节读完，你应该能回答

1. 为什么 RoPE 会比“纯 absolute PE”更适合 LLM？
2. 为什么主流大模型还是以 Decoder-only 为主？
3. 为什么 RoPE 几乎天然会把你带进“长上下文”问题？

---

## 2. 长上下文与长度外推

这一支解决的问题是：**上下文窗口为什么难扩？能扩到多长？哪些方法真的有工程价值？**

### 推荐顺序

1. [Transformer升级之路：7、长度外推性与局部注意力](https://spaces.ac.cn/archives/9431) `深挖`
2. [Transformer升级之路：8、长度外推性与位置鲁棒性](https://spaces.ac.cn/archives/9444) `深挖`
3. [Transformer升级之路：9、一种全局长度外推的新思路](https://spaces.ac.cn/archives/9603) `深挖`
4. [Transformer升级之路：10、RoPE是一种β进制编码](https://spaces.ac.cn/archives/9675) `深挖`
5. [Transformer升级之路：12、无限外推的ReRoPE？](https://spaces.ac.cn/archives/9708) `深挖`
6. [Transformer升级之路：14、当HWFA遇见ReRoPE](https://spaces.ac.cn/archives/9731) `深挖`
7. [Transformer升级之路：15、Key归一化助力长度外推](https://spaces.ac.cn/archives/9859) `深挖`
8. [Transformer升级之路：16、“复盘”长度外推技术](https://spaces.ac.cn/archives/9948) `深挖`
9. [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) `骨架`
10. [LongLoRA: Efficient Fine-tuning of Long-Context Large Language Models](https://arxiv.org/abs/2309.12307) `骨架`
11. [LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753) `前沿`
12. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) `前沿`
    把 1M context 训练和稀疏 / 压缩 attention 的系统设计放在一起看。
13. [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653) `前沿`
    适合对照其 1M context、KDA / Gated MLA 混合结构和 long-horizon agent 训练。
14. [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969) `前沿`
    2026-09-17。接着 V4 看 Causal Encoder-Decoder、CSA2、FP4 KV cache 和 SWA Bounded Replay 如何分别降低 prefill 计算与长期缓存成本；报告的窗口上限是 1M token。
15. [Splitting Prompt Prefill from Response Replay for Context-Parallel Long-Context LLM Post-Training](https://arxiv.org/abs/2609.33133) `前沿`
    2026-09-27。AugTree 针对一个长 prompt 派生多个 RL response 的训练阶段，把共享 prompt 的 prefill 与可微的 response replay 分开；这是训练吞吐问题，不是模型长度外推或长程利用能力的证据。
16. [Accelerating Long-Context Decoding in Large-Scale Hybrid LLMs Without Retraining](https://arxiv.org/abs/2611.06133) `前沿`
    2026-11-04。对 hybrid 模型保留的全注意力层，逐层选择近邻窗口、固定前缀和相关历史 token；作者在六个模型、21 个长上下文数据集上报告精度与解码速度。它优化已有窗口内的解码，不能证明窗口外推能力。

### 代码 / 工具

- [jquesnelle/yarn](https://github.com/jquesnelle/yarn) `代码`
- [DeepSeek-V4 模型集合](https://huggingface.co/collections/deepseek-ai/deepseek-v4) `代码`
- [DeepSeek-V4.1-Flash 模型卡与权重](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) `代码`
- [MoonshotAI/Kimi-K3](https://github.com/MoonshotAI/Kimi-K3) `代码`

### 这一节的阅读心法

先判断模型能否利用长上下文，再比较 1M / 2M token 的窗口数字：

1. 是**位置编码失效**，还是**attention 结构本身不鲁棒**？
2. 是**训练长度不够**，还是**推理时插值方法有问题**？
3. 是**paper 里的 window**，还是**模型真的会用 long context**？

Su 在这里的价值，比很多综述都高，因为他会强迫你问“为什么这个方法会有效”。

---

## 3. Attention 效率、MLA、线性注意力、Residual / Hyper-Connection 新结构

这一支解决的问题是：**算力和 KV cache 不够时，主干结构怎么改？**

### 推荐顺序

1. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) `骨架`
2. [缓存与效果的极限拉扯：从MHA、MQA、GQA到MLA](https://spaces.ac.cn/archives/10091) `深挖`
3. [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) `骨架`  
   MLA 在这里正式进入主流叙事。
4. [Transformer升级之路：20、MLA好在哪里?（上）](https://spaces.ac.cn/archives/10907) `深挖`
5. [Transformer升级之路：21、MLA好在哪里?（下）](https://spaces.ac.cn/archives/11111) `深挖`
6. [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) `前沿`  
   这是 MLA + DeepSeekMoE 真正走到前线的报告。
7. [Transformer升级之路：3、从Performer到线性Attention](https://spaces.ac.cn/archives/8338) `深挖`
8. [线性Transformer应该不是你要等的那个模型](https://spaces.ac.cn/archives/8610) `深挖`
9. [线性注意力简史：从模仿、创新到反哺](https://spaces.ac.cn/archives/11033) `深挖`
10. [为什么DeltaNet要加L2 Normalize？](https://spaces.ac.cn/archives/11486) `深挖`  
    这是 Su 在 2025 年末补的一个很好的“线性注意力细节课”。
11. [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692) `前沿`  
    虽然是 2025-10-30 提交，但它代表的是 2025 下半年之后最值得关注的高效注意力路线。
12. [Attention Residuals](https://arxiv.org/abs/2603.15031) `前沿`  
    2026-03-16 提交。这个工作不改 QKV 本身，而是改“层间信息如何聚合”。
13. [Attention Residuals 回忆录](https://spaces.ac.cn/archives/11664) `深挖`  
    2026-03-19。非常适合和上面的 tech report 对读。
14. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) `前沿`
    CSA / HCA 与 mHC 分别改造长上下文 attention 和残差连接。
15. [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653) `前沿`
    69 层 KDA + 24 层 Gated MLA，并把 Attention Residuals 和 Stable LatentMoE 用到 2.8T 参数规模。
16. [简单谈谈K3的MoE和Attention](https://spaces.ac.cn/archives/11848) `深挖`
    2026-08-04。和 K3 技术报告对读，用来理解 KDA、Gated MLA、AttnRes 与 LatentMoE 的组合动机。
17. [The Key to Going Linear: Analysis-Driven Transformer Linearization](https://arxiv.org/abs/2607.07706) `前沿`
18. [LogSumExp和Softmax的泰勒展开](https://spaces.ac.cn/archives/11814) `深挖`
19. [将Softmax Attention线性化为Gated DeltaNet](https://spaces.ac.cn/archives/11823) `深挖`
    第 17-19 项从 Softmax 近似推到 Gated DeltaNet，适合当作一组读。
20. [低精度Attention可能存在有偏的舍入误差](https://spaces.ac.cn/archives/11371) `深挖`
    2025-10-27。适合在你开始关心 BF16 / FP8 / low precision inference 时读。
21. [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320) `前沿`
    2026-08-31。对照 Gated DeltaNet / 全局注意力混合层、continued pretraining 时的 Qwen Sparse Attention，以及四分支 Gated Residual；重点看结构变化如何连带改变训练稳定性和最优超参数。
22. [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969) `前沿`
    2026-09-17。与 V4 对读：CSA2 跨层复用、FP4 KV cache 和 SWA Bounded Replay 分别压缩哪一层存储？报告称全局 KV cache 降至每 token 890 字节，约为 V4-Flash 的四分之一。
23. [Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](https://arxiv.org/abs/2605.22791) `前沿`
    先看 key 侧擦除门与 value 侧写入门如何解耦，再读 Su 的稳定性追问。论文的 1.3B / 100B-token 对比支持所测设置下的收益，不能直接外推到 frontier 规模。
24. [如何让GDN2更稳定一些？](https://spaces.ac.cn/archives/11945) `深挖`
    2026-10-09。结合上篇更新矩阵检查稳定性条件；把稳定性分析和模型质量评测分开读。
25. [Continuum Attention](https://arxiv.org/abs/2610.20586) `前沿`
    2026-10-14。将离散 key/value 查找换成分段线性记忆曲线上的积分；作者给出闭式归一化与小规模验证，仍保留二次序列复杂度，大规模泛化尚待验证。
26. [连续化 Softmax Attention](https://spaces.ac.cn/archives/11980) `深挖`
    2026-10-19。与 Continuum Attention 对读，推导“连续化”改变了哪一部分注意力定义。
27. [Learning to (Learn at Test Time): RNNs with Expressive Hidden States](https://arxiv.org/abs/2407.04620) `骨架`
    TTT 层把隐状态设为可更新的模型；先分清序列层内部的测试时更新与整个 LLM 的后训练。
28. [平均之路：从Attention到TTT](https://spaces.ac.cn/archives/11993) `深挖`
    2026-11-01。接着 Su 的 Softmax 线性化文章读，比较注意力、线性递归状态与 TTT 的更新形式。
29. [Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability](https://arxiv.org/abs/2611.34051) `前沿`
    2026-11-25。接在 GDN2 和 Su 的稳定性分析后读：作者将长上下文训练失稳归因于非对称擦除造成的状态放大，并提出对称擦除与受控残差写入。论文的状态增长上界依赖理论假设；约 1.6B 参数模型上的 128K 检索与下游结果仍需按实验设置解读。

**GDN2 稳定性续读。** 第 24、29 项之后读 Su 的两篇推导。12 月 2 日的文章把满足谱范数约束的可行域写成椭球，再将更新向量投影到其中。12 月 10 日的续篇直接在椭球内参数化。对照两式，检查哪些方向会被投影改变，哪些方向在参数化时已经受到约束。[如何让 GDN2 更稳定一些？（二）](https://spaces.ac.cn/archives/12029) · [（三）](https://spaces.ac.cn/archives/12045)

### 代码 / kernel / 实现

- [deepseek-ai/DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) `代码`
- [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear) `代码`
- [MoonshotAI/Attention-Residuals](https://github.com/MoonshotAI/Attention-Residuals) `代码`
- [MoonshotAI/FlashKDA](https://github.com/MoonshotAI/FlashKDA) `代码`
- [MoonshotAI/Kimi-K3](https://github.com/MoonshotAI/Kimi-K3) `代码`
- [QwenLM/Qwen3.8](https://github.com/QwenLM/Qwen3.8) `代码`
- [Qwen3.8-Flash-Next 模型卡与权重](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) `代码`
- [DeepSeek-V4.1-Flash 模型卡与权重](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) `代码`
- [NVlabs/GatedDeltaNet-2](https://github.com/NVlabs/GatedDeltaNet-2) `代码`

### 这一节的阅读心法

这些结构分别回答不同问题：

- GQA / MLA：主要解决 **KV cache 与推理效率**
- CSA / HCA / CSA2、DeltaNet / Kimi Linear / KDA / Qwen Sparse Attention：主要解决 **长序列效率与表达能力**
- Attention Residuals / mHC：主要解决 **层间信息混合方式**
- Kimi K3：观察 KDA、Gated MLA、AttnRes 和 LatentMoE 如何进入一套完整 recipe
- Qwen3.8-Next：对照另一条 Gated DeltaNet + sparse MoE 路线，并把结构、训练成本与稳定性放在同一组消融实验里看
- GDN2 与 Continuum Attention：前者修改固定大小状态的擦除/写入，Stable GDN2 进一步处理状态失稳；后者重新定义 Softmax 注意力的离散查找。复杂度和验证规模也不同

---

## 4. MoE、训练稳定性、优化器、缩放规律

这一支解决的问题是：**大模型怎么在更大规模上稳定训练、便宜训练、稀疏训练？**

### 推荐顺序

1. [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) `骨架`
2. [GLaM: Efficient Scaling of Language Models with Mixture-of-Experts](https://arxiv.org/abs/2112.06905) `骨架`
3. [Mixtral of Experts](https://arxiv.org/abs/2401.04088) `骨架`
4. [MoE环游记：1、从几何意义出发](https://spaces.ac.cn/archives/10699) `深挖`
5. [MoE环游记：2、不患寡而患不均](https://spaces.ac.cn/archives/10735) `深挖`
6. [MoE环游记：3、换个思路来分配](https://spaces.ac.cn/archives/10757) `深挖`
7. [MoE环游记：4、难处应当多投入](https://spaces.ac.cn/archives/10815) `深挖`
8. [MoE环游记：5、均匀分布的反思](https://spaces.ac.cn/archives/10945) `深挖`
9. [MoE环游记：6、最优分配促均衡](https://spaces.ac.cn/archives/11619) `深挖`
10. [MoE环游记：7、动态激活极简解](https://spaces.ac.cn/archives/11626) `深挖`
11. [MoE环游记：8、强制序列级均衡](https://spaces.ac.cn/archives/11760) `深挖`
12. [MoE环游记：9、门控归一化之争](https://spaces.ac.cn/archives/11782) `深挖`
    第 6-9 篇补齐了分配优化、动态激活、序列级均衡和门控归一化。
13. [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) `骨架`
14. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) `骨架`
15. [解构Scaling Law：优化、架构、数据的三重奏](https://spaces.ac.cn/archives/11833) `深挖`
    2026-07-29。把 scaling law 拆成优化、架构和数据三项因素。
16. [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954) `骨架`
17. [Muon续集：为什么我们选择尝试Muon？](https://spaces.ac.cn/archives/10739) `深挖`
18. [QK-Clip：让Muon在Scaleup之路上更进一步](https://spaces.ac.cn/archives/11126) `深挖`
19. [Muon优化器指南：快速上手与关键细节](https://spaces.ac.cn/archives/11416) `深挖`
20. [为什么官方版Muon比MuP版多出一个max(1, ·)？](https://spaces.ac.cn/archives/11772) `深挖`
21. [滑动平均视角下的权重衰减和学习率](https://spaces.ac.cn/archives/11459) `深挖`
22. [让炼丹更科学一些（七）：步长调度与权重平均](https://spaces.ac.cn/archives/11804) `深挖`
23. [让炼丹更科学一些（八）：多阶段训练的学习率](https://spaces.ac.cn/archives/11879) `深挖`
    2026-08-31。把多阶段训练的学习率选择放回各阶段目标与终点最优性的框架，不要只记一条通用 schedule。
24. [Adaptive Subgradient Methods for Online Learning and Stochastic Optimization](https://jmlr.org/papers/v12/duchi11a.html) `骨架`
    AdaGrad 原论文；先看自适应预条件子的出发点，再读 Su 对经典方法的拆解。
25. [让炼丹更科学一些（九）：经典自适应梯度算法](https://spaces.ac.cn/archives/11882) `深挖`
    2026-09-05。从 AdaGrad 的二阶矩逆平方根与对角近似，串到 RMSProp、Adam 和 Shampoo。
26. [让炼丹更科学一些（十）：单调性假设的拆与补](https://spaces.ac.cn/archives/11885) `深挖`
    2026-09-14。对照前篇收敛推导：去掉恒定学习率与预条件子单调性的限制后，哪些结论还能保留？
27. [Shampoo: Preconditioned Stochastic Tensor Optimization](https://arxiv.org/abs/1802.09568) `骨架`
    从按张量维度维护预条件矩阵的设计出发，补上 AdaGrad 到矩阵预条件的过渡。
28. [SOAP: Improving and Stabilizing Shampoo using Adam](https://arxiv.org/abs/2409.11321) `骨架`
    对照 Shampoo：在其预条件子的特征基中使用 Adam，理解坐标变换、更新频率与计算成本的取舍。
29. [慢即是快：1. Shampoo的尽头是Muon？](https://spaces.ac.cn/archives/11917) `深挖`
    2026-09-28。接在 Shampoo、SOAP 和 Muon 后读，沿矩阵预条件这条线比较三者；标题中的问题不应当直接当作等价性结论。
30. [慢即是快：2. Adam的尽头还是Muon？](https://spaces.ac.cn/archives/11964) `深挖`
    2026-10-15。接着上一篇的“正交最慢下降”框架读，检查 Adam 与 Muon 的推导条件和适用范围。
31. [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534) `前沿`
    Kimi K2 报告展示了 MuonClip / QK-Clip 在大规模训练中的用法。
32. [基于流式幂迭代的Muon实现：2. 加速](https://spaces.ac.cn/archives/11673) `深挖`
33. [基于流式幂迭代的Muon实现：3. 雕琢](https://spaces.ac.cn/archives/11697) `深挖`
34. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) `前沿`
    适合看 Muon、MoE、mHC 与 million-token attention 怎样进入同一套训练 recipe。
35. [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653) `前沿`
    Stable LatentMoE、Muon 和专家并行系统共同支撑 2.8T 参数训练。
36. [动量的新理解：逼近特征层面的梯度下降](https://spaces.ac.cn/archives/11875) `深挖`
    2026-08-23。用在线回归视角重新解释优化器中的动量。
37. [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320) `前沿`
    结构与 Muon 联合改变了该模型的最优学习率、batch size 和稳定性；把它作为“优化器不能脱离架构调参”的模型级案例，而非通用 recipe。
38. [从参数对称性到有效学习率](https://spaces.ac.cn/archives/11985) `深挖`
    2026-10-27。沿参数对称性理解有效学习率，再与下篇权重归一化 / 权重衰减的实验定义对读。
39. [Your LR Schedule May Not Be Principled: Effective Learning Rate Scheduling in Weight-Normalized Training](https://arxiv.org/abs/2610.40362) `前沿`
    2026-10-29。作者发现匹配有效学习率轨迹后，权重归一化与权重衰减的 loss 动态趋近；其 AIR 调度在 128B-token MoE 预训练中比等累计学习率的 cosine 低约 0.01 terminal train loss。结果依赖所测架构与调度约束。
40. [最佳学习率调度的变分估计](https://spaces.ac.cn/archives/12010) `深挖`
    2026-11-17。与 AIR 论文对读，检查变分估计的假设和所优化的学习率量。
41. [The Road Less Scheduled](https://arxiv.org/abs/2405.15682) `骨架`
    先看 Schedule-Free 方法如何用迭代平均代替预先指定训练终点的学习率曲线。
42. [让炼丹更科学一些（十一）：无调度学习率新思路](https://spaces.ac.cn/archives/12003) `深挖`
    2026-11-09。接在步长调度系列与 Schedule-Free 原论文后读，比较“不预设终点”和“终点 loss 最优”两个目标。
43. [Pretraining Data Scale Reverses the Muon-AdamW Fine-Tuning Gap](https://arxiv.org/abs/2611.03633) `前沿`
    2026-11-02。作者在所测数据预算与模型规模下观察到：Muon 的预训练 loss 优势不能保证微调后仍优于 AdamW；读 margin-to-spread 分析时区分实证趋势与简化模型中的证明。
44. [From Learning Rates to Rotational Schedules: Finite-Horizon Theory on the Sphere](https://arxiv.org/abs/2611.29579) `前沿`
    2026-11-22。接在有效学习率、权重归一化和 MuonH 后读：把学习率调度转成参数方向的旋转调度，区分球面上的收敛界与 Adam / Muon、AdamH / MuonH 的模型实验。作者报告 Hyperball 类优化器偏好线性衰减，而参数范数动态改变常规优化器的调度排序。
45. [Muon背后的优化理论：1. 全量、随机与动量](https://spaces.ac.cn/archives/12014) `深挖`
    2026-11-23。从全量梯度、随机梯度和动量的优化理论切入 Muon；与第 29-30、44 项对读，分别检查收敛假设、矩阵更新几何和有限训练时长的调度问题，不把不同设定下的结论合并成通用 recipe。

### 代码 / 系统

- [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP) `代码`
- [deepseek-ai/DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) `代码`
- [DeepSeek-V4 模型集合](https://huggingface.co/collections/deepseek-ai/deepseek-v4) `代码`
- [MoonshotAI/Kimi-K2](https://github.com/MoonshotAI/Kimi-K2) `代码`
- [MoonshotAI/Kimi-K3](https://github.com/MoonshotAI/Kimi-K3) `代码`
- [MoonshotAI/MoonEP](https://github.com/MoonshotAI/MoonEP) `代码`
- [Qwen3.8-Flash-Next 模型卡与权重](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) `代码`
- [nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP) `代码`
- [facebookresearch/schedule_free](https://github.com/facebookresearch/schedule_free) `代码`

### 这一节的阅读心法

把这一节分成四层：

1. **稀疏路由层**：MoE 为什么能更大但不必更贵？
2. **缩放规律层**：预算、数据、模型规模与 recipe 如何共同影响 loss？
3. **优化层**：Muon、QK-Clip、WD/LR schedule 为什么能让大规模训练更稳？
4. **系统层**：专家并行、负载均衡和通信内核怎样决定 MoE 能否落地？

Su 在第 1-3 层都有连续文章；Kimi K3、DeepSeek-V4、Qwen3.8-Next、DeepEP 和 MoonEP 补上模型与系统案例。把报告中的最优超参数视为特定模型与训练设置下的结果。

---

## 5. Tokenizer、随机分词、token-free 路线

这一支解决的问题是：**tokenizer 到底是工具，还是模型能力的一部分？**

### 推荐顺序

1. [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) `骨架`
2. [SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing](https://aclanthology.org/D18-2012/) `骨架`
3. [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://aclanthology.org/P18-1007/) `骨架`
4. [BPE-Dropout: Simple and Effective Subword Regularization](https://arxiv.org/abs/1910.13267) `骨架`
5. [BytePiece：更纯粹、更高压缩率的Tokenizer](https://spaces.ac.cn/archives/9752) `深挖`
6. [大词表语言模型在续写任务上的一个问题及对策](https://spaces.ac.cn/archives/9762) `深挖`
7. [随机分词浅探：从Viterbi Decoding到Viterbi Sampling](https://spaces.ac.cn/archives/9768) `深挖`
8. [随机分词再探：从Viterbi Sampling到完美采样算法](https://spaces.ac.cn/archives/9811) `深挖`
9. [ByT5: Towards a token-free future with pre-trained byte-to-byte models](https://arxiv.org/abs/2105.13626) `骨架`
10. [MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/abs/2305.07185) `骨架`
11. [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871) `前沿`

**从分词压缩率到语言建模。** 先读 11 月 28 日的 BytePiece 实现，再读 12 月 4 日的词边界校准和 12 月 7 日的低频截断分析。前者讨论如何从子串频率估计词边界，后者研究语料增大时应该保留多罕见的 n-gram。12 月 12 日的 Any-Gram 和 12 月 17 日引入高阶训练算法的 BytePiece 1.0.0 提出了一个可检验的问题。同一份文本换一种分词后，一元统计模型和带历史上下文的模型，每字节分别需要多少比特？[BytePiece 0.8.0](https://spaces.ac.cn/archives/12024) · [词边界校准](https://spaces.ac.cn/archives/12036) · [最优截断阈值](https://spaces.ac.cn/archives/12042) · [Any-Gram](https://spaces.ac.cn/archives/12048) · [BytePiece 1.0.0](https://spaces.ac.cn/archives/12052)

### 代码 / tokenizer / token-free 实现

- [google/sentencepiece](https://github.com/google/sentencepiece) `代码`
- [facebookresearch/blt](https://github.com/facebookresearch/blt) `代码`

### 这一节的阅读心法

这里最容易犯的错，是把 tokenizer 当成“只影响输入长度”的小问题。  
实际上这条线至少牵涉四件事：

1. 训练成本
2. 生成行为
3. 鲁棒性
4. 多语言与长尾泛化

Su 在“随机分词 / 大词表副作用 / BytePiece”上很有个人视角；  
站外论文则告诉你为什么 byte-level / patch-level 路线在 2025 后重新变得重要。

---

## 6. 预训练数据、目标函数、数据配比、continued pretraining / mid-training

这一支解决的问题是：**训练数据、语言模型目标函数和中继训练怎样共同决定模型能力？**

### 推荐顺序

1. [The Pile: An 800GB Dataset of Diverse Text for Language Modeling](https://arxiv.org/abs/2101.00027) `骨架`
2. [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) `骨架`
3. [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2305.10429) `骨架`
4. [OLMo: Accelerating the Science of Language Models](https://arxiv.org/abs/2402.00838) `骨架`
5. [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794) `前沿`
6. [Don't Stop Pretraining: Adapt Language Models to Domains and Tasks](https://arxiv.org/abs/2004.10964) `骨架`
7. [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560) `骨架`
8. [Orca 2: Teaching Small Language Models How to Reason](https://arxiv.org/abs/2311.11045) `骨架`
9. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) `前沿`
10. [Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing](https://arxiv.org/abs/2406.08464) `前沿`
11. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) `前沿`  
    对“thinking / non-thinking 一体化”以及蒸馏式构建小模型很关键。
12. [Phi-4 Technical Report](https://arxiv.org/abs/2412.08905) `前沿`  
    适合看“数据质量 + 合成数据 + curriculum”。
13. [除了交叉熵，LM Loss还有什么选择？](https://spaces.ac.cn/archives/11854) `深挖`
    2026-08-09。从分类损失出发，检查语言模型训练是否必须使用交叉熵，以及替代目标会改变什么。
14. [Beyond Data Schedule: Fast LLM Pretraining on Data Mixtures by Loss-Reweighting](https://arxiv.org/abs/2610.32141) `前沿`
    2026-10-23。在固定各领域数据曝光量时调整 loss 权重；作者在 1.5B、240B-token 的知识 / 数学 / 代码设置中报告相对直接混合的收益。与 DoReMi 对读，分清采样比例和梯度权重。
15. [K2-Horizon: A Frontier Fleet of Open Source Language Models](https://arxiv.org/abs/2611.21003) `前沿`
    2026-11-16。报告覆盖 0.9B 到 375B-A23B 的六个模型，并公布训练阶段 checkpoint、数据、日志和代码；重点检查共享 22T-token 预训练语料的规模对照及约 10T 合成 token 的数据流程。性能主张仍需按模型和 benchmark 核验。

### 代码 / 数据 / pipeline

- [allenai/OLMo](https://github.com/allenai/OLMo) `代码`
- [QwenLM/Qwen3](https://github.com/QwenLM/Qwen3) `代码`
- [IFM K2-Horizon 资料入口](https://ifm.ai/k2/) `代码`
- [IFM/TxT360-v2 数据卡](https://huggingface.co/datasets/IFM/TxT360-v2) `代码`
- [ifm-ai/xllm 预训练代码](https://github.com/ifm-ai/xllm) `代码`

### 这一节的阅读心法

Su 对数据工程没有像 RoPE 那样的完整系列；第 13 篇补的是目标函数机理。比较 DoReMi 与 loss 重加权时固定数据曝光量，比较 K2-Horizon 的开放程度时分别检查语料、处理流程、checkpoint 和训练代码。

---

## 7. Post-training：SFT、DPO、online preference、reasoning RL、OPD、SDPO

这一节把 preference optimization、reasoning RL、自蒸馏和 OPD 放在同一条演化线上。

### 7.1 先建立经典骨架

1. [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) `骨架`  
   InstructGPT，所有后续 post-training 的出发点。
2. [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) `骨架`
3. [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) `骨架`
4. [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691) `骨架`
5. [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734) `骨架`
6. [Human Alignment of Large Language Models through Online Preference Optimisation](https://arxiv.org/abs/2403.08635) `骨架`
7. [OPTune: Efficient Online Preference Tuning](https://arxiv.org/abs/2406.07657) `前沿`
8. [Online Preference Alignment for Language Models via Count-based Exploration](https://arxiv.org/abs/2501.12735) `前沿`

近期补读：[Finetuning with Sampling: SFT Learns Better Than You Think](https://arxiv.org/abs/2610.02140) `前沿`。2026-10-01。作者用 MCMC 采样把 off-policy 专家轨迹逐步移向待微调模型的分布，再做 SFT；与下文 OPD 对照时，分清训练样本来自哪里、监督目标是什么。泛化与遗忘优势是预印本报告的实验结果。

### 7.2 再进入 reasoning post-training

9. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) `骨架`
   重读其中的 GRPO；它是理解后续 reasoning RL 的算法入口。
10. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) `前沿`
   2025-01-22。reasoning post-training 的里程碑。
11. [DeepSeek-R1 官方仓库](https://github.com/deepseek-ai/DeepSeek-R1) `代码`
12. [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) `骨架`
    补齐大规模 reasoning RL 的可复现算法细节和工程 recipe。
13. [BytedTsinghua-SIA/DAPO](https://github.com/BytedTsinghua-SIA/DAPO) `代码`
14. [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653) `前沿`
    重点看 general、agentic、coding 三类 RL，以及 million-token agentic rollout 的系统约束。
15. [Reinforcement Learning via Self-Distillation (SDPO)](https://arxiv.org/abs/2601.20802) `前沿`
    2026-01-28。重点不是 preference，而是把 rich feedback 变成 dense signal。
16. [lasgroup/SDPO](https://github.com/lasgroup/SDPO) `代码`

### 7.3 再进入 OPD 主线

17. [A Survey of On-Policy Distillation for Large Language Models](https://arxiv.org/abs/2604.00626) `前沿`
    2026-04-01。适合先把 OPD 的设计空间、失败模式、与 KL-RL 的关系扫一遍。
18. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649) `骨架`
    OPD 的起点。
19. [Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation](https://arxiv.org/abs/2602.12125) `前沿`
    2026-02-12。G-OPD / ExOPD，把 OPD 放回 KL 约束 RL 框架里理解。
20. [RUCBM/G-OPD](https://github.com/RUCBM/G-OPD) `代码`
21. [Lightning OPD: Efficient Post-Training for Large Reasoning Models with Offline On-Policy Distillation](https://arxiv.org/abs/2604.13010) `前沿`
    2026-04-14。offline OPD + teacher consistency，是现在很值得重点读的一个点。
22. [Revisiting On-Policy Distillation: Empirical Failure Modes and Simple Fixes](https://arxiv.org/abs/2603.25562) `前沿`
23. [Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016) `前沿`
    先看 student / teacher 思考模式兼容性、能力增量与 token 级对齐机制，再读同组的续篇。
24. [thunlp/OPD](https://github.com/thunlp/OPD) `代码`
25. [hhh675597/revisiting_opd](https://github.com/hhh675597/revisiting_opd) `代码`
26. [On-Policy Distillation (OPD) — verl 文档](https://verl.readthedocs.io/en/latest/algo/opd.html) `代码`
27. [NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL) `代码`
28. [huggingface/trl Distillation Trainer](https://github.com/huggingface/trl/blob/main/docs/source/distillation_trainer.md) `代码`
29. [MAD-OPD: Breaking the Ceiling in On-Policy Distillation via Multi-Agent Debate](https://arxiv.org/abs/2605.01347) `前沿`
    2026-05-02。把 OPD 正式拉进了 **agentic tasks**。
30. [SimpleOPD: Simple Tokenizer-Agnostic On-Policy Distillation for Long-Context Reasoning](https://arxiv.org/abs/2608.14277) `前沿`
    2026-08-14。关注异构 tokenizer、长短上下文 teacher / student 和训练稳定性。
31. [Step-Level On-Policy Distillation: Interpolating Between On-Policy Distillation and Supervised Fine-Tuning](https://arxiv.org/abs/2608.16333) `前沿`
    2026-08-17。把监督粒度从 token 提升到 reasoning step，并在 reasoning 与 agent tasks 上评估。
32. [Rethinking On-Policy Distillation of Large Language Models II: One Training Example](https://arxiv.org/abs/2609.04172) `前沿`
    2026-09-03。单 query 的 student rollout 已覆盖作者完整数据实验中 71.5% 的访问状态；16 个语义不同的 query 达到 98.9%，并在其设置下匹配完整数据训练。与第 23 项对读，追问瓶颈是数据覆盖还是对齐速度。上述数字是预印本中的实验结果。
33. [Understanding Off- vs On-Policy Distillation: A Tale of Distinct Training Objectives](https://arxiv.org/abs/2609.38666) `前沿`
    2026-09-29。用多 teacher 的目标分布比较 forward / reverse KL：前者对应加权算术混合，后者对应归一化的加权几何聚合。先看文中的表格情形与界，再判断它能解释哪些长序列训练现象。
34. [RL Starts before RL: On Policy Distillation for Better Reinforcement Learning](https://arxiv.org/abs/2609.28145) `前沿`
    2026-09-23。把 OPD 当作 RL 初始化阶段来评估；作者在相同 RL 设置下发现，蒸馏后的初始准确率不足以预测最终 RL 表现，且其比较中 forward-KL OPD 在后续 RL 后反超 reverse-KL OPD。不要把这项实验推广为所有任务的目标函数选择规则。
35. [On-Policy Distillation Teaches New Skills but Not New Knowledge](https://arxiv.org/abs/2610.09639) `前沿`
    2026-10-07。在受控合成任务及事实问答、数学任务中，作者发现 reverse-KL OPD 更易转移组合技能，事实知识转移有限；改用 forward KL 后，事实转移改善。把结论限定在论文比较的模型和目标函数上。
36. [Demystifying On-Policy Distillation: Where Does the Teacher's Advantage Live?](https://arxiv.org/abs/2610.19145) `前沿`
    2026-10-13。用 student/teacher 分歧处的受控 token 替换定位 teacher correction 的价值；读实验时比较多次干预、随机选择与按概率质量或 KL 选择，而非只看整体准确率。
37. [Training-Free On-Policy Distillation](https://arxiv.org/abs/2610.22236) `前沿`
    2026-10-15。研究共享基座的 specialist 如何用 rollout 激活的二阶矩做逐层最小二乘融合，无须梯度更新；名称中的“on-policy”指采样分布，方法与上面的梯度式 OPD 要分开比较。
38. [Learning Dynamics of On-Policy Distillation](https://arxiv.org/abs/2611.08016) `前沿`
    2026-11-05。把 OPD 的反馈拆成 teacher 信号转为参数更新，以及更新影响后续 rollout 分布；作者报告局部 teacher 对齐有时会增加失败续写的概率。与 Marin 的 OPD/SFT 漂移案例对读，不把两种漂移指标混为一谈。
39. [Rethinking Reasoning Effort Training in Large Language Models: On-Policy Distillation or Reinforcement Learning?](https://arxiv.org/abs/2611.32131) `前沿`
    2026-11-24。比较长度惩罚 RL 与多 teacher OPD 对推理长度、不同 effort 档位和正确率的影响；论文发现单一策略的压缩与多档位分离需要区分训练信号。其 agentic 迁移结果提醒读者：训练中见过的状态上的档位分离，不能直接外推到新环境。
40. [Collect for Coverage, Replay with Evidence: Adaptive and Efficient On-Policy Distillation for Long-Horizon Agents](https://arxiv.org/abs/2611.34756) `前沿`
    2026-11-25。沿 long-horizon agent 的轨迹采集与前缀重放读：student 引导的 teacher 续写扩展历史覆盖，置信度门控过滤监督，事后执行证据决定重放哪些轮次。作者在 SWE-bench Verified 报告 59.5% 任务成功率，训练耗时和环境动作数分别比异步在线 OPD 少 45% 与 44%；比较时核对采集预算和 baseline。

<a name="frontier-post-training"></a>

### 7.4 前沿后训练怎样选题、给反馈、合并能力？

1. **先读完整训练配方。** MiniMax-M4 的 28 个领域专家从同一个 SFT 检查点出发，分别做领域 RL，再由专家给统一学生自己采样的轨迹打分，做多教师在线蒸馏。读第 6 节时画出谁生成轨迹、谁打分、谁更新权重。团队报告这部分 RL 和蒸馏的总算力相当于预训练的 21%。[MiniMax-M4 技术报告，12 月 7 日](https://arxiv.org/abs/2612.11484) · [Forge V2 训练系统，12 月 4 日](https://www.minimax.io/blog/forge-v2)
2. **再看学生反复做错的题怎样变成课程。** CASE 保留学生有机会解出的边界题，让教师针对反复出现的错误生成可验证的中间题，学生重新采样并用 GRPO 更新。Qwen3.5-9B 在代码、数学和金融域外评测上的平均 pass@1 比起始模型高 7.69 个百分点。要估计选题与出题各自的贡献，读论文里单独启用两者的消融实验。[Learning at and Beyond the Competence Boundary，12 月 4 日](https://arxiv.org/abs/2612.06757)
3. **看能否复用教师已经跑过的轨迹。** OPHD 让学生重放教师的 GRPO 轨迹，用稍晚的教师检查点逐 token 打分，并用重要性权重校正采样分布。Qwen3-8B 的多教师实验覆盖指令遵循、搜索问答和多轮工具调用。三个领域的平均准确率比 GRPO 高 3.2 个百分点，比多教师 OPD 高 2.0 个百分点。表 2 把教师训练也计入成本，报告两种蒸馏方法的相对步时分别为 GRPO 的 1.15 倍和 1.99 倍。[Off-Policy Hindsight Distillation，12 月 4 日](https://arxiv.org/abs/2612.08251)
4. **哪些交互能力能通过离线示范传给学生？** Apriel 把技术支持任务的监督微调模型、多轮 GRPO 教师以及学习教师轨迹的学生放在同一评测上。表 4 的内部技术支持得分依次为 74.7、80.9 和 78.7。只用离线示范的学生比普通 SFT 高 4.0 分，距交互训练的教师还差 2.2 分。[Apriel Agent Preview，12 月 15 日](https://arxiv.org/html/2612.25636v1)

**怎样读 SOTA 数字？** M4 报告表 2 给了一个可以核对的例子。FrontierCode-AA 2.0 上，M4 与 Kimi K3.1 Pro 分别是 33.0 和 25.5。到了 Terminal Bench 4.1，两者分别是 56.6 和 68.2。M4 使用最高推理档位，附录 B 逐项注明了评测来源和运行框架。引用成绩时带上这些条件，讨论蒸馏本身的收益时再回到方法消融。[技术报告表 2 与附录 B](https://arxiv.org/html/2612.11484v1)

### 7.5 Su 在这一支怎么读？

Su 在 post-training 上没有像 RoPE 那样的完整长系列。可以这样搭配：

1. 用上面的 paper 把 post-training 大框架搭起来。
2. 再用 Su 的 PEFT / 训练细节文章补“局部机理”：
   - [梯度视角下的LoRA：简介、分析、猜测及推广](https://spaces.ac.cn/archives/9590)
   - [配置不同的学习率，LoRA还能再涨一点？](https://spaces.ac.cn/archives/10001)
   - [对齐全量微调！这是我看过最精彩的LoRA改进（一）](https://spaces.ac.cn/archives/10226)
   - [对齐全量微调！这是我看过最精彩的LoRA改进（二）](https://spaces.ac.cn/archives/10266)

### 这一节真正该想明白的事

1. DPO / ORPO / SimPO 解决的是哪一层问题？
2. online preference optimization 比 offline 方法多解决了什么？
3. RLVR / reasoning RL 和 preference optimization 的关系是什么？
4. OPD / SDPO 为什么会在 2026 变得这么重要？
5. token-level、step-level、offline 和 online OPD 各自改变了哪一种监督信号？数据覆盖、目标分布与后续 RL 收益能否分开测量？
6. OPD 的收益来自新知识、组合技能还是少数关键 teacher correction？模型融合与梯度式蒸馏的成本怎样比较？
7. teacher 对齐怎样改变下一轮 rollout 的样本分布？相同任务进度下的行为漂移如何测量？
8. 控制 reasoning effort 是压短同一策略，还是训练可分离的档位？长轨迹的覆盖、teacher 可靠性和重放选择怎样分别验证？

回答这些问题后，你应该能区分 post-training 的算法目标、监督信号和 benchmark 结果。

---

## 8. Agentic training、coding agents、agent benchmark、agent training framework

这一支解决的问题是：**模型不只是会答题，而是会在环境里行动、调工具、读仓库、修 bug。**

### 推荐顺序

1. [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534) `前沿`  
   2025-07-28。它是 open agentic LLM 里非常重要的一份报告。
2. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) `前沿`
3. [Qwen3-Coder-Next Technical Report](https://arxiv.org/abs/2603.00729) `前沿`  
   2026-02-28。它明确把“coding agents + executable environments + RL/mid-training”放到中心位置。
4. [Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276) `前沿`  
   2026-02-02。把多模态 agentic intelligence 推得更完整。
5. [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](https://arxiv.org/abs/2508.03680) `前沿`  
   偏 framework / system，但很适合从“训练 agent”角度读。
6. [MAD-OPD: Breaking the Ceiling in On-Policy Distillation via Multi-Agent Debate](https://arxiv.org/abs/2605.01347) `前沿`  
   和 Agent Lightning 对读，理解 OPD / self-distillation / multi-agent orchestration 怎样进入 agent training。
7. [Qwen-AgentWorld: Language World Models for General Agents](https://arxiv.org/abs/2606.24597) `前沿`
   2026-06-24。把 MCP、Search、Terminal、SWE、Android、Web、OS 七类环境统一为 next-state prediction，并用 CPT、SFT、RL 三阶段训练。
8. [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653) `前沿`
   2026-07-27。重点读 long-horizon coding、agentic knowledge work、million-token rollout 和 sandbox state 管理。
9. [Qwen3.8 官方仓库与模型卡](https://github.com/QwenLM/Qwen3.8) `代码`
   2026-08。用 Qwen3.8 开放模型检查 long-horizon agent execution、`reasoning_effort` 和 `preserve_thinking` 的产品化接口。
10. [AutoCompact: Learning When to Compact Context in Long-Horizon Coding Agents](https://arxiv.org/abs/2610.02163) `前沿`
    2026-10-01。把何时压缩上下文、保留哪些工作状态、压缩后如何继续作为 agent policy 的一部分训练。作者在 SWE-bench Verified 和 SWE-PolyBench Verified 上报告相对基线分别提高 9.2 和 5.0 个百分点；读实验时区分 256K 无溢出与 16K 触发回退压缩两种设置。
11. [Teaching Agents to Code Reliably](https://arxiv.org/abs/2610.03984) `前沿`
    2026-10-02。将位置探索、编辑多样性和独立验证作为可训练行为；作者在留出的 270 道题上报告 RL 后 pass@1 从 SFT 后的 35.2% 升至 43.0%。对照其自写测试的误报分析和评测预算。
12. [Building AI Research Teams for Autonomous Discovery of Linear Attention Architectures](https://arxiv.org/abs/2610.28887) `前沿`
    2026-10-20。把多智能体研究从工具调用推进到实验选择：不同背景、私有研究历史和自适应实验配额分别做了消融。1.3B 线性注意力结果是作者报告的搜索案例，尚不能证明该组织方式对其他研究任务同样有效。
13. [SWE-Trail: History-Guided Trajectory Collection for Coding Agent Training](https://arxiv.org/abs/2611.02074) `前沿`
    2026-11-01。用旧轨迹指导下一次从何处分叉采集，让 agent 仍只看到普通上下文；作者在 124B student 上报告 SWE-bench Multilingual / Pro 相对独立采样分别提高 2.33 / 1.60 个百分点。检查采集预算与训练数据是否匹配。
14. [Where Should LLM Agents Adapt at Test Time? In Context, in Weights, or Both](https://arxiv.org/abs/2611.19700) `前沿`
    2026-11-15。在四类环境的 109 个任务上比较上下文记忆、GRPO 与 SDPO；最佳单独上下文策略的平均成功率为 49.4%，加入 GRPO 后为 51.6%，均来自作者的同一在线协议。重点看复用经验时是否跳过当前任务的检查。
15. [How Much Do Coding Agents Over-Edit, and Why? An Empirical Study of Unneeded Edits in Repository-Level Agent Patches](https://arxiv.org/abs/2611.34875) `前沿`
    2026-11-25。用逐块撤销和重跑测试区分补丁大小与代码必要性：作者分析 7,660 条已解决任务的 agent 轨迹，并与开发者补丁用同一方法比较。SWE-bench Verified 中 agent 的额外改动多数是测试和文档，代码块约 11% 被判为不必要；这种判定仍取决于测试能覆盖哪些行为。

<a name="agentic-training"></a>

### 多轮工具使用怎样进入训练？

一次工具调用会改变下一轮能看到的内容。沿着下面这些实验，分别看训练样本怎样生成、哪些步骤接受监督，以及最终的任务成功由谁判定。

| 要回答的问题 | 训练与评测怎样做 | 优先读的原文 |
|---|---|---|
| 怎样把真实仓库变成训练题？ | ProgramGen 用仓库测试检验从规格开始的实现，也让智能体查询参考程序后重建其行为。用 2,585 条教师轨迹对 Qwen3.8-27B 做 SFT 后，ProgramBench 平均测试通过率从 48.0% 到 61.0%。一项任务可以只通过部分测试。 | [ProgramGen，12 月 2 日](https://arxiv.org/abs/2612.03336) |
| 浏览器任务只核对答案会漏掉什么？ | WebRelay 同时检查页面证据、操作过程和交付物。在 100 道人工核查的 LH-LiveWeb 任务上，用 733 条验证过的轨迹微调后，Qwen3.5-27B 的严格成功率从 14.7% 到 57.3%。七个前沿系统仅按答案评分时，成功率会高出 18–33 个百分点。 | [WebRelay，12 月 1 日](https://arxiv.org/abs/2612.02298) |
| 在本地搜索环境里训练，换到真实搜索还有效吗？ | DR Tulu 2 从文档构造题目、搜索库和验证器，4B 策略在其中反复检索并接受终局奖励。论文报告它在所测十项基准中的九项领先参评的开放深度研究智能体。单条轨迹等待搜索的时间缩短 233 倍，端到端训练还包括生成和更新。 | [DR Tulu 2，12 月 1 日](https://arxiv.org/abs/2612.02821) · [代码与环境](https://github.com/allenai/dr-tulu2) |
| 怎样让较早的动作也获得监督？ | OSCP 从当前策略成功的轨迹中提取后续状态变化，让模型在中途预测这些变化的顺序，与原有 RL 目标一起训练。用同一 Qwen2.5-7B-Instruct，对比 GRPO，作者报告 ALFWorld 和 WebShop 成功率分别提高 9.5 和 5.8 个百分点。 | [OSCP，12 月 8 日](https://arxiv.org/abs/2612.13675) |
| 策略变强后，怎样调整训练题？ | ArtRL 让外部智能体参考执行轨迹改写任务，另一智能体在看不到参考解的条件下编写验证器。用同一 Qwen3.5-9B，Terminal-Bench 2.1 的成功率从起点的 22.2% 到固定任务 RL 的 31.0%，改为动态任务后达 40.2%。论文测试的是学习者能否从新课程获益。 | [ArtRL，12 月 14 日](https://arxiv.org/abs/2612.21970) |
| 共享一项奖励，多个智能体怎样学会协作？ | Hydra 让共享权重的搜索智能体通过留言板交换证据，由一个成员提交答案，全队共享奖励。训练最多使用 4 个成员，再用同一检查点评测 8 和 16 个成员。读图 2 时分别沿训练进度和团队大小比较，并记下每题成本。 | [Perplexity Hydra，12 月 16 日](https://r2cdn.perplexity.ai/research/perplexity-hydra-1.pdf) |

### 代码 / agent 工具 / benchmark

- [MoonshotAI/Kimi-K2](https://github.com/MoonshotAI/Kimi-K2) `代码`
- [MoonshotAI/Kimi-K3](https://github.com/MoonshotAI/Kimi-K3) `代码`
- [MoonshotAI/kimi-code](https://github.com/MoonshotAI/kimi-code) `代码`
- [QwenLM/Qwen3-Coder](https://github.com/QwenLM/Qwen3-Coder) `代码`
- [QwenLM/qwen-code](https://github.com/QwenLM/qwen-code) `代码`
- [QwenLM/Qwen-AgentWorld](https://github.com/QwenLM/Qwen-AgentWorld) `代码`
- [microsoft/agent-lightning](https://github.com/microsoft/agent-lightning) `代码`
- [ifm-ai/RL360](https://github.com/ifm-ai/RL360) `代码`
- [deepseek-ai/deepseek-harness](https://github.com/deepseek-ai/deepseek-harness) `代码`
  目前是 developer preview，适合读 harness 的插件架构，不适合当稳定 API 依赖。
- [tau2-bench 官方仓库](https://github.com/sierra-research/tau2-bench) `代码`
- [SWE-bench 网站与评测入口](https://swebench.lol/) `代码`
- [SWE-bench 网站仓库](https://github.com/SWE-bench/swe-bench.github.io) `代码`

### 这一节的阅读心法

把 agentic training 拆成四层：

1. **模型能力层**：code / tool use / long context / reasoning
2. **环境反馈层**：执行结果、测试结果、runtime error、judge feedback
3. **训练算法层**：RL、OPD、SDPO、multi-agent debate、trajectory decomposition、上下文压缩与验证策略
4. **harness 与评测层**：tool protocol、state persistence、sandbox、benchmark 和可复现执行

第 7 节解释优化信号，这一节解释信号从哪里来、如何通过环境和 harness 进入轨迹。Qwen-AgentWorld 还增加了一条新路线：训练语言 world model 来模拟环境，再用模拟轨迹扩展 agent RL。AI 研究团队论文讨论的是研究过程的组织与实验预算，不能直接当作模型训练算法。

---

<a name="rsi"></a>

## 9. 递归自我改进（Recursive Self-Improvement，RSI）

读 RSI 论文时，先画出第 *t* 代怎样产生第 *t+1* 代，再标出下一代实际继承了什么。第 7 节的学生可以继承更新过的权重，第 8 节的智能体可以继承工具或执行程序。要检验更强的主张——改进系统自身的能力也随代数上升——还需要让各代改进器从相同起点出发，在相同预算下产生后继系统。

| 从哪篇读起 | 每一代继承什么 | 怎样看证据 |
|---|---|---|
| [Self-Taught Optimizer（STOP），2023](https://arxiv.org/abs/2310.02304) `骨架` | GPT-4 权重固定。一个调用模型来改进程序的搜索程序，把自己也当作待改进的输入。 | 比较原版和改写版分别去优化其他程序时的下游得分。这个设计让“改进器的质量”有了可以测量的对象。 |
| [Darwin Gödel Machine，2025](https://arxiv.org/abs/2505.22954) `骨架` | 系统改写编码智能体的工具和执行代码，把候选版本存入档案，再从其中选父代继续修改。 | 作者报告 SWE-bench 从 20% 到 50%。读分支谱系和消融，追踪哪些改动被后代复用，并记录用于选择候选的评测预算。 |
| [Beyond Self-Consistency，11 月 23 日](https://arxiv.org/abs/2611.30965) `前沿` | 同一道题的上次解答可作为下次推理的上下文，连续修订的结果也可蒸馏进模型权重。 | 单独看本题多轮修订的收益，再看更新权重后新题第一次作答的表现。两项比较都要记录生成预算。 |
| [Preserving Task Principles in Recursive Self-Play，12 月 9 日](https://arxiv.org/abs/2612.14114) `前沿` | 出题者生成任务，经验证且当前求解器能解出的样本进入动态参考集。下一轮用参考集约束权重更新。 | Qwen 在 API-Bank 上比 Skill Self-Play 高 4.61 个百分点。对照 BFCL 的调用协议遵循率，检查模型在学新任务时是否保留已有行为。 |
| [Improving the Improver，12 月 8 日](https://arxiv.org/abs/2612.14010) `前沿` | 固定基础模型，将改写搜索智能体的创建者和执行搜索的智能体分开。创建者和执行程序都可以演化。 | 在三个搜索基准、三个基础模型上，作者逐代复测创建者。部分后代能胜过初代，但增益随代数波动。只看首尾两代会遗漏这个现象。 |
| [NavRSI，12 月 16 日](https://arxiv.org/abs/2612.25663) `前沿` | 权重固定，系统保留不同成本与效果组合下的候选执行程序，并将历次修改的经验用于下一轮搜索。 | 作者在四个基准、五个基础模型上匹配优化阶段的 token 预算。读 Pareto 前沿时挑两个候选，比较提高任务得分分别要多用多少 token 和工具调用。 |

**最后用两个尺度校准结论。** Mini-Frontier-Lab 让智能体完成预训练、SFT、RL 等模型研发任务。29 项任务中，八个参评模型里表现最好的模型单次达到专家门槛的比例为 3.4%。它给出研发能力的起点。另一项汇总研究考察可验证数学和编程任务上的权重更新，收集了 55 项研究、720 组结果。报告三轮结果的实验里，平均边际增益逐轮缩小，同算力对照仍少。设计自己的评测时，可以从前者选研发任务，从后者选逐代对照方法。[Mini-Frontier-Lab，12 月 10 日](https://arxiv.org/abs/2612.17333) · [RSI 元分析，12 月 9 日](https://arxiv.org/abs/2612.14864)

---

## 我会怎么安排实际阅读顺序

如果是我自己从零开始补这条线，我会按下面顺序读：

1. **主干与位置编码**  
   `AIAYN -> Su 位置编码总览 -> T1/T2 -> RoFormer -> T10`
2. **长上下文**  
   `T7 -> T9 -> T12 -> T16 -> YaRN -> LongRoPE -> DeepSeek-V4 -> Kimi K3 -> DeepSeek-V4.1-Flash -> hybrid 解码加速 -> AugTree（训练系统）`
3. **效率与结构改造**  
   `GQA -> MHA/MQA/GQA/MLA -> DeepSeek-V2 -> T20/T21 -> 线性注意力简史 -> Kimi Linear -> GDN2 / Su 稳定性 -> TTT / Su 平均之路 -> Attention Residuals -> DeepSeek-V4 -> Kimi K3 -> Softmax线性化 -> Qwen3.8-Next -> DeepSeek-V4.1-Flash -> Continuum Attention / Su 连续化`
4. **MoE + pretraining + 优化器**  
   `Switch -> GLaM -> Mixtral -> MoE环游记1-9 -> Scaling Laws -> Chinchilla -> Su Scaling Law -> DeepSeek LLM -> AdaGrad -> Shampoo -> SOAP -> Muon续集 -> QK-Clip -> Su 炼丹8-11 -> Su 慢即是快1-2 -> 有效学习率 / AIR -> Schedule-Free -> Qwen3.8-Next`
5. **Tokenizer**  
   `BPE -> SentencePiece -> Subword Reg -> BytePiece -> 随机分词 -> BLT`
6. **数据与 mid-training**  
   `The Pile -> Dedup -> DoReMi -> OLMo -> DataComp-LM -> Don’t Stop Pretraining -> 损失重加权 -> Self-Instruct -> DeepSeekMath -> Magpie -> K2-Horizon 开放资料 -> Su LM Loss`
7. **post-training 核心**  
   `InstructGPT -> Constitutional AI -> DPO -> ORPO -> SimPO -> Online Preference Optimisation -> Finetuning with Sampling`
8. **reasoning / RLVR / OPD / SDPO**  
   `DeepSeekMath / GRPO -> DeepSeek-R1 -> DAPO -> SDPO -> OPD origin -> G-OPD -> Lightning OPD -> Rethinking OPD I/II -> MAD-OPD -> SimpleOPD / Step-Level OPD -> off/on-policy 目标 -> OPD→RL -> OPD 技能/知识、teacher correction 与学习动力学 -> MiniMax-M4 -> CASE / OPHD`
9. **agentic training**  
   `Kimi K2 -> Qwen3-Coder-Next -> Kimi K2.5 -> Agent Lightning -> Qwen-AgentWorld -> Kimi K3 -> Qwen3.8 -> AutoCompact -> coding agent 验证训练 -> SWE-Trail -> agent 经验适应 -> benchmark / harness -> ProgramGen / WebRelay -> DR Tulu 2 / OSCP`
10. **递归自我改进**
    `STOP -> Darwin Gödel Machine -> 递归自博弈 -> Improving the Improver -> Mini-Frontier-Lab`

---

## 如果你时间很少，只读这些

如果你只能抽时间读一个“最小但不失真”的版本，我建议：

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. [Transformer升级之路：2、博采众长的旋转式位置编码](https://spaces.ac.cn/archives/8265)
3. [Transformer升级之路：10、RoPE是一种β进制编码](https://spaces.ac.cn/archives/9675)
4. [缓存与效果的极限拉扯：从MHA、MQA、GQA到MLA](https://spaces.ac.cn/archives/10091)
5. [DeepSeek-V2](https://arxiv.org/abs/2405.04434)
6. [Transformer升级之路：20、MLA好在哪里?（上）](https://spaces.ac.cn/archives/10907)
7. [MoE环游记：1、从几何意义出发](https://spaces.ac.cn/archives/10699)
8. [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
9. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
10. [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
11. [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
12. [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
13. [Reinforcement Learning via Self-Distillation (SDPO)](https://arxiv.org/abs/2601.20802)
14. [Lightning OPD](https://arxiv.org/abs/2604.13010)
15. [Qwen3-Coder-Next Technical Report](https://arxiv.org/abs/2603.00729)
16. [DeepSeek-V4](https://arxiv.org/abs/2606.19348)
17. [Kimi K3](https://arxiv.org/abs/2607.24653)
18. [Qwen3.8-Next 架构报告](https://arxiv.org/abs/2608.30320)
19. [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969)
20. [Qwen-AgentWorld](https://arxiv.org/abs/2606.24597)
21. [MiniMax-M4，第 6 节后训练](https://arxiv.org/html/2612.11484v1)
22. [DR Tulu 2](https://arxiv.org/abs/2612.02821)
23. [Improving the Improver](https://arxiv.org/abs/2612.14010)

---

## 2026-12-18 更新记录

第 7 节把 MiniMax-M4 的领域 RL 与蒸馏配方接到 CASE、OPHD 和 Apriel 的对照实验。第 8 节从仓库测试和网页证据读到 ArtRL 的动态课程、Hydra 的团队奖励。新增的第 9 节比较模型权重与执行程序的跨代改进，并用逐代评测和成本对照检验收益。第 3、5 节补入了苏剑林的 GDN2 续篇和 BytePiece 1.0.0。

下面两份 Marin 实验记录可和第 7、8 节对读。

- **SFT 数据消融。** Mochi 的桥接实验逐步改变数据配方。在 17 项聊天评测上，只换用过滤后的 Harrier 回放数据时均分变化为 0.0 个百分点。接着去掉 `science_v2/vendor` 时，科学题均分下降 9.1 个百分点，GPQA Diamond 下降 23.3 个百分点。每个配方各训练一次，小样本评测使单项波动较大。[12 月 13 日实验对照](https://github.com/marin-community/marin/issues/13158#issuecomment-7679808458)
- **何时应该调用工具？** 在声明了工具、直接作答即可完成的提示上，Mochi SFT 在每种模式各 400 条回复中，思考模式有 11.8% 调用工具，非思考模式有 24.5%。把这个探针和确实需要调用工具的任务一起读，才能看出降低误调用是否牺牲了必要调用的召回率。[12 月 2 日工具调用评测](https://github.com/marin-community/marin/issues/12780)

---

## 2026-11-27 更新记录

外部选读新增 Su 的 Muon 优化理论首篇，并以旋转调度论文连接有效学习率与 MuonH 实验；Stable GDN2 论文接在 GDN2 和 Su 的稳定性分析之后。Post-training 补入 reasoning effort 的 OPD/RL 对照及 long-horizon agent 的 CARE-OPD；coding agent 部分补入逐块检验补丁必要性的研究。新论文均为预印本，文中结果按作者报告表述。

## 2026-11-27：Marin 研发案例续篇

本次截点最新标记为 standup 的记录是[11 月 9 日周会 #11597](https://github.com/marin-community/marin/issues/11597)；较新的结果来自后续 issue 与合并 PR。按[八周案例本](./MARIN_LLM_TRAINING_STUDY_PLAN.md)先写预测，再按各自的控制组、评测协议和结果更正判断。

| 对应主题 | 新证据 | 阅读时的边界 |
|---|---|---|
| 权重归一化与 MuonC（第 4 节） | [Belay 优化器对照 #11785](https://github.com/marin-community/marin/issues/11785)在调好衰减和调度的 MuonC 基线前，权重归一化方案没有稳定领先：d512 八分钟 speedrun 的 nonsi + schedule 相对 MuonC，9 个留出 seed 的 Paloma macro loss 差为 +0.0007（95% 区间 −0.0033 至 +0.0046；越低越好）。 | 这组差异在预设的 0.005 平局带内；其他 ladder 宽度的对照重复次数较少，不能把 d512 的平局直接外推到所有宽度。 |
| 长上下文训练与模型交接（第 2、4 节） | [Hero 262K 结果 #8435](https://github.com/marin-community/marin/issues/8435#issuecomment-6748198431)选择 log-floor-65536²：相对 global 1.84，262K clean macro loss 为 1.6434 对 1.6433，teacher-forced MRCR NLL 为 0.0223 对 0.0252。[导出 schema 3 #11128](https://github.com/marin-community/marin/pull/11128)和[Megatron 支持 #11129](https://github.com/marin-community/marin/pull/11129)把缩放规则接到下游。 | 两种配方各只有一次训练；文档抽样置信区间没有覆盖训练 seed。NLL 改善不能直接推出生成式检索成功。 |
| 编译缓存与墙钟成本（第 4 节） | [Snowball SFT 双速审计 #11909](https://github.com/marin-community/marin/issues/11909)在 64 张 H100 上观察到 44–55 秒与 120–128 秒两种 step 速度：6 个慢运行都在任务内编译，20 个有阶段日志的快运行都加载缓存可执行文件。[autotune 目录对照 #11793](https://github.com/marin-community/marin/issues/11793)中，默认逐进程目录编译出 24 种可执行文件并卡在第一步；统一目录编译出一种可执行文件并完成 3 步。 | 双速审计是相关性证据；目录对照每组只有一次运行，节点集合也不同。它缩小排查范围，仍未完全隔离原始慢速和卡顿的原因。 |
| 评测与服务协议（第 8 节） | [2026-10-16 评测政策 #10197](https://github.com/marin-community/marin/issues/10197)区分可计分的模型失败和基础设施缺失。[Base-model 格式研究 #10935](https://github.com/marin-community/marin/issues/10935)只增加回合结束 token，Qwen3.5 base 的 SWE-bench Verified 从 0.05 到 0.55。 | 权重未变，但可核验题数从 20 到 40；不能把分数差当作训练收益。[TruthfulQA 选项打乱 #12069](https://github.com/marin-community/marin/pull/12069)在截点仍未合并，也未重跑模型分数。 |
| SFT 数据筛选（第 7、8 节） | [Mochi 弱点分析 #11723](https://github.com/marin-community/marin/issues/11723)在配对的约束探针上看到 thinking-off 98/120、thinking-on 116/120；在缺失工具参数探针上分别有 57/60 误调用和 59/59 正确不调用。合成多 needle 数据的一小时 Snowball 续训未改善完整 MRCR-65K，因此暂不进入 Mochi mix。 | 探针说明行为差异；一次短 Snowball 续训不能证明这类数据在 Mochi 或其他训练长度下无效。 |
| SFT→RL 评测变化（第 7、8 节） | [Mochi / Snowball long-loop 对照 #12201](https://github.com/marin-community/marin/issues/12201)记录各自封存的 Micro210 结果：Mochi `.123` 从 SFT 到 RL 的 pooled score 为 59.74%→52.91%（−6.82 个百分点）；Snowball round 1 为 40.23%→45.26%（+5.03 个百分点）。 | Micro210 汇总异质的部分分奖励，不是 pass@1；两组使用不同底座、训练 recipe、评测政策与 judge。Mochi 的 holdout 评测均未达到 180/200 选点门槛，最终 step 是 fallback；不能据此判断 RL 对两种模型的相对因果作用。 |
| 循环抑制的正确率护栏（第 8 节） | [Mochi 在线 FTPO 试验 #12240](https://github.com/marin-community/marin/issues/12240)在同一 128 题、16K-token pilot 上，S2 从起点到第 3 步的精确尾部循环指标（循环数/上界）由 6 增至 11，满分题数由 75 降至 66；预设的正确率护栏触发后停止训练。 | 这是配对 pilot 的停止结果，不能推断更长训练的效果；只覆盖固定题集、精确尾部循环检测器和这次预算。 |

---

## 2026-11-18 更新记录

外部选读补上 Su 的参数对称性、Attention/TTT、无调度学习率和变分调度四篇文章，配套 TTT、Schedule-Free、有效学习率 / AIR 原论文。另加入 hybrid 模型长上下文解码、Muon 与 AdamW 微调对照、固定数据曝光量下的 loss 重加权、K2-Horizon 的开放训练资料，以及 OPD 动力学和 coding agent 轨迹采集 / 在线适应论文。这些是主题内的进阶读物；上面的最小阅读清单继续作为入门骨架。

## 2026-11-18：Marin 研发案例续篇

以下三组对照把“训练更快”“行为更稳”和“评测更高”拆开检验。读正文和最终评论时，记录进度匹配方式、评测分母以及训练和评测的重复次数。

| 对应主题 | 新证据 | 阅读时的边界 |
|---|---|---|
| OPD 与行为漂移（第 7 节） | [Snowball OPD/SFT 对照 #11207](https://github.com/marin-community/marin/issues/11207)在数学任务达到同样的目标进度（reverse progress 0.8）时，OPD 在 chat / thinking 探针上的行为漂移约为 SFT 的 2.3 倍，三个 seed 方向一致；OPD 用更少的 step 学会目标任务。 | 漂移是基于原模型回答的 KL，不等于能力丧失；代码加数学的联合训练干扰太小，未能检验 OPD 是否更少干扰。结论限于一个基座、共同学习率和所测任务。 |
| SFT 优化器与评测分歧（第 4、8 节） | [Snowball Muon-H / Adam 对照 #11537](https://github.com/marin-community/marin/issues/11537)从同一预训练基座各训练 150 步：BFCL ×5 为 Muon-H 30.24%、Adam 24.55–24.72%；完整 Micro210 的 native equal-20 为 Muon-H 37.68%、Adam 41.92%。 | 每组只有一次训练和一次 Micro210 评测；BFCL 中一个 Adam 结果未知，区间是缺失结果界，不是置信区间。两套评测不能单独决定 Mochi 的 SFT 优化器。 |
| RL rollout 数与评测重复（第 7、8 节） | [Snowball 每 prompt 4 / 8 条 rollout 对照 #11594](https://github.com/marin-community/marin/issues/11594)两组各完成 10 次 RL 更新、每次消耗 512 条轨迹；Micro210 两次评测的平均 native score mass 分别为 181.40 / 185.18，区域 parent 为 175.75。 | GPU / engine 数和 prompt 数也不同；同一 4-rollout 模型的两次评测相差 9.36 个分数当量，高于组间均值差 3.78，尚不能选出更优组数。 |

---

## 2026-10-25 更新记录

外部选读补充 Su 10 月的 GDN2 稳定性、Adam/Muon 和连续化注意力文章，并与 GDN2、Continuum Attention 原论文对读。OPD 新材料分别检查技能与事实知识的转移、teacher correction、共享基座模型的无梯度融合；agent 部分增加 coding 验证训练与研究团队的实验分配。近期论文的规模和 benchmark 结论仍以作者报告为准。

## 2026-10-24：Marin 研发案例续篇

以下三项各自有对照或轨迹记录，适合把第 4、6、8 节的论文主张换成可检验的问题。它们来自不同实验，不能合并成一条训练 recipe。

| 对应主题 | 新证据 | 阅读时的边界 |
|---|---|---|
| 数据顺序与训练损失（第 6 节） | [序列级 shuffle #10412](https://github.com/marin-community/marin/issues/10412)在 S7 d512、batch 1024、1346 步的单 seed 对照中，只更换训练 cache；Paloma macro loss 从 2.9322 降到 2.9187，128 步间隔的 train-loss 自相关从 0.226 降到 0.026。 | 长文档连续切片在原 block shuffle 中造成周期性；第二个 seed 与 batch-256 对照尚未报告，不能据此确定大规模训练收益。 |
| 稀疏训练的成本门槛（第 4 节） | [Belay tied-drafter 实验 #10654](https://github.com/marin-community/marin/issues/10654)让四专家 drafter 从同一 checkpoint 提议更新，再用八专家完整模型评估。16,384 步的 12/12 终点通过“loss 比起点低”的检查；与原生训练比较，原生 12,288 步在 12/12 配对中以更低成本达到更低 loss。 | 接受提议只证明优于起点，不证明等成本优势；12 组比较来自 3 个 seed 各复用 4 个数据窗口，成本是同步 update 执行与最低限度检查，不是生产墙钟总成本。 |
| Agent 评测协议（第 8 节） | [Snowball v0/v0.1 对照 #10338](https://github.com/marin-community/marin/issues/10338)在同一 harness 与任务集上，v0.1 的 Terminal-Bench Lite 完成率为 23/99（v0 为 20/99），但 49 次触及 1800 秒上限（v0 为 8 次）；SWE-bench random-100 的解题数为 26/100（v0 为 33/100），v0.1 有 59/100 次触及 32,768-token 上限。 | v0.1 每题步骤中位数从 14 升至 26；限时完成题上的较高表现不能替代全题成功率，且尚未分离底座合并与 RL 对轨迹长度的影响。 |

---

## 2026-10-03 更新记录

外部选读清单补上 Su 的 Shampoo/Muon 新文及 Shampoo、SOAP 基础材料；加入长上下文 RL replay 系统、SFT 采样、OPD 目标与 RL 初始化、coding agent 上下文压缩的论文。它们是进阶补读，保留上面的最小阅读清单作为入门骨架。Marin 案例的资料截点仍为 2026-10-01。

---

## 2026-10-01：Marin 研发案例续篇

9 月 21 日的 [standup #9324](https://github.com/marin-community/marin/issues/9324) 仍是本次截点的最新周会索引；下面的更新来自之后的实验 issue、生产交接和已合并 PR。按[八周案例本](./MARIN_LLM_TRAINING_STUDY_PLAN.md)练习时，先读实验目标，再读结果与后续评论，保留当时尚未解决的问题。

| 对应主题 | 新证据 | 面试时应说清的边界 |
|---|---|---|
| Scaling law、MoE（第 4 节） | [Marin Belay #9451](https://github.com/marin-community/marin/issues/9451) 用 8×H100、8 分钟训练 step 时间（不计编译和评测）筛选 d512，再检查 d768–d1280 和 1e24 FLOP 外推。 | 固定时间下的优势可能来自更多训练 token；d512 步数不同、拟合渐近值固定，hero 规模训练与推理吞吐不在 v1 门槛内。 |
| 长上下文、MoE 系统（第 2、4 节） | [hero 4K/8K/16K 诊断 #9615](https://github.com/marin-community/marin/issues/9615) 固定每步 4.19M token：8K/16K 相对 4K 的 tokens/s 分别低 1.6%/3.1%，专家丢弃比例升至 4.5×/16×。 | QK 系数也随长度变化；每组只有单机架、3 seed、100 步。16K 生产切换与长上下文能力尚未由此证明。 |
| 生产运行可靠性（跨章节） | [原生 SM100 FA4 交接 PR #9378](https://github.com/marin-community/marin/pull/9378) 与 [hero 交接记录 #8506](https://github.com/marin-community/marin/issues/8506)：200 步 11 机架重叠验收后，tokens/s 从 2.83M 到 3.14M。 | 后续 checkpoint 遇到存储配额和保存停滞；加速、loss 连续性与长期恢复能力是不同门槛。 |
| 评测协议与长文本任务（第 2、7、8 节） | [9 月 24 日 Eval Policy #9409](https://github.com/marin-community/marin/issues/9409)、[已合并的 verified-cohort 门禁 #9461](https://github.com/marin-community/marin/pull/9461)、[GraphWalks #9562](https://github.com/marin-community/marin/issues/9562)。GraphWalks 在相同 750 题上把输出预算加倍，Grug F1 从 0.073689 到 0.144746。 | 原始全量分母为 920，复跑为 750；不能直接比两个总分。新运行仍有 636/750 个输出触及长度上限并解析失败。[9 月 29 日政策 #9566](https://github.com/marin-community/marin/issues/9566)仍是草案。 |
| SFT 的能力转移（第 7、8 节） | [MRCR 诊断 #9519](https://github.com/marin-community/marin/issues/9519)发现 SFT 后干扰项中的 teacher-forced needle recovery 下降 9.57 个百分点；[agentic SFT #9582](https://github.com/marin-community/marin/issues/9582)在 68 道 OT-TB-Lite 配对任务上把 pass@1 从 0.118 提到 0.255。 | MRCR 的具体原因和生成式得分关系未确定；Terminal-Bench 2.0/2.1 的改善区间仍跨零，不能把 OT-TB-Lite 的收益推广到所有 agent 任务。 |
| RLVR（第 7 节） | [已封存的 Snowball 混合领域实验 #9359](https://github.com/marin-community/marin/issues/9359)公开了模型和实验资料；RLVR1 有早期学习，RLVR2 的 holdout 持平或回退。 | sync/async 对比受到早期推理桥过载和 holdout 分母变化影响；未完成答案及 verifier 合同不匹配使若干领域训练信号失真。 |

这轮案例特别适合练习一句话判断：**哪些是已经完成的生产观察，哪些只是小规模筛选、评测协议或下一步提案？**

## 2026-10-01 更新记录

加入固定时间 scaling ladder、hero 上下文切换与生产交接、版本化评测、长文本解析/SFT 回退，以及 RLVR 封存结果。外部论文选读清单仍以 2026-09-22 为截点。

---

## 2026-09-22：把论文问题接到 Marin 的真实决策

这份清单擅长解释机制，但面试还会问：团队怎么判断一个想法值得投入下一档算力？下面的案例把“论文的主张”拆成“可控实验、系统成本、上线门槛、反证”。Marin 代码、问题和 PR 会继续变化；这里记录的是 2026-09-22 可见证据。若要按周练习，使用[八周 Marin 决策案例本](./MARIN_LLM_TRAINING_STUDY_PLAN.md)；若要推导公式和练习面试题，使用[LLM 案例教程](./LLM_INTERVIEW_TUTORIAL_2026.md)。

| 本指南主题 | Marin 原始材料 | 读完应该能判断什么 |
|---|---|---|
| Scaling law、MoE（第 4 节） | [535B-A23B hero 计划 #8435](https://github.com/marin-community/marin/issues/8435)、[快速 dense/MoE 实验 PR #9287](https://github.com/marin-community/marin/pull/9287) | 小规模、等数据量、等 FLOPs 分别回答什么？18T token 与上下文扩展是目标，不等于已完成的训练结果。 |
| MoE 数值与优化器（第 4 节） | [梯度范数排查 #9148](https://github.com/marin-community/marin/issues/9148)、[#8435 的路由器精度检查](https://github.com/marin-community/marin/issues/8435) | 内部统计异常何时只需监控？20 步续训没有收益，不能证明新训练从头采用更高精度也无效。 |
| 数据配比、污染（第 6 节） | [预训练 mixture 试验 #9126](https://github.com/marin-community/marin/issues/9126)、[SFT 重复与评测重叠审计 #9212](https://github.com/marin-community/marin/issues/9212) | 1.20× 是等吞吐假设下的 *compute-equivalent* 估计，不是实测墙钟加速；7.43% 是疑似重叠标记，不是已证实泄漏。 |
| 长上下文、并行（第 2、3 节） | [context parallelism PR #9119](https://github.com/marin-community/marin/pull/9119)、[65k H100 诊断 #9277](https://github.com/marin-community/marin/issues/9277) | 262k 长度下完成 40 个训练 step 证明系统路径可运行，不证明模型具备 262k 长程利用能力；不同 batch 的 MFU 不构成单变量对比。 |
| 评测协议（第 7、8 节） | [Eval Policy v0.1 #9193](https://github.com/marin-community/marin/issues/9193)、[标准误修正 PR #9196](https://github.com/marin-community/marin/pull/9196)、[生成预算修复 PR #9327](https://github.com/marin-community/marin/pull/9327) | 必须锁定样本、seed、推理模式、生成上限和 harness 版本；30 道题多次采样不等于新增独立题目。v0.1 仍是持续演进的协议。 |
| SFT、RLVR、OPD（第 7 节） | [Snowball 能力对比 #9225](https://github.com/marin-community/marin/issues/9225)、[异步 RL #8936](https://github.com/marin-community/marin/issues/8936)、[OPD/MOPD 原型 #9250](https://github.com/marin-community/marin/issues/9250) | SWE-bench 提升能否和 TB2 回落并存？原始 reward 如何掩盖未完成答案？原型 parity 测试为何不是生产级训练结论？ |
| 大规模训练可靠性（跨章节） | [hero checkpoint 交接 #8506](https://github.com/marin-community/marin/issues/8506)、[9 月 21 日 standup #9324](https://github.com/marin-community/marin/issues/9324) | 200-step loss overlap 是有边界的恢复证据；standup 是索引，不能直接当最终实验报告。 |

建议每选一个案例都先写自己的预测，再看最终评论：**机制是什么？控制变量是什么？质量、吞吐、可靠性分别怎样？证据允许做哪个决策，又不允许推断什么？** 比增加一长串没有消化的新论文更有利于年底面试。

## 2026-09-22 更新记录

相对 2026-08-24 版，这次更新包括：

1. **科学空间**：加入“让炼丹更科学一些”第 8-10 篇，并把 AdaGrad 原论文接入优化器阅读线。
2. **模型与架构**：加入 Qwen3.8-Next 的混合注意力、稀疏注意力与 Gated Residual 设计，以及 DeepSeek-V4.1-Flash 的 CED、CSA2、FP4 KV cache 和 SWA Bounded Replay；补上官方模型卡。
3. **Post-training**：加入《Rethinking OPD II》，区分训练 query 的状态覆盖率和 student 对齐速度；修正第一篇《Rethinking OPD》的论文与代码链接。
4. **Marin 实践**：加入 535B hero、数据与评测、长上下文、post-training 案例，明确各类结果的证据边界。
5. **路线**：同步长上下文、效率、优化器、OPD 的速览与实际阅读顺序。

## 2026-08-24 更新记录

相对 2026-05-28 版，这次更新包括：

1. **模型与架构**：加入 DeepSeek-V4、Kimi K3、Qwen3.8，以及 KDA、Gated MLA、mHC、Stable LatentMoE 等 2026 年结构更新。
2. **科学空间**：补齐 MoE 环游记 6-9，并加入 K3 架构、Softmax 线性化、Scaling Law、LM Loss、LR schedule 和动量文章。
3. **Post-training**：补上 DeepSeekMath / GRPO 到 DAPO 的 reasoning RL 入口，并加入 2026 年 8 月的 SimpleOPD 与 Step-Level OPD。
4. **Agentic training**：加入 Qwen-AgentWorld、Kimi K3、Qwen3.8、Kimi Code 和 DeepSeek Harness，区分模型、环境、训练算法、harness 与 benchmark。

## 阅读时保留的四件事

每个主题各选一篇骨架 paper、一篇 Su 深挖、一篇当前前沿和一个官方 repo。记录四项内容：核心假设、训练 / 推理成本、作者给出的证据、尚未被独立验证的结论。
