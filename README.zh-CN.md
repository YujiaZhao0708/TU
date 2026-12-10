# TU

**面向交通研究的自主搜索与实验验证统一框架。**

[项目主页](https://YujiaZhao0708.github.io/TU/) · [论文章节与代码对应表](paper/PAPER_CODE_MAP.md) · [结果说明](paper/RESULTS.md) · [English](README.md)

TU 将符号模型、神经预测器与可执行控制程序接入同一搜索接口，由共享内核完成候选构建、冗余筛查、渐进评估、多样性归档及证据反馈。研究任务包括跟驰模型发现、轨迹预测模型开发、交通信号程序发现和路网事件管理。

本仓库对应正文 *TransUniverse: A Unified Framework for Autonomous Search and Experimental Validation in Transportation Research*。项目及代码命名统一为 **TU**；正式论文标题、作者信息及原始版权归属予以保留。

## 本次公开范围

这是**主要代码精选发布**，用于展示方法与帮助阅读正文，不是完整可运行的复现包。包含搜索内核、渐进评估、档案管理、主要领域适配器、符号表示以及两份注明来源的公式转写。未包含数据集、训练权重、完整运行环境、仿真项目、API 配置或完整实验流水线。源代码中指向未公开模块的集成导入被保留，因此不能直接运行全套实验。

主页及结果文档中的数值来自提供的正文，本次未重新运行实验。特别地，信号控制在需求反转场景的平均等待时间降低 69.3%，但独立的留出条件比较中总体平均延误增加约 3.6%；武林门五维联合搜索优于原始配时，但验证结果弱于数值配时。这些结果在主页中分别呈现。

## 阅读顺序

1. `TU/search/domain.py`：统一领域接口。
2. `TU/search/operators.py`、`novelty.py`：候选生成与冗余筛查。
3. `TU/search/cascade.py`：渐进评估及证据记录。
4. `TU/search/database.py`、`loop.py`：多样性归档与闭环搜索。
5. `TU/search/adapters/`：跟驰、NGSIM、OnSiteVRU、信号和路网任务适配器。

网页源码位于 `docs/`，可通过 `python -m http.server 8000 --directory docs` 本地预览。代码来源、命名调整与授权见 [NOTICE.md](NOTICE.md) 和 [LICENSE](LICENSE)。
