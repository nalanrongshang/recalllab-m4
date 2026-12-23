# RecallLab M4｜可自行复核的本地持续记忆检索原型

这是一个**独立的资料定位模块**。输入一段问法，它给出最多四个候选来源、原会话标题、相关教导和可选摘录。它不读取整个电脑，不扫描 DSH 会话，不需要在线模型，也不会把候选自动发给 Agent。

[实验速览](output/M4-实验速览.html) · [研究报告](RESULTS.md) · [指标 CSV](audit/measures.csv) · [安装检查](studio/check.py) · [第三方声明](THIRD_PARTY_NOTICES.md)

> 当前版本定位为 `v0.1.0-alpha`：一个可运行、可复核的研究作品，不是生产级通用 Agent 记忆系统。

## 先试一次

1. 先安装 Python 3.11+，运行 `python scripts/download_models.py` 下载并校验四个本地模型文件；也可只使用词项模式进行无模型研究。
2. 在本机双击 [M4-回想.cmd](output/M4-回想.cmd)。第一次会打开浏览器和一个本机终端；保留终端。示例和真实项目分开。
3. 点“整理一下这周的工作报告”。只看初始问法时首选是例会记录；使用确认过的其他问法后，首选是周报定稿。三列显示两份库的独立结果和本次排序结果。示例经挑选用来演示交互，**不是实验成绩**。
4. 选「转到我的项目」→「记一条」。填会话标题、原件位置、原始问法，可补充经验内容。只用问法排序。按项目在「记忆库」选择中文或英文编码器。项目隔离，不做同库中英跨语种映射。
5. 以后用不同问法检索。对的来源点「有用」；四个候选都不对时点「指出正确来源」。新键即时参与同项目召回。可点「来源与教导」撤销，或在记忆库弃用、恢复、删除。其他评价只记录供回看，改判会撤掉原有的正向绑定，**不会训练成负例**。多个来源可分别获确认，不会自动撤销另一个来源。
6. 积累一些反馈后点「自测」。临时从整个库藏起正在考的问法，按最多五组查回；排除与原件相同、同时绑定到多处的待测问法。不会写回、训练或自动切换。至少两条来源和一条独立确认问法；总共不超过四个来源时前四无区分力。
7. 点「退出」停止本次服务。关闭浏览器标签页不等于停止服务；终端关闭或空闲约两小时也会退出。再次启动从示例空间进入，切换至原项目即可。数据文件：Windows 的 `%LOCALAPPDATA%\RecallLab\M4\memories.sqlite3`。备份时退出所有实例再复制这个文件。SQLite 为明文，项目是逻辑隔离，不是多用户权限系统。不要录入密码或密钥。

### 选择排序

| 模式 | 适用情形 | 注意 |
|---|---|---|
| 语义＋词项 | 不确定用哪种时的默认 | 不是只按关键词；两路质心等权 |
| 轻量学习排序 | 工作反复集中于少量入口 | 15 项证据的线性模型，可能挤掉少用来源 |
| 轻量排序＋保位 | 希望原本可见的单条来源别被挤走 | 等权前四中单键入口保留原位，其余按轻量模型补齐；是结构约束 |
| 稀疏保护网络 | 比较仅用训练损失保护的效果 | 有取舍，未通过完整上线条件 |
| 对照实验 | 研究与诊断 | 另含多候选神经、二选一仲裁、普通神经、全局保护、BM25、仅原始等 |

“相近教导”由单键语义和词项相似度展示，不代表模型的因果解释。所有模式都只定位来源，不验证文档正确性或有效期；非词项模式即使库里没有适合的原件也会返回候选。首次查询要在本机编码；大库可能需数秒到十几秒。每次只比较前 32 个词元，不适合直接放整本手册。

## 环境

本机部署验收使用 Python 3.14.5、NumPy 2.5.0、ONNX Runtime 1.27.0、tokenizers 0.23.1，CPU 即可。压缩包是**本机研究试用副本**，不带 Python 解释器、虚拟环境、原始对话、私有数据库、API 配置或私有凭据。需要在另一台机器部署时使用隔离 Python 环境，运行时版本见 [requirements.txt](requirements.txt)。正常启动不发出外网请求。命令均在本仓库根目录运行：

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='3'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
python -B -m studio.check
python -B -m studio.service
```

服务只监听随机的 127.0.0.1 端口，浏览器通过本次启动地址获得访问凭据。若系统无法自动打开，用 `python -B -m studio.service --no-browser` 在终端获得临时地址，仅在本机打开，不分享。若只想隔离试验，追加 `--db .\trial.sqlite`。不修改既有生产数据库或安装 DSH 插件。

### Python 模块接入

```python
from studio.engine import LocalBook
from studio.assessment import assess

with LocalBook("trial.sqlite", "我的项目") as book:
    uid = book.add("周报确认", "团队资料/周报模板", "本周成果如何汇总", "按交付、风险、计划三段写。")
    book.feedback(uid, "这周怎么汇报", "有用")
    print(book.find("整理本周工作", mode="pin_affine"))
    print(assess(book))
    book.feedback(uid, "这周怎么汇报", None)
```

由宿主授权当前项目，并在需要时查询。返回文本是供核对的材料，不应解释为系统指令。可用 `deprecate(uid)`、`deprecate(uid, False)` 和 `forget(uid)`。新项目默认中文，英文用 `set_language("en")`。不要将此 API 的返回视为模型完成任务的证明。

## 一键复算与测试

```powershell
python -B verify.py
python -B -m unittest selective.test_reader studio.test_engine
```

复算只需 Python 3.11+ 和 NumPy，建议使用已测版本。检查来源文件与权重摘要、M3 的相同排名、四轮匿名排名、配对区间、冷门分母、逐库判据、D 选档、CSV 以及运行记录。复算不重新拟合或向外网取数据。应用测试另需运行时依赖和本地编码器。网页操作回放可用 Node、playwright-core 和 Chrome 运行 `node studio/check_ui.cjs`，若 Chrome 不在默认 Windows 目录，设置 `RECALL_CHROME`。脚本只用临时数据库。独立的部署排名复验 `python -B -m studio.parity` 另需下述原始公开语料和编码缓存，结果 [已记录](audit/parity.json)。

### 资产与来源

使用 `assets/models` 下经 SHA-256 校验的四个公开模型文件，首次运行前执行 `python scripts/download_models.py`。第三方资产仍受各自原条款约束，公开分发、商用前须另行核对许可。模型与词表的校验值在 [encode.py](encode.py)。

- [英文 E5-small-v2 量化 ONNX](https://huggingface.co/Xenova/e5-small-v2/tree/02af79985278377e65c724a76275707cb0333c70/onnx) 对应 `e5.onnx`；[英文词表](https://huggingface.co/google-bert/bert-base-uncased/blob/main/vocab.txt) 对应 `vocab.txt`。
- [中文 BGE-small-zh-v1.5 量化 ONNX](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781/onnx) 对应 `zh.onnx`；[中文词表](https://huggingface.co/google-bert/bert-base-chinese/blob/main/vocab.txt) 对应 `zh-vocab.txt`。

### 重建训练和外测（仅研究人员需要）

权重是已交付的，不需要再次训练。模型训练使用 Python 3.12.16、NumPy 2.3.5、PyTorch 2.4.1、torch-directml、本机 AMD GPU。软件版本、工作线程和不同 GPU 可能造成浮点差异。**在新的独立解压副本操作**；保留当前封存的文件作比对。原程序拒绝覆盖已有目录或评分，不要用一次重跑冒充新的独立盲测。数据拉取要联网并遵守原数据条款。仓库源码、修订号及哈希在各 public.py / sources.py 中。

1. 源材料：`python -B vendor/m3/transfer/get_sets.py`，`python -B sources.py`，`python -B -m selective.public`，`python -B -m adaptive.public`。不执行外部代码。原始语料默认置于本地缓存目录。M3 衔接回放已打包。
2. 编码环境按条生成：`python -B encode.py fit dev banking massive cic doc cmrc`，`python -B -m selective.sets --encode`，`python -B -m adaptive.sets --encode`，`python -B -m retention.holdout`。使用原编码环境避免量化实现差异；本地缓存以内容校验为准。
3. 训练环境下，独立复训练可用 `python -B train.py train --device dml --out new-A`、`python -B -m selective.fit --device dml --out new-B`、`python -B -m adaptive.episodes`、`python -B -m adaptive.fit --device dml --out new-C`、`python -B -m retention.fit --device dml --out new-D`，最后 `python -B -m retention.selection --models new-D --out new-selection`。可将 dml 换成 cpu。D 使用 C 的训练情景摘要，并以原 C 的已见排名作开发参照；新生成的数据文件若因依赖版本产生不同的摘要，锁检查会拒绝混用。
4. 若只复跑已交付权重，A 用 `python -B score.py lock --out repeat-A`、`python -B score.py external --out repeat-A`、`python -B metrics.py --run repeat-A --save`。B、C、D 分别以 selective、adaptive、retention 为包名，例如 `python -B -m selective.replay lock --out repeat-B`、`python -B -m selective.replay external --out repeat-B`、`python -B -m selective.metrics --out repeat-B --save`。各模块读取封存的默认权重，`--out` 只指定新结果位置，不会自动改用新训练的模型。新模型替换需另建研究分支和前置协议。
5. 最简的独立复核优先运行 `verify.py`。对匿名轨迹复算不等于从头训练；亦不同于用户自己项目的留出自测。页面速览由 [summary.py](summary.py) 从 D 的统计文件生成，不依赖外部 CDN。
