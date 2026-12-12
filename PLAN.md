# 任务单：中文技术文档 RAG（Kubernetes 中文文档）

> 个人简历项目 · 目标岗位「AI 应用工程师」· 总预算 40 小时

## 一句话定位

> **Recall@20 从 0.61 拉到 0.88，每个答案可回溯到原文片段，证据不足时明确拒答 —— 用 80 题评测集证明它比基线好在哪。**

聊天框谁都有。这个项目的说服力在**第一屏的评测面板**和**四组检索配置的指标对比表**，不在对话的流畅度。

---

## 一、已固化的基线（实测，非估算）

| 项 | 值 |
|---|---|
| 语料来源 | [kubernetes/website](https://github.com/kubernetes/website) 的 `content/zh-cn` |
| 固定 commit | `81c1bdff7c7b8331d03409611e70fb252e3aceff` |
| 许可证 | CC BY 4.0（**必须署名**，见文末） |
| 原始文件 | 1697 个 md（`docs/` 下），16,600,431 字符 |
| 清洗后正文 | 5,236,094 字符（**剥离 68.5%**） |
| 建库文档 | 1216 篇（另 410 篇是纯链接落地页，无正文，已过滤） |
| chunk 总数 | **8901** |
| chunk 均长 | 507 字符（min 100 / max 2001） |
| 含代码块 | 30.3% |
| 分区分布 | reference 4566 / concepts 2110 / tasks 1791 / tutorials 434 |

### 清洗阶段做了什么（每一件都影响检索质量）

1. **剥离内嵌英文原文**：这批文档逐段以 `<!-- ... -->` 内嵌英文，占全部字符的 **57%**。不剥离，每个 chunk 都带一份英文重复，BM25 会被英文命中带偏，引用里还会露出英文。这是收益最大的一步。
2. **HTML → markdown**：`reference/` 分区（占 chunk 的 51%）是 Go 结构体自动生成的 HTML（`<h2><p><ul><code>`），不是脏数据，只是没转换。转成 markdown 后才能和手写文档同构处理。
3. **只清已知标签**：兜底的 `</?[A-Za-z][^>]*>` 会误伤 `<node-name>` 这类**命令占位符**——而占位符是技术文档里最重要的检索信号之一。现改为标签白名单，保留 772 处占位符。
4. **去掉 Hugo 短代码、Mermaid 图表 DSL、未闭合注释残骸**。
5. **标题锚点 `{#xxx}`** 从标题路径中剔除。

---

## 二、目录结构

```
big-fat-fish/
├─ _tmp/k8s-website/              # 只读语料源，不提交
└─ rag-k8s-zh/
   ├─ PLAN.md                      # 本文件
   ├─ apikey.txt                   # 密钥，gitignore；keys.py 热加载
   ├─ start.ps1                    # 一键启动自测（ASCII-only，别加中文）
   ├─ requirements.txt
   ├─ Makefile                     # 给 macOS/Linux 复现用；Windows 直接跑 python
   ├─ src/
   │  ├─ ingest.py                 # P0 语料固化 ✅
   │  ├─ chunk.py                  # P1 结构感知切块 ✅
   │  ├─ index.py                  # P1.5 两段式建索引 ✅
   │  ├─ keys.py                   # key 热加载（mtime 检测）✅
   │  ├─ retrieve.py               # P2 稠密 + BM25 + 手写 RRF ✅
   │  ├─ generate.py               # P2 生成 + 引用 + 三态拒答 ✅
   │  ├─ ask.py                    # P2 自测入口（交互循环）✅
   │  └─ serve.py                  # P4 FastAPI（待写，按你的要求放最后）
   ├─ bench/
   │  ├─ build_eval.py             # P3 半自动出题 ✅
   │  ├─ run_eval.py               # P3 消融评测 ✅
   │  └─ smoke_query.py            # 索引导通性检查 ✅
   ├─ data/01_raw/manifest.json    # ✅ 语料指纹，提交
   ├─ data/01_raw/clean.jsonl      # 派生，gitignore
   ├─ data/02_chunks/chunks_v1.jsonl
   ├─ data/03_index/chroma_v1/     # 向量库（8901×1024，101 MB）
   ├─ eval/queries_dev.jsonl       # 80 题（70 可答 + 10 不可答）
   └─ artifacts/baseline.json      # 消融结果 + 未召回清单
```

---

## 三、五阶段施工单

| # | 阶段 | 工时 | 产出 | 验收（可判定） |
|---|---|---|---|---|
| **P0** | 语料固化 | 0–4h | `manifest.json`、`clean.jsonl` | ✅ **已通过**：1697 文件、分区计数精确对上、含 commit + 每文件 sha256 |
| **P1** | 切块 | 4–10h | `chunks_v1.jsonl`、`stats.json` | ✅ **已通过**：8901 块落在 8000–10000、无 HTML 残留、重复 0 |
| **P1.5** | 建索引 | 10–14h | `data/03_index/` | ✅ **编码实测**：34.7 chunk/s，8901 条全量约 **4.3 分钟**（RTX 4060 fp16）；token p99=520，`max_length=1024` 有富余 |
| **P2** | 检索 + 生成 | 14–24h | `retrieve.py`、`generate.py`、`keys.py` | ✅ **已打通**：混合检索 + 手写 RRF；引用可回填 url；双闸拒答（硬阈值 + LLM 裁决）实测两例均正确拒答 |
| **P3** | 评测 | 24–34h | `qrels_dev.jsonl`、`baseline.json`、`eval_report.md` | ✅ **已完成**：80 题（抽检 20 条，drop 5→75 题有效）；四组消融 R@5 0.8000→**0.9231**；报告见 `artifacts/eval_report.md`；硬闸校准未达标已如实记录 |
| **P4** | 服务化 + demo | 34–40h | `app.py`、`desktop.py`、`core.py`、`web/index.html`、README | ✅ **已完成**：FastAPI + SSE 流式；pywebview 桌面窗口；**首问 47ms**（原 19s，加了预热）；启动含预热 15.1s；答/拒答/报错三态验证通过。录屏待补 |

### 硬门（不满足禁止进入下一步）

| 门 | 条件 |
|---|---|
| P0→P1 | 文件数 ≠ 1697 或 sha256 缺失 → 停 |
| P1→P2 | 索引返回不了 10 条带完整 metadata → 停 |
| P2→P3 | 端到端拿不出 1 条「答案 + 可点引用」→ 停 |
| P3→P4 | 报告未生成，或两次跑数不一致 → 禁止打包 |

### 熔断（超预算就砍，不加班补）

| 触发 | 处置 |
|---|---|
| 单阶段超预算 25% | 立刻降级 |
| 建索引 > 90min | 换 `bge-small-zh-v1.5` |
| P2 无 key / 成本 > 50 元 | 砍生成，改抽取式 top-3 + 引用，定位改「检索服务」 |
| 标注 2h 不足 40 条 | 只留 Recall@5，注明样本量 |
| P4 调试 > 2h | 砍 Web UI，只留 CLI + 录屏 |
| 累计落后 > 6h | D5 只交「已完成部分 + 已知缺陷」 |

---

## 四、技术决策（定值，改需写明理由）

| 决策 | 定值 | 理由 |
|---|---|---|
| 切块 | H2/H3 递归，max 800 字符，overlap 100，**段落级回带**，标题路径拼进 `embed_text` 前缀 | 字符级 overlap 会切断句子；段落级回带一句话能讲清 |
| Embedding | `BAAI/bge-m3`，**fp16 走 GPU**（RTX 4060 8G） | 中文强、免费、不上传语料 |
| 向量库 | **Chroma 持久化**（`docs_v1`，8901×1024，cosine）+ 自写 `rank_bm25` + **手写 RRF 融合** | 详见下方 4.1；Chroma 不支持稀疏向量，硬上 Qdrant 要 docker；手写 RRF 在面试里是加分项 |
| 评测 | 主 **Recall@5/@20**，辅 nDCG@10 / MRR@10；80 题，gold 为**分级** chunk_id | 每题只有 1 个 gold 时 nDCG@5 退化成 MRR，指标是假的 |
| 外部旁证 | `mteb/T2Retrieval`（apache-2.0）+ `C-MTEB/T2Retrieval-qrels` | **qrels 未声明许可证，只本地跑，不分发** |

### 4.1 向量库：实际建了什么

| 项 | 值 |
|---|---|
| 引擎 | Chroma 1.5.9，`PersistentClient`（单机文件式，零运维） |
| 路径 | `data/03_index/chroma_v1` |
| Collection | `docs_v1`，**只有一个** |
| 向量数 | **8901** |
| 维度 | 1024（bge-m3，**CLS pooling** + L2 归一化） |
| 距离度量 | cosine |
| HNSW | `M=16`、`construction_ef=200`、`search_ef=100` |
| 存储占用 | 101.2 MB |
| 建库代码 | `src/index.py`（两段式：编码落 parquet → 灌库，可断点续跑） |

每条向量挂 8 个 metadata 字段，均可 `where` 过滤：

```
doc_id · section · h2 · h3 · title_path · url · has_code · n_chars
```

原文存在 `documents` 字段，命中即用，不回表。

**为什么只有一个 collection，不按分区拆四个？**
9k 规模下拆库是负优化：跨分区召回本来就有价值（问「驱逐」时概念页和任务页都该出），
拆开后要么多查合并，要么靠调权重。一个库 + metadata 过滤，维护成本低一半。

**为什么是 Chroma，不是 Milvus / Qdrant / pgvector？**
选型要和规模匹配。9k 条上 Milvus 是杀鸡用牛刀；Qdrant 要额外起 docker（这台机器上
docker 大概率又是一轮折腾）；pgvector 得先有 PG 且要自己管连接。Chroma 单文件目录、
原生 metadata 过滤，**在这个规模上是最优解而不是妥协**——面试问「为什么不用 XX」，
这个理由是能站住的。

**为什么混合检索是手写的，不用库自带能力？**
Chroma 不支持稀疏向量。稠密那一路走 Chroma，稀疏那一路走内存里的 `rank_bm25`，
融合在 `src/retrieve.py` 的 `rrf_fuse()` 里用三行完成。手写的好处是调参时看得见
每一路贡献了什么，这也正是消融表能出数的前提。

**它已经在被真实使用，不是建完放着：**
检索冒烟、CLI 自测、80 题四组消融评测，全部走这个库。

### 4.2 拒答硬闸：校准未达标（记录在案）

用负样本 95 分位定 τ，两个候选信号的结果：

| 信号 | τ | 95% CI | TPR@τ（验收线 0.90） | 正样本中位 | 负样本中位 |
|---|---|---|---|---|---|
| `rerank_top1_sigmoid` | 0.9985 | [0.996, 1.000] | **0.314** | 0.997 | 0.924 |
| `dense_top1_cosine` | 0.7667 | [0.752, 0.792] | **0.314** | 0.747 | 0.695 |

**两个信号都失败，TPR 只有 0.31**——即 5% 误拒预算下会拒掉七成正常问题。

根因不是调参，是**负样本定义与使用场景不一致**：

- 负样本由两部分拼成：10 条域外题 + 70 条「池内 rel=0 的最高分」难负例。
- 难负例按定义就是「和问题高度相似但不是答案」的域内段落，分数天然接近正样本；
  用它们的 95 分位当阈值，等于要求「比最难的那批更像答案」，必然过严。
- 真实线上要拦的是"域外/无答案"的问法，它们的 top1 分数本来就低。

**当前决策（不掩盖）**：
- 硬闸保留为**松过滤** `min_dense = 0.35`，只拦明显域外的查询，不承担主要拒答职责；
- 主拒答依赖 LLM 闸，实测对域外问题有效（React / 商业报价两例均正确拒答）；
- 报告里如实写明「硬闸未校准，负样本需分域外 / 域内无答案两类分别标注，且总量 ≥110」。

---

## 五、环境与依赖（照抄，别自己猜）

这台机器踩过的坑，换机器不一定有，但原理要知道。

| 变量 | 值 | 为什么 |
|---|---|---|
| `HF_HOME` | `<repo>/.cache/hf` | 默认缓存落在 `C:\Users\*\.cache`，在受限沙箱下会被拒 |
| `PIP_CACHE_DIR` | `<repo>/.cache/pip` | 同上 |
| `PYTHONPATH`（建库阶段） | `<repo>/pylibs_chroma` | chromadb 需要 |
| `PYTHONPATH`（检索/BM25 阶段） | `<repo>/pylibs` | rank_bm25 在这 |

### 两个依赖目录必须隔离

`pip install --target` 不会尊重现有环境。chromadb 会把 `huggingface-hub 2.6` 和
`tokenizers 0.23` 一起拖进来，而 **transformers 4.45.1 要求 hub<1.0、tokenizers<0.21**——
放在同一个 PYTHONPATH 里，编码环节当场报废，而且报错信息完全指向别处。

所以分两个目录，按阶段挂载：

```
pylibs/           rank_bm25（无依赖，不污染 transformers）
pylibs_chroma/    chromadb 1.5.9 + 它自己的一整套依赖
```

对应到脚本，就是**编码和建库必须跑在两个进程里**：

```powershell
# 阶段 A：编码（不要挂 pylibs_chroma）
$env:HF_HOME="$PWD\.cache\hf"
python src/index.py --phase a

# 阶段 B：建库（挂 pylibs_chroma，且这个进程不 import transformers）
$env:PYTHONPATH="$PWD\pylibs_chroma"
python src/index.py --phase b
```

---

## 六、DeepSeek API key 什么时候需要

| 阶段 | 是否需要 key |
|---|---|
| P0 语料固化 | ❌ 不需要 |
| P1 切块 | ❌ 不需要 |
| P1.5 建索引 | ❌ 不需要 |
| **P2 生成** | ✅ **第一次需要**，累计第 14–16 小时（D3 上午） |
| P3 评测 | 检索侧不需要；生成侧指标需要 |

**申请时点：D2 晚上。** 充值/实名可能有审核延迟，别等到要用才发现没到账。
按 80 题评测 + 调试估算，成本在几元量级，50 元足够跑完全程。

```powershell
# 方式一（推荐）：把 key 写进仓库根的 apikey.txt，改完即时生效，不必重启
"sk-xxxxxxxx" | Set-Content -Encoding ascii apikey.txt

# 方式二：环境变量覆盖（CI / 临时切换用），优先级高于文件
$env:DEEPSEEK_API_KEY = "sk-..."
```

`src/keys.py` 每次调用都 stat 一次 `apikey.txt`，**mtime 变了才重读**——
所以换 key 不需要重启进程。支持三种写法：裸 key、`KEY=value`、单行 JSON。
日志里只打印 `sk-42...bd (len=35)` 这种脱敏形式，永不输出完整 key。
`apikey.txt` 已在 `.gitignore` 中，不会误提交。

---

## 七、D0–D5 日历

| 日 | 工时 | 内容 | 里程碑 |
|---|---|---|---|
| **D0** | 0.5h | 配 pip 镜像 + 装依赖 | 环境可用 |
| **D1** | 2h | 跑通 `ingest.py` + `chunk.py`，核对数字 | ✅ **已完成** |
| **D2** | 8h | 建索引 + 200 条吞吐实测 | 索引可用 |
| **D3** | 8h | P2 检索 + 生成打通 | ⭐ **最早可演示（累计 24h）** |
| **D4** | 10h | 80 题标注 + 4 组对照 + 报告 | 出数、可复现 |
| **D5** | 6h | FastAPI + README + 录屏 | ⭐ **完整交付** |

D3 末就能给面试官发东西，别等到 D5。

---

## 八、必须砍掉的东西

砍：账号登录、多轮对话记忆、多格式上传、微调 LoRA、自建向量库、LangGraph 编排、K8s 部署、压测、UI 精修。

留（砍了就白做）：80 题评测集、引用溯源、拒答、四组对比表、10 条失败分析、P95 延迟与单次成本、一键启动。

---

## 九、数据来源与许可

语料来自 [kubernetes/website](https://github.com/kubernetes/website)，commit `81c1bdf`，
以 [CC BY 4.0](https://github.com/kubernetes/website/blob/main/LICENSE) 许可使用，**需署名**。
本仓库只分发派生出的索引与脚本，不重新分发原文；`_tmp/k8s-website` 不入库。

外部对照集：`mteb/T2Retrieval`（Apache-2.0）可引用；`C-MTEB/T2Retrieval-qrels`
**未声明许可证，仅本地评测使用，不随仓库分发**。
