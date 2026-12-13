# RAG 知识总结

---

## 一、概念层：RAG 到底是什么

### 1.1 定义

RAG（Retrieval-Augmented Generation，检索增强生成）把**信息检索系统**和**生成式大模型**拼在一起：先从外部知识库检索相关内容，再把它作为提示词的一部分交给 LLM，让模型"看着资料回答"。

2020 年由 Facebook AI Research（FAIR）提出，现在是大模型落地最主流的方案之一。

### 1.2 它解决 LLM 的三个问题

| 问题 | 表现 | RAG 怎么解 |
|---|---|---|
| 知识截止 | 模型只知道训练时见过的数据，问到新事件就答不上来 | 外部知识库可以随时更新，检索到的就是最新内容 |
| 幻觉 | 模型会非常自信地编造错误答案 | 答案有检索到的原文作依据，可以核对、可以溯源 |
| 数据安全 | 私有数据不适合拿去训练，也可能泄露 | 数据留在自己的库里，只把相关片段喂给模型 |

### 1.3 检索、增强、生成

老师反复强调的一点：**谁增强了谁，谁生成了答案。**

- **检索**：从知识库取出与问题相关的片段（chunk）；
- **增强**：用这些片段去**增强提示词（prompt）**；
- **生成**：LLM 拿着被增强后的 prompt **生成答案**。

**知识库片段 → 增强 prompt → LLM 生成答案**。

### 1.4 RAG 的三步流程

1. **数据准备与建库**：收集 → 清洗 → 分块 → 向量化 → 入库
2. **检索模块**：问题向量化 → 相似度检索 → 结果排序
3. **生成模块**：上下文融合 → LLM 生成

<img src="C:\Users\lsr\AppData\Roaming\Typora\typora-user-images\image-20261213101617321.png" alt="image-20261213101617321" style="zoom:50%;" />

---

## 二、数据准备（文档加载）

### 2.1 LangChain 的五个组件

一套 RAG 在 LangChain 里被拆成五个可替换的零件：

| 组件 | 职责 | 本课用的实现 |
|---|---|---|
| 文档加载器 | 从 PDF、Word、网页等来源读成 Document | PyMuPDFLoader、UnstructuredLoader |
| 文档转换器 | 分割、清洗、过滤 | RecursiveCharacterTextSplitter、SemanticChunker |
| 嵌入模型 | 文本 → 浮点数向量 | OllamaEmbeddings（qwen3-embedding:0.6b） |
| 向量存储 | 存向量并提供检索 | Chroma、Milvus |
| 检索器 | 把向量库包成统一的查询接口 | as_retriever、BM25Retriever、MultiQueryRetriever |

这五个组件可以任意替换，是 LangChain 这套设计最大的价值。

### 2.2 Document 对象

所有加载器返回的都是 `Document`，两个属性：

- `page_content`：正文文本；
- `metadata`：描述性数据（source、page、category 等）。

### 2.3 PDF 加载

```python
from langchain_community.document_loaders import PyMuPDFLoader
pdf_pages = PyMuPDFLoader("car_info.pdf").load()   # 每页一个 Document
```

- **PyMuPDFLoader**：PDF 解析里最快的，按页返回，metadata 带页码等详细信息，本课默认用它。
- **PyPDFLoader**：功能相近，用 `mode="page"` 也是按页切。

`len(pdf_pages)` 就是页数；`pdf_pages[0].page_content` 是第一页正文。

### 2.4 Word 加载与结构保留

```python
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
doc = UnstructuredWordDocumentLoader(file_path="xxx.docx", mode="elements").load()
```

三种 mode 的区别：

| mode | 粒度 | 适用 |
|---|---|---|
| single | 整个文档一个 Document | 短文档、整体处理 |
| elements | 段落 / 标题 / 列表等元素 | 需要保留语义边界 |
| paged | 按页 | 需要按页区分 |

`elements` 模式下 metadata 会带 `category`（Title / NarrativeText / ListItem / Table / Header / Footer / PageNumber 等），**必须按 category 过滤**：

```python
SKIP_CATEGORIES = {"Header", "Footer", "PageNumber"}
filtered = [d for d in docs if d.metadata.get("category") not in SKIP_CATEGORIES]
```

注意：`UncategorizedText` 要保留，不要顺手扔了。新版 LangChain 的结构化加载用 `langchain_unstructured` 的 `UnstructuredLoader`，`lazy_load()` 可以按元素流式返回。

---

## 三、清洗与分块

### 3.1 为什么要清洗

目标只有一个：让进库的数据**有序、优质、精简**。要处理的东西包括 HTML 标签、URL、邮箱、电话、异常字符，以及 PDF 抽取时产生的大量排版折行。

### 3.2 三种清洗方式

**① 正则**（最可控，推荐）

```python
text = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", text)  # 合并汉字间折行
text = re.sub(r"(?<=[，。；：！？、）」』])\n(?=[\u4e00-\u9fff])", "", text)  # 合并标点后折行
text = re.sub(r"\n{3,}", "\n\n", text)                                  # 多空行压成段落
```

这段正则的关键动作是**把"造\n成"这种被排版切断的词接回来**，同时保留段落结构。

**② jionlp**（一键清洗）

```python
import jionlp as jio
jio.clean_text(text)           # HTML/URL/邮箱/电话/异常字符一起清
jio.remove_phone_number(text)  # 只删电话
jio.split_sentence(text)       # 中文分句，做 chunk 很好用
```

**③ clean-text**（参数多，适合英文混排）

```python
from cleantext import clean
clean(text, fix_unicode=True, to_ascii=False, no_urls=True,
      no_emails=True, no_phone_numbers=True)
```

注意 `to_ascii=False`，否则中文会被转掉。

### 3.3 为什么要分块

两个原因：

1. 单篇文档长度往往超过模型上下文窗口；
2. 检索的最小单位是 chunk，一次检索回来 k 个 chunk 作为参考。

### 3.4 分块的两个核心参数

- `chunk_size`：每块包含的字符数（或 token 数）；
- `chunk_overlap`：相邻块共享的长度，用来防止一句话被切断、保住上下文连贯，通常是**chunk_size 的 20%~30%**。

### 3.5 分块的固有缺陷

1. 粒度太大 → 检索不精准、带干扰；粒度太小 → 信息不全面；
2. **答案可能正好跨越两个片段**。

### 3.6 分割器选型

| 分割器 | 切分依据 | 适用 |
|---|---|---|
| RecursiveCharacterTextSplitter | 按分隔符优先级递归回退 | **通用首选**，中文也适用 |
| CharacterTextSplitter | 单一分隔符 | 结构简单的纯文本 |
| TokenTextSplitter | 直接按 token 数切 | 严格控上下文长度 |
| RecursiveCharacterTextSplitter.from_tiktoken_encoder | 先按语义分隔符、再按 token 约束 | 兼顾可读性和长度控制 |
| MarkdownHeaderTextSplitter | 按 `#`/`##`/`###` 标题 | Markdown 文档，metadata 带层级 |
| SemanticChunker | 按相邻句子语义距离 | 话题跳跃明显的长文档 |
| NLTKTextSplitter / SpacyTextSplitter | 按句子 | 英文为主 |
| Language | 按编程语言语法 | 代码库 |

### 3.7 递归分割器怎么工作

分隔符列表按**优先级从高到低**尝试：`["\n\n", "\n", "。", "！", "？", " ", ""]`。先在段落边界切，切不动再用换行，再不行用句号……全都不行才按字符硬切。

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=70,
    separators=["\n\n", "\n", "(?<=\。！？ )", " ", ""],
    length_function=len,
    is_separator_regex=True,   # 分隔符里用了正则就必须开
)
chunks = splitter.split_documents(docs)
```

参数含义：

| 参数 | 说明 |
|---|---|
| separators | 分隔符优先级列表；用正则时必须配 `is_separator_regex=True` |
| chunk_size | 每块最大长度，按 `length_function` 计量 |
| chunk_overlap | 相邻块重叠长度 |
| length_function | 长度算法，默认 `len`（字符）；换成 tokenizer 就按 token 算 |
| keep_separator | 是否保留分隔符，默认 False |
| add_start_index | 在 metadata 记录块在原文的起始位置，溯源很有用 |

## 四、向量化（Embedding）

### 4.1 在做什么

把一段文本映射成一个**定长稠密向量**（如 1024 维）。语义相近的文本，向量在空间里也挨得近——检索就是在这个空间里找"最近的邻居"。

### 4.2 常见模型与维度

| 模型 | 维度 |
|---|---|
| qwen3-embedding:0.6b | 1024 |
| qwen3-embedding 4b / 8b | 2560 / 4096 |
| bge-large | 1024 |
| nomic-embed-text | 768 |
| text-embedding-v3（DashScope） | 1024 |

### 4.3 调用方式

```python
from langchain_ollama import OllamaEmbeddings
emb = OllamaEmbeddings(model="qwen3-embedding:0.6b", base_url="http://127.0.0.1:11434")

v = emb.embed_query("测试文本")          # 单条 → 一维列表
vs = emb.embed_documents(["文本1", "文本2"])      # 批量 → 二维列表
```

`embed_query` 和 `embed_documents` 的区别不是"一个查一个存"，而是**单条 vs 批量**，返回维度不同。异步版本是 `aembed_query` / `aembed_documents`。

### 4.4 选模型要权衡三件事

1. **效果**：能不能准确表达语义；
2. **资源**：维度越高，算力和显存消耗越大，且不是线性增长；
3. **速度**：向量化是入库和查询的必经环节，慢就直接拖垮体验。

实测方法：拿同一批片段分别用 1024 / 2560 / 4096 维编码，同一个问题算相关度对比，差距不大就选小的。

**维度大不等于效果好**：维度大只代表"瓶子大"，装的水多不多取决于训练质量。

### 4.5 什么时候需要自己训练

通用模型吃的是通用语料。医疗、金融、土木这类强垂直领域，专业词从来没进过语料，模型根本不认识，效果会明显下降——这种情况才值得拿业务数据微调。普通业务文档用 千问0.6b 通用模型足够。

---

## 五、向量数据库

### 5.1 它是什么

专门为**向量检索**设计的中间件：存的是文本/图像/音频/视频的向量化结果，擅长处理非结构化数据，用"空间距离"表达相似度。

### 5.2 内部到底存什么

```json
{
  "id": "doc_001",
  "vector": [0.123, -0.456, 0.789, ...],
  "metadata": {"text": "原始文档内容", "source": "file.txt"}
}
```

**不是只存向量**。检索靠 vector，但返回给人的是 metadata 里的原文。

### 5.3 Milvus

特性：GPU 加速、ANN / 全文（BM25）/ 混合检索、支持分布式；客户端 `pymilvus`。

```bash
# 服务（GPU 版）
docker compose -f milvus-standalone-docker-compose-gpu.yml up -d
# 可视化 Attu
docker run -d --name attu -p 3000:3000 -e MILVUS_URL=host.docker.internal:19530 zilliz/attu:v2.5
```

```python
from pymilvus import MilvusClient
client = MilvusClient(uri="http://127.0.0.1:19530")
print(client.get_server_version())
client.close()                 # 用完必须关，别占连接池
```

LangChain 接入：

```python
from langchain_milvus import Milvus
vector = Milvus.from_documents(
    documents=split_docs,
    embedding=emb,
    connection_args={"uri": "http://127.0.0.1:19530"},
    collection_name="car_info_collection",
    consistency_level="Session",   # 写完立刻能读到，实验场景最合适
    drop_old=False,                # 追加，不破坏已有数据
)
```

`consistency_level` 三档：`Session`（本会话写完即读，实验/调试用）、`Strong`（所有人立刻可见，更慢更耗）、`Bounded`（折中）。

`connection_args` 的 uri 也可以直接指向本地 `.db` 文件走 milvus-lite，适合没有 Docker 的环境测试。

### 5.4 collection

`collection` 就是"一栋楼里的一间教室"，`collection_name` 是门牌号。

原则：**一类知识一个集合**。旅游一个、制度一个、报销一个。全塞一个也能跑，但检索范围会变模糊，效果变差。

两个硬性限制：
- collection 名**不能用中文**；
- metadata 里有 schema 未定义的字段会报错，需要开动态字段（Milvus 对应 `enable_dynamic_field`）。

### 5.6 关闭连接的两种写法

```python
client.close()                                        # pymilvus 原生
asyncio.run(vector._async_milvus_client.close())      # langchain_milvus 包装对象
```

---

## 六、检索与多路召回

### 6.1 相似度怎么算

```python
def cos_sim(a, b):
    return dot(a, b) / (norm(a) * norm(b))   # 越大越相似
```

余弦相似度衡量的是**方向是否一致**，和向量长度无关。归一化之后，它和欧式距离是等价的——都是判断两个向量在空间里挨得近不近。

### 6.2 三种检索入口

```python
db.similarity_search(query, k=3)                 # 只要文档
db.similarity_search_with_score(query, k=3)      # 带相似度分数
retriever = db.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke(query)                   # 统一 Runnable 接口
```

`k` 是最终返回几条。混合检索时还会多一个 `fetch_k`：**融合排序前，每一路各自先召回多少条候选**。

### 6.3 为什么单路向量检索不够

向量检索看整句语义。有些片段语义相关性不高，但恰好包含问题里的关键词（型号、编号、专有名词），会被语义相似度直接筛掉，永远进不了候选池。

反过来，纯关键词检索又理解不了同义改写。

所以需要**多路召回**：同一问题从多条路径并行召回，再融合、去重、排序。目的不是"更准"，而是**把候选集扩大**，让正确答案进入候选池的概率变高。

### 6.4 多路召回的完整分类

```
├── 基于检索器
│   ├── 稠密检索（向量）
│   ├── 稀疏检索（BM25 / 关键词）
│   └── 混合检索（dense + sparse）
├── 基于查询变换
│   ├── 查询扩展 / 查询重写
│   ├── 多查询生成（Multi-Query）
│   └── 查询分解（复杂问题拆子问题）
└── 基于数据源
    ├── 不同知识库 / 不同领域文档
    ├── 不同时间分片
    └── 不同模态（文本/图/表）
```

工程上最常用的是前两类。

### 6.5 BM25：关键词检索的核心算法

BM25 是 TF-IDF 的改进版，打分 = **词频 × 逆文档频率**：

- **TF（词频）**：词在这篇文档里出现越多，越可能是关键词；
- **IDF（逆文档频率）**：衡量词的"独特性"。"你、我、他"每篇都有，IDF 很低；只在少数文档出现的生僻词，IDF 很高；
- 两者相乘，正好把"高频但到处都有"的词压下去，把"高频且独有"的词抬起来。

因为 BM25 是基于**词**的，中文必须先分词：

```python
import jieba
from langchain_community.retrievers import BM25Retriever

def chinese_tokenizer(text):
    return [w for w in jieba.cut(text) if w.strip()]

bm25 = BM25Retriever.from_documents(chunks, preprocess_func=chinese_tokenizer)
bm25.k = 10
bm25.invoke("车顶行李架最大载荷是多少")
```

局限：索引建在内存里，每次用都要重新加载、重新分词，不持久化。所以它只适合演示，生产用 Milvus 内置的 BM25。

### 6.6 Milvus 混合检索

```python
from langchain_milvus import Milvus, BM25BuiltInFunction

vectorstore = Milvus.from_documents(
    documents=chunks,
    embedding=emb,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],     # 稠密 + 稀疏
    connection_args={"uri": "http://127.0.0.1:19530"},
    collection_name="car_info",
    consistency_level="Session",
    drop_old=False,
)
```

要点：
- 加了 BM25 必须**重建库**，原来的库只有稠密向量，没有 sparse 字段；
- `drop_old=False` 追加、`True` 全量覆盖（内部先打快照再删，失败可回滚）；
- 存进去之后在 Attu 里能直接看到差别：纯向量库只有 dense 字段，混合库多一个 sparse 字段。


