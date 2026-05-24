# RAG 知识库问答

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-latest-orange)
![License](https://img.shields.io/badge/license-MIT-green)

基于 LangChain + ChromaDB + DeepSeek 构建的 RAG（检索增强生成）知识库问答系统。上传文档后自动向量化存入数据库，提问时检索相关内容并生成回答。

## 为什么做

之前工作中测试过 RAG 知识库产品——站在测试角度验证检索准确性和回答质量。这个项目是从另一端入手：亲手搭建一个 RAG 系统，理解其内部组件、数据流和常见问题。从"测过 RAG"到"建过 RAG"，对这项技术的理解是不同层面的。

## 运行效果

```
$ python app.py

Running on http://localhost:7860

1. 上传 sample.txt（一篇介绍 RAG 技术的文章）
2. 提问："RAG 的主要优点是什么？"
3. 系统从文档中检索相关内容并生成：
   "RAG 主要有三个优点：解决大模型知识截止问题；
    减少幻觉；答案可溯源..."
```

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env     # 编辑填入 DeepSeek API Key
python app.py            # 浏览器访问 http://localhost:7860
```

## 工作流程

```
上传文档 → 文本切片 → 向量化(Embedding) → 存入ChromaDB
                                              ↓
提问 → 检索最相关文本块(top 3) → 拼接上下文 → DeepSeek生成回答
```

## 技术栈

Python, LangChain, ChromaDB, Gradio, DeepSeek API

## 目录

```
rag-knowledge-qa/
├── app.py               # 主程序（Gradio Web界面 + LangChain RAG）
├── sample.txt           # 测试文档
├── requirements.txt     # 依赖
├── .env.example         # API Key 模板
├── .gitignore           # 排除 .env 和向量数据库文件
└── README.md
```

## 计划

- 支持更多文档格式（网页、Markdown、CSV）
- 优化检索策略（混合检索 + 重排序 Rerank）
- 回答加引用标注，每个答案标注来源段落
- 部署到云端（HuggingFace Spaces）
