#!/usr/bin/env python3
"""Reranker：bge-reranker-v2-m3 交叉编码器。

为什么用 transformers 而不是 FlagEmbedding：
  模型侧完全一样，AutoModelForSequenceClassification 就能加载（config 里 num_labels=1），
  取 logits.view(-1) 即原始分。FlagEmbedding 只是多了 batch 封装和可选 sigmoid，
  为这点便利多装一套依赖不划算。

三个必须记住的细节：
  1. 输入顺序是 (query, passage)，反了会掉点且不报错；
  2. 截断用 only_second，保住 query 完整，只截断 passage；
  3. 分数用 sigmoid 映射到 [0,1]，但**它只是单调映射，不是概率**。
     定阈值就用这个值，绝不做 per-query 归一化——那会让 top1 恒等于 1，阈值直接失效。

显存策略：8G 上 bge-m3 和 reranker 各 2.3G(fp16) 理论能共存，但激活一起算就危险。
所以使用方应当**分阶段**：先跑完召回、释放 bge-m3，再加载本模块。
"""
from __future__ import annotations

import os

import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "BAAI/bge-reranker-v2-m3"
# 本地副本优先：hf-mirror 的 HEAD 探测会让 huggingface_hub 0.24 误判为不可达，
# 所以模型由 bench/fetch_model.py 直接下载到本地，这里从目录加载。
LOCAL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".cache", "models", "bge-reranker-v2-m3")


def resolve_model_path(model_id: str = MODEL_ID) -> str:
    if os.path.exists(os.path.join(LOCAL_DIR, "config.json")):
        return LOCAL_DIR
    return model_id


class Reranker:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None,
                 batch: int = 16, max_length: int = 512) -> None:
        self.model_id = model_id
        self.batch = batch
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        path = resolve_model_path(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, torch_dtype=dtype).to(self.device).eval()

    @torch.inference_mode()
    def score(self, query: str, passages: list[str]) -> list[float]:
        """返回每条 passage 与 query 的相关性（sigmoid 后的 [0,1]，同 query 内可比）。"""
        if not passages:
            return []
        out: list[float] = []
        for i in range(0, len(passages), self.batch):
            block = passages[i: i + self.batch]
            enc = self.tokenizer(
                [query] * len(block), block,
                padding=True, truncation="only_second",
                max_length=self.max_length, return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits.view(-1)
            out.extend(nn.functional.sigmoid(logits.float()).cpu().tolist())
        return out

    def rank(self, query: str, hits: list[dict], top_n: int = 5) -> list[dict]:
        """给候选打 rerank 分并按分排序，返回前 top_n。"""
        scores = self.score(query, [h["text"] for h in hits])
        ranked = sorted(zip(hits, scores, strict=True),
                        key=lambda x: x[1], reverse=True)
        return [{**h, "rerank_score": s} for h, s in ranked[:top_n]], \
               [s for _, s in ranked]


_default: Reranker | None = None


def get_reranker(**kwargs) -> Reranker:
    global _default
    if _default is None:
        _default = Reranker(**kwargs)
    return _default


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    q = "Pod 驱逐的触发条件"
    docs = ["节点压力驱逐会在资源不足时驱逐 Pod。", "今天天气不错。"]
    r = Reranker()
    print(list(zip(docs, r.score(q, docs), strict=True)))
