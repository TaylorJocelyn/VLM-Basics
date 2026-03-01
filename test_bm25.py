import math
from collections import Counter


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_len = [len(doc) for doc in docs]  # 文档的长度
        self.avgdl = sum(self.doc_len) / len(docs)  # 文档的平均长度
        self.doc_freqs = []  # 词频
        self.idf = {}  # 逆文档频率
        self.initialize()

    def initialize(self):
        """初始化方法，计算所有词的逆文档频率"""
        df = {}  # 不同文档每个词的词频
        for doc in self.docs:
            self.doc_freqs.append(Counter(doc))
            for word in set(doc):
                df[word] = df.get(word, 0) + 1
        # 计算每个词的IDF值
        for word, freq in df.items():
            self.idf[word] = math.log((len(self.docs) - freq + 0.5) / (freq + 0.5) + 1)

    def score(self, doc_idx, query):
        """计算文档与查询的BM25得分"""
        score = 0.0
        for word in query:
            if word in self.doc_freqs[doc_idx]:
                freq = self.doc_freqs[doc_idx][word]
                # 应用BM25计算公式
                numerator = self.idf[word] * freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * self.doc_len[doc_idx] / self.avgdl)
                score += numerator / denominator
        return score

    def get_scores(self, query):
        """计算查询与所有文档的相关性得分"""
        return [self.score(i, query) for i in range(len(self.docs))]


docs = [
    ["猫", "是", "一种", "可爱", "的", "动物", "喜欢", "抓", "老鼠"],
    ["狗", "是", "人类", "的", "好朋友", "喜欢", "追", "猫"],
    ["老鼠", "是", "一种", "小型", "啮齿动物", "猫", "喜欢", "抓", "它们"]
]
query = ["猫", "喜欢", "抓", "什么", "动物"]
bm25 = BM25(docs)
scores = bm25.get_scores(query)
for i, score in enumerate(scores):
    print(f"document {i + 1} BM25 score: {score:.4f}")
most_relevant = scores.index(max(scores))
print(f"\nmost relevant document{most_relevant + 1}: {' '.join(docs[most_relevant])}")
