from __future__ import annotations

import logging
import re

import jieba


jieba.setLogLevel(logging.ERROR)

_TOKEN_PATTERN = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff]+|[a-z0-9]+(?:[._+-][a-z0-9]+)*",
    re.IGNORECASE,
)


def tokenize_text(text: str) -> list[str]:
    """对中英文文本做稳定的小写分词，供 BM25 索引和查询共用。"""

    tokens: list[str] = []

    for match in _TOKEN_PATTERN.finditer(text):
        segment = match.group(0)

        if segment[0].isascii():
            tokens.append(segment.lower())
            continue

        for word in jieba.cut(segment, cut_all=False, HMM=False):
            token = word.lower().strip()
            if token:
                tokens.append(token)

    return tokens
