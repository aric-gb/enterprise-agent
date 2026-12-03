from __future__ import annotations

import math

from app.llm.embedding_client import get_embedding_client


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    return dot / (left_norm * right_norm)


def main() -> None:
    texts = [
        "VPN 登录失败，动态验证码无法通过",
        "远程接入时无法完成身份认证",
        "企业邮箱已经达到容量上限",
    ]

    client = get_embedding_client()
    vectors = client.embed_texts(texts)

    print(f"model={client.model}")
    print(f"vector_count={len(vectors)}")
    print(f"dimensions={[len(vector) for vector in vectors]}")

    vpn_vs_remote = cosine_similarity(vectors[0], vectors[1])
    vpn_vs_email = cosine_similarity(vectors[0], vectors[2])

    print(f"vpn_vs_remote={vpn_vs_remote:.4f}")
    print(f"vpn_vs_email={vpn_vs_email:.4f}")

    if vpn_vs_remote <= vpn_vs_email:
        raise ValueError("Embedding 语义关系检查失败")

    print("embedding_client_check=passed")


if __name__ == "__main__":
    main()
