# 本地 ConceptNet 版本
# 需要先: pip install conceptnet-lite
# 首次连接若本地没有 DB，会自动下载/构建(很大)。建议传入已有 conceptnet.db 的路径。

from conceptnet_lite import connect, Label, edges_between

def judge_conceptnet_local(word1, word2, db_path="conceptnet.db"):
    """
    使用本地 conceptnet_lite 数据库判断:
      - isHyp: 是否存在 word1 -> word2 的 /r/IsA 关系
      - isSyn: 是否存在 /r/Synonym 或 /r/SimilarTo 关系（双向）
    """
    # 连接本地数据库(路径可改成你的实际位置)
    connect(db_path)

    # 只取英文标签对应的概念集合（会包含不同词性/义项的多个 concept）
    try:
        c1 = Label.get(text=word1.lower(), language='en').concepts
        c2 = Label.get(text=word2.lower(), language='en').concepts
    except Exception:
        # 任一词找不到时，直接返回 False, False
        return False, False

    # 拉取两边概念之间的所有边（双向，便于同时判断 IsA 与同义/相似）
    edges = list(edges_between(c1, c2, two_way=True))

    # 判断 word1 -> word2 是否存在定向的 IsA
    isHyp = any(
        e.relation.name == 'is_a' and (e.start in c1) and (e.end in c2)
        for e in edges
    )

    # 判断是否存在同义/相似（任意方向）
    isSyn = any(
        e.relation.name in ('synonym')
        for e in edges
    )

    return isHyp, isSyn


if __name__ == "__main__":
    tests = [("dog", "animal"), ("cat", "dog")]
    for a, b in tests:
        hyp, syn = judge_conceptnet_local(a, b)
        print(f"{a} ↔ {b}  | IsA: {hyp}  | Synonym-like: {syn}")

