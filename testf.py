from conceptnet_lite import connect, edges_for

import requests
def judge_conceptnet(word1, word2):
    url = "https://api.conceptnet.io/query"
    rels_to_check = ["/r/IsA", "/r/Synonym", "/r/EquivalentTo", "/r/SimilarTo"]

    params = {
        "start": f"/c/en/{word1.lower()}",
        "end": f"/c/en/{word2.lower()}",
        "limit": 10
    }

    response = requests.get(url, params=params, timeout=10)
    data = response.json()

    # 从结果中提取所有关系类型
    rels = {edge.get("rel", {}).get("@id") for edge in data.get("edges", [])}

    # 判断是否存在上下位/同义关系
    isHyp = "/r/IsA" in rels
    isSyn = any(r in rels for r in ["/r/Synonym", "/r/EquivalentTo", "/r/SimilarTo"])

    return isHyp, isSyn


if __name__ == "__main__":
    tests = [("crash", "accident"), ("head", "boss"), ("car", "automobile")]
    for a, b in tests:
        hyp, syn = judge_conceptnet(a, b)
        print(f"{a} ↔ {b}  | IsA: {hyp}  | Synonym-like: {syn}")
