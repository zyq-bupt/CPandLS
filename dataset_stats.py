import numpy as np
# 放在 dataset_stats.py 顶部或合适位置
import math
import numpy as np

def _log_C(n, k):
    # log C(n,k) = lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)
    return math.lgamma(n+1) - math.lgamma(k+1) - math.lgamma(n-k+1)

def _log_binom_cdf_half(k, n):
    """
    返回 P[X <= k] 的对数，其中 X ~ Binom(n, 0.5)
    通过 log-sum-exp 计算，避免溢出。
    注意：当 k 很大时，这个循环会变慢；后面有正态近似分支避免。
    """
    if k < 0:
        return -math.inf
    if k >= n:
        return 0.0  # log(1)
    logs = np.fromiter((_log_C(n, i) for i in range(k+1)), dtype=float, count=k+1)
    m = logs.max()
    # log( sum_i exp(logs_i) ) + 常数项 - n*log(2)
    return math.log(np.exp(logs - m).sum()) + m - n * math.log(2.0)

def _binom_cdf_half(k, n):
    # 安全从对数域回到实数
    return math.exp(_log_binom_cdf_half(k, n))

def binom_sign_test_p_two_sided(k_pos, n, use_normal_threshold=5000):
    """
    精确二项（双侧）或正态近似（大样本）：
      p_two_sided = 2 * min( BinomCDF(k_pos; n, 0.5), 1 - BinomCDF(k_pos-1; n, 0.5) )
    """
    # 大样本时用正态近似（含连续性校正），避免 O(n) 级循环
    if n >= use_normal_threshold:
        # Z = (k - n/2) / sqrt(n/4)
        # 双侧 p ≈ 2 * (1 - Phi(|Z|))，连续性校正：k -> k - 0.5 * sign(k - n/2)
        mu = n * 0.5
        sigma = math.sqrt(n * 0.5 * 0.5)
        # 连续性校正
        delta = -0.5 if k_pos < mu else (0.5 if k_pos > mu else 0.0)
        z = (k_pos + delta - mu) / sigma
        # 双侧
        # 2*(1 - Phi(|z|)) = erfc(|z|/sqrt(2))
        p_two = math.erfc(abs(z) / math.sqrt(2.0))
        return min(1.0, max(0.0, p_two))

    # 精确计算（对数域）
    # 左尾：P[X <= k_pos]
    log_left = _log_binom_cdf_half(k_pos, n)
    # 右尾：P[X >= k_pos] = 1 - P[X <= k_pos-1]
    log_right_comp = _log_binom_cdf_half(k_pos - 1, n)
    # 右尾 = log(1 - exp(log_right_comp))，在对数域要小心数值稳定
    # 如果右尾很小，用近似；否则回到实数域计算差值
    left = math.exp(log_left)
    right = 1.0 - math.exp(log_right_comp)
    p_two = 2.0 * min(left, right)
    return min(1.0, max(0.0, p_two))


def col_distribution(M):
    '''
    这是在把矩阵按“列”做归一化，得到一份“列和占比”的分布。逐行解释：

    col_sum = M.sum(axis=0)
    沿着行方向求和，得到每一列的列和（形状是列数那一维）。

    total = col_sum.sum()
    所有元素总和（即整个矩阵元素之和）。

    if total == 0: return None
    全零矩阵（或总和为 0）时返回 None，方便调用方跳过。

    p = col_sum / total
    把每一列的和除以总和，得到各列所占比例；p 的每个元素 ∈ [0,1]，且 p.sum() == 1。

    return p
    返回列分布（一维数组，长度=列数，dtype 浮点）。
    '''
    M = np.asarray(M, dtype=np.uint8)
    col_sum = M.sum(axis=0)
    total = col_sum.sum()
    if total == 0:
        return None  # 全零：返回 None 以便跳过
    p = col_sum / total
    return p

def center_of_mass(p):
    '''
    这是在计算一维分布的“质心”（期望位置），但前提是 p 的和为 1。
    质量越集中在高索引处，质心越靠右。
    
    例如：
    p = [0, 0, 0.1, 0.2, 0.7]（已归一化）
    质心 = 2*0.1 + 3*0.2 + 4*0.7 = 0.2 + 0.6 + 2.8 = 3.6
    
    p = [0.2, 0.2, 0.2, 0.2, 0.2]
    质心 = (0+1+2+3+4)*0.2 = 10*0.2 = 2.0
    '''

    idx = np.arange(p.size, dtype=float)
    return float((idx * p).sum())

def emd_1d(p, q):
    '''
    这是 1D Earth Mover’s Distance（EMD，亦即 1-Wasserstein 距离）的离散实现：把两个分布的累积分布函数（CDF）之差取 L1 范数。直觉上是：把 p 的质量搬到 q 上，需要搬动的“总工作量”。
    '''
    # 1D EMD = L1 norm of CDF difference
    cdf_p = np.cumsum(p)
    cdf_q = np.cumsum(q)
    return float(np.abs(cdf_p - cdf_q).sum())

def left_right_mass(p, center_idx=None):
    '''
    这是在把一维分布 p 按某个“中心位置”切成左右两部分并求各自质量（概率和）。
    注意：这里的左右的区分是按照层数的1/2处区分的。左边是浅层，右边是深层。
    '''
    W = p.size
    if center_idx is None:
        center_idx = (W - 1) / 2.0
    # 把中心落在左边的都算“左”
    mask_left = np.arange(W) <= center_idx
    L = float(p[mask_left].sum())
    R = 1.0 - L
    return L, R

def sample_stats(A, B):
    pA = col_distribution(A)
    pB = col_distribution(B)
    if pA is None or pB is None:
        return None  # 跳过全零情况
    W = pA.size
    muA = center_of_mass(pA)
    muB = center_of_mass(pB)
    delta = (muB - muA) / (W - 1)  # 归一化位移 ∈ [-1,1]

    LA, RA = left_right_mass(pA)
    LB, RB = left_right_mass(pB)
    right_mass_diff = RB - RA  # B 的右侧质量 - A 的右侧质量

    emd = emd_1d(pA, pB)
    # KS（可选）
    ks = float(np.max(np.abs(np.cumsum(pA) - np.cumsum(pB))))

    return {
        "delta_center": delta,
        "right_mass_diff": right_mass_diff,
        "emd_1d": emd,
        "ks": ks,
        "valid": True
    }

def dataset_stats(pairs):
    rows = []
    for (A, B) in pairs:
        s = sample_stats(A, B)
        if s is not None:
            rows.append(s)
    if not rows:
        raise ValueError("所有样本都为全零或无效，无法统计。")

    # 汇总
    def col(name): return np.array([r[name] for r in rows], dtype=float)

    delta = col("delta_center")
    right = col("right_mass_diff")
    emd = col("emd_1d")
    ks = col("ks")

    # 符号检验（针对 delta 是否 > 0）
    k_pos = int((delta > 0).sum())
    n = delta.size
    # 计算双侧 p 值（精确二项，手写简化：用累积和 * 2，截断到 1）
    p_value_two_sided = binom_sign_test_p_two_sided(k_pos, n)

    summary = {
        "n_effective": int(n),
        "delta_center_mean": float(delta.mean()),
        "delta_center_median": float(np.median(delta)),
        "delta_center_pos_ratio": float(k_pos / n),
        "sign_test_p_two_sided": p_value_two_sided,
        "emd_mean": float(emd.mean()),
        "ks_mean": float(ks.mean()),
        "right_mass_diff_mean": float(right.mean())
    }
    return rows, summary






import numpy as np

# ===== 你已有的函数（假设已存在） =====
# col_distribution(M), center_of_mass(p), sample_stats(A,B), dataset_stats(pairs)
# 若没定义 normalized EMD，可用下面这行在需要时添加：
def normalized_emd_1d(p, q):
    cdf_p = np.cumsum(p); cdf_q = np.cumsum(q)
    W = p.size
    return float(np.abs(cdf_p - cdf_q).sum()) / (W - 1) if W > 1 else 0.0

# ===== 工具函数：分位点位置（基于列CDF） =====
def quantile_position_from_distribution(p, q=0.5):
    """
    返回分位点在列索引上的位置（可为浮点），通过CDF与q的线性插值获得。
    """
    cdf = np.cumsum(p)
    idx = np.searchsorted(cdf, q, side="left")
    if idx == 0:
        return 0.0
    if idx >= p.size:
        return float(p.size - 1)
    # 线性插值：在 [idx-1, idx] 之间
    prev_cdf = cdf[idx-1]
    denom = max(cdf[idx] - prev_cdf, 1e-12)
    frac = (q - prev_cdf) / denom
    return (idx - 1) + float(frac)

def quantile_delta(A, B, q=0.5):
    pA = col_distribution(A); pB = col_distribution(B)
    if pA is None or pB is None:
        return None
    W = pA.size
    posA = quantile_position_from_distribution(pA, q)
    posB = quantile_position_from_distribution(pB, q)
    return (posB - posA) / (W - 1) if W > 1 else 0.0  # 归一化到 [-1,1]

def quantile_deltas_dataset(pairs, quantiles=(0.5,)):
    """
    返回 {q: np.ndarray of deltas}，跳过无效样本。
    """
    out = {q: [] for q in quantiles}
    for (A, B) in pairs:
        for q in quantiles:
            d = quantile_delta(A, B, q)
            if d is not None:
                out[q].append(d)
    for q in quantiles:
        out[q] = np.array(out[q], dtype=float)
    return out

# ===== Bootstrap CI（双侧，默认95%） =====
def bootstrap_ci_mean(x, n_boot=10000, alpha=0.05, seed=0):
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    n = len(x)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = np.mean(x[idx])
    lo = np.quantile(boots, alpha/2)
    hi = np.quantile(boots, 1 - alpha/2)
    return float(lo), float(hi)

# ===== 符号检验（双侧，精确二项） =====
def sign_test_p_two_sided(x):
    x = np.asarray(x, dtype=float)
    pos = int(np.sum(x > 0))
    neg = int(np.sum(x < 0))
    n = pos + neg
    if n == 0:
        return 1.0
    from math import comb
    k = min(pos, neg)
    p_tail = sum(comb(n, i) * (0.5**n) for i in range(0, k+1))
    return min(1.0, 2.0 * p_tail)

# ===== Wilcoxon（若可用SciPy则用，否则回退到符号检验） =====
def wilcoxon_p_or_sign(x):
    try:
        from scipy.stats import wilcoxon
        # zero_method='wilcox' 会自动剔除0差值
        stat, p = wilcoxon(x, zero_method='wilcox', alternative='two-sided', mode='auto')
        return float(p), "wilcoxon"
    except Exception:
        return float(sign_test_p_two_sided(x)), "sign"

# ===== 效应量 =====
def cohens_d_paired(x):
    """
    配对差值的 Cohen's d：mean(diff)/sd(diff)
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.nan
    sd = x.std(ddof=1)
    return float(np.mean(x) / sd) if sd > 0 else np.inf

def wilcoxon_effect_r(x):
    """
    若安装 SciPy，返回 Wilcoxon 的 r = Z / sqrt(n)；否则返回 np.nan
    """
    try:
        import numpy as np
        from scipy.stats import wilcoxon
        x = np.asarray(x, dtype=float)
        # SciPy 从返回的对象里无法直接拿Z，这里用近似：从p反推Z的绝对值
        # 对双侧：p = 2*(1 - Phi(|Z|)) -> |Z| = Phi^{-1}(1 - p/2)
        stat, p = wilcoxon(x, zero_method='wilcox', alternative='two-sided', mode='auto')
        from math import sqrt
        # 反正态CDF
        try:
            from scipy.stats import norm
            z_abs = abs(norm.ppf(p/2))  # 注意：p/2在(0,0.5]
        except Exception:
            return np.nan
        n_eff = np.sum(x != 0)
        if n_eff <= 0:
            return np.nan
        return float(z_abs / np.sqrt(n_eff))
    except Exception:
        return np.nan

# ===== 主分析入口 =====
def analyze_distribution_shift(pairs, quantiles=(0.5, 0.25, 0.75), n_boot=10000, alpha=0.05):
    """
    返回：
      - center: 针对 delta_center 的均值/CI/检验/效应量
      - qd:     针对各分位点delta的统计
    """
    # 先拿你已有的逐样本 delta_center
    rows, _ = dataset_stats(pairs)
    delta_center = np.array([r["delta_center"] for r in rows], dtype=float)

    # bootstrap CI
    lo, hi = bootstrap_ci_mean(delta_center, n_boot=n_boot, alpha=alpha, seed=0)
    p_w, method = wilcoxon_p_or_sign(delta_center)
    p_sign = sign_test_p_two_sided(delta_center)

    center_summary = {
        "n": int(delta_center.size),
        "mean": float(delta_center.mean()),
        "median": float(np.median(delta_center)),
        "mean_bootstrap_CI": (lo, hi),
        "p_value_wilcoxon_or_sign": p_w,
        "test_used": method,  # "wilcoxon" 或 "sign"
        "p_value_sign_test": p_sign,
        "cohens_d_paired": cohens_d_paired(delta_center),
        "wilcoxon_effect_r": wilcoxon_effect_r(delta_center),
        "pos_ratio": float(np.mean(delta_center > 0)),
    }

    # 分位点 delta
    qd_raw = quantile_deltas_dataset(pairs, quantiles=quantiles)
    qd = {}
    for q, arr in qd_raw.items():
        lo_q, hi_q = bootstrap_ci_mean(arr, n_boot=n_boot, alpha=alpha, seed=1)
        p_q, m_q = wilcoxon_p_or_sign(arr)
        qd[q] = {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "mean_bootstrap_CI": (lo_q, hi_q),
            "p_value_wilcoxon_or_sign": p_q,
            "test_used": m_q,
            "p_value_sign_test": sign_test_p_two_sided(arr),
            "cohens_d_paired": cohens_d_paired(arr),
            "wilcoxon_effect_r": wilcoxon_effect_r(arr),
            "pos_ratio": float(np.mean(arr > 0)),
        }

    return {"center": center_summary, "quantile_deltas": qd, "delta_center_array": delta_center, "qd_arrays": qd_raw}

# ===== 可选：快速出图（matplotlib） =====
def quick_plots(delta_center, qd_arrays):
    import matplotlib.pyplot as plt

    # 1) delta_center 直方图
    plt.figure()
    plt.hist(delta_center, bins=30)
    plt.xlabel("delta_center (normalized)")
    plt.ylabel("count")
    plt.title("Histogram of delta_center")
    plt.show()

    # 2) 分位点 delta 的箱线图
    labels = []
    data = []
    for q in sorted(qd_arrays.keys()):
        labels.append(f"q={q}")
        data.append(qd_arrays[q])
    plt.figure()
    plt.boxplot(data, labels=labels, showmeans=True)
    plt.ylabel("normalized delta at quantile")
    plt.title("Quantile-based deltas (boxplot)")
    plt.show()

    # 3) delta_center 的均值及 bootstrap CI（误差条）
    from math import isnan
    lo, hi = bootstrap_ci_mean(delta_center, n_boot=5000, alpha=0.05, seed=2)
    mean_val = float(np.mean(delta_center))
    plt.figure()
    plt.errorbar([0], [mean_val], yerr=[[mean_val - lo], [hi - mean_val]], fmt='o', capsize=5)
    plt.xlim(-1, 1)
    plt.xticks([0], ["delta_center"])
    plt.ylabel("mean ± 95% CI")
    plt.title("Mean delta_center with 95% bootstrap CI")
    plt.show()
