import numpy as np
import scipy.stats as stats

if __name__=="__main__":
    # 次品率
    p_nominal = 0.10

    confidence_reject = 0.95  # 拒收信度
    confidence_accept = 0.90  # 接收信度

    # Z值对应的临界值
    z_reject = stats.norm.ppf(confidence_reject)  # 95拒收Z
    z_accept = stats.norm.ppf(1 - confidence_accept)  # 90%拒收Z

    tolerance = 0.01  # ±1%的浮动


    # 随机抽样
    def perform_test(n_samples, p_nominal, z_reject=None, z_accept=None, num_trials=10000, fluctuation=0.01):
        reject_count = 0
        accept_count = 0

        for _ in range(num_trials):

            # 浮动
            p_fluctuated = p_nominal + np.random.uniform(-fluctuation, fluctuation)
            p_fluctuated = max(0, min(1, p_fluctuated))  # 确保次品率在 [0, 1] 范围内

            # 次品浮动率
            defective_samples = np.random.binomial(n_samples, p_fluctuated)

            # 样本次品率
            p_sample = defective_samples / n_samples

            # 拒收
            if z_reject is not None:
                z_value_reject = (p_sample - p_nominal) / np.sqrt(p_nominal * (1 - p_nominal) / n_samples)
                if z_value_reject > z_reject:
                    reject_count += 1

            # 接收
            if z_accept is not None:
                z_value_accept = (p_sample - p_nominal) / np.sqrt(p_nominal * (1 - p_nominal) / n_samples)
                if z_value_accept < z_accept:
                    accept_count += 1

        return reject_count, accept_count


    # 接受
    def find_sample_size_reject(p_nominal, z_reject, min_n=10, max_n=200, step=1, num_trials=10000, tolerance=0.01,
                                fluctuation=0.01):
        sample_sizes = []

        for n_samples in range(min_n, max_n, step):
            reject_count, _ = perform_test(n_samples, p_nominal, z_reject=z_reject, z_accept=None,
                                           num_trials=num_trials,
                                           fluctuation=fluctuation)

            reject_rate = reject_count / num_trials

            print(f"样本量: {n_samples}, 拒收比例: {reject_rate:.4f}")

            # 样本
            if abs(reject_rate - 0.05) <= tolerance:
                sample_sizes.append(n_samples)

            # 10个取均值
            if len(sample_sizes) >= 10:
                avg_sample_size = np.mean(sample_sizes)
                print(f"满足拒收条件的样本量为: {sample_sizes}")
                print(f"最优样本量的平均值为: {avg_sample_size}")
                return avg_sample_size

        print("未找到足够的样本量满足拒收条件。")
        return None


    # 接收
    def find_optimal_sample_size(p_nominal, z_accept, min_n=10, max_n=200, step=1, num_trials=10000, tolerance=0.01):
        sample_sizes = []

        for n_samples in range(min_n, max_n, step):
            _, accept_count = perform_test(n_samples, p_nominal, z_accept=z_accept, num_trials=num_trials)

            accept_rate = accept_count / num_trials

            print(f"样本量: {n_samples}, 接收比例: {1-accept_rate:.4f}")

            # 检查浮动
            if abs(accept_rate - 0.10) <= tolerance:
                sample_sizes.append(n_samples)

            # 当找到10个符合条件的样本量时，取平均值
            if len(sample_sizes) >= 10:
                avg_sample_size = np.mean(sample_sizes)
                print(f"满足接收条件的样本量为: {sample_sizes}")
                print(f"最优样本量的平均值为: {avg_sample_size}")
                return avg_sample_size

        print("未找到足够的样本量满足接收条件。")
        return None


    optimal_sample_size_reject = find_sample_size_reject(p_nominal, z_reject)
    optimal_sample_size_accept = find_optimal_sample_size(p_nominal, z_accept)
