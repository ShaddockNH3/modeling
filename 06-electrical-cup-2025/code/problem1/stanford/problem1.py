# problem1.py

import numpy as np
import pandas as pd

# --- 宇宙常数与默认参数设定 ---
G_sc = 1367  # 太阳常数 (W/m^2)
G_STC = 1000 # 标准测试条件下的辐照强度 (W/m^2)
RHO_G_DEFAULT = 0.2 # 默认地面反射率

# 默认的晴空大气透明度
TAU_B_DEFAULT = 0.70 # 直射辐射的经验透射系数
TAU_D_DEFAULT = 0.15 # 散射辐射的经验透射系数

def calculate_declination_angle(df_column_dateN):
    """
    计算太阳赤纬角 (δ)，单位是度。
    批量处理DataFrame的dateN列。

    参数:
    df_column_dateN (pd.Series): 一年中的第几天 (n)。

    返回:
    pd.Series: 太阳赤纬角 (δ)，单位是度。
    """
    n = df_column_dateN
    # 公式：δ = 23.45 * sin(radians(360 * (284 + n) / 365))
    angle_in_degrees = 360.0 * (284.0 + n) / 365.0
    delta_degrees = 23.45 * np.sin(np.radians(angle_in_degrees))
    # 赤纬角
    return delta_degrees

def calculate_equation_of_time(df_column_dateN):
    """
    计算均时差 (Et)，单位是分钟。
    批量处理DataFrame的dateN列。

    参数:
    df_column_dateN (pd.Series): 一年中的第几天 (n)。

    返回:
    pd.Series: 均时差 (Et)，单位是分钟。
    """
    n = df_column_dateN
    # B = (n-1) * 360/365 (in degrees)
    B_deg = (n - 1.0) * 360.0 / 365.0
    B_rad = np.radians(B_deg) # 转换为弧度给sin/cos用
    
    Et_minutes = 229.18 * (0.000075 + 0.001868 * np.cos(B_rad) - 0.032077 * np.sin(B_rad) \
                           - 0.014615 * np.cos(2 * B_rad) - 0.040849 * np.sin(2 * B_rad))
    # 均时差！
    return Et_minutes

def calculate_hour_angle(df_column_local_time_hour, df_column_Et_minutes, df_column_longitude_deg, df_column_std_meridian_deg):
    """
    计算时角 (ω)，单位是度。
    批量处理相关DataFrame列。

    参数:
    df_column_local_time_hour (pd.Series): 本地标准时间的小时部分
    df_column_Et_minutes (pd.Series): 均时差 (分钟)。
    df_column_longitude_deg (pd.Series): 观测点经度 (度)。
    df_column_std_meridian_deg (pd.Series or float): 观测点所在时区的标准经线 (度)。
                                                 (例如，北京时间UTC+8，标准经线是120度东经)
                                                 如果所有数据点都在一个时区，这里可以是一个固定值。

    返回:
    pd.Series: 时角 (ω)，单位是度。
    """
    # 真太阳时 (LST) 计算，单位：小时
    # LST = 本地标准时间 + Et/60 + (标准经线 - 实际经度)*4分钟/60转小时
    # (标准经线 - 实际经度)*4分钟 这个修正项，表示经度每偏一度，时间差4分钟
    longitude_correction_hours = (df_column_std_meridian_deg - df_column_longitude_deg) * 4.0 / 60.0
    lst_hours = df_column_local_time_hour + df_column_Et_minutes / 60.0 + longitude_correction_hours
    
    # 时角 (ω)，正午为0，下午为正，上午为负
    omega_degrees = (lst_hours - 12.0) * 15.0
    # 时角！
    return omega_degrees

def calculate_solar_altitude_angle(df_column_latitude_deg, df_column_delta_deg, df_column_omega_deg):
    """
    计算太阳高度角 (αs)，单位是度。
    批量处理相关DataFrame列。

    参数:
    df_column_latitude_deg (pd.Series): 纬度 (φ)，单位度。
    df_column_delta_deg (pd.Series): 赤纬角 (δ)，单位度。
    df_column_omega_deg (pd.Series): 时角 (ω)，单位度。

    返回:
    pd.Series: 太阳高度角 (αs)，单位度。
    """
    phi_rad = np.radians(df_column_latitude_deg)
    delta_rad = np.radians(df_column_delta_deg)
    omega_rad = np.radians(df_column_omega_deg)
    
    sin_alpha_s = np.sin(phi_rad) * np.sin(delta_rad) + \
                  np.cos(phi_rad) * np.cos(delta_rad) * np.cos(omega_rad)
    
    # arcsin的结果是弧度，再转为度
    alpha_s_rad = np.arcsin(np.clip(sin_alpha_s, -1.0, 1.0)) # clip确保值在-1到1之间，避免arcsin报错
    alpha_s_degrees = np.degrees(alpha_s_rad)
    
    # 太阳多高
    return alpha_s_degrees

def calculate_solar_azimuth_angle(df_column_latitude_deg, df_column_delta_deg, df_column_alpha_s_deg, df_column_omega_deg):
    """
    计算太阳方位角 (γs)，单位是度。
    (定义：正南为0度，东负西正，适用于北半球)
    批量处理相关DataFrame列。

    参数:
    df_column_latitude_deg (pd.Series): 纬度 (φ)，单位度。
    df_column_delta_deg (pd.Series): 赤纬角 (δ)，单位度。
    df_column_alpha_s_deg (pd.Series): 太阳高度角 (αs)，单位度。
    df_column_omega_deg (pd.Series): 时角 (ω)，单位度。

    返回:
    pd.Series: 太阳方位角 (γs)，单位度。
    """
    phi_rad = np.radians(df_column_latitude_deg)
    delta_rad = np.radians(df_column_delta_deg)
    alpha_s_rad = np.radians(df_column_alpha_s_deg)
    
    cos_gamma_s_numerator = np.sin(alpha_s_rad) * np.sin(phi_rad) - np.sin(delta_rad)
    cos_gamma_s_denominator = np.cos(alpha_s_rad) * np.cos(phi_rad)
    
    # 避免除以0的情况 (当太阳在天顶或地平线时，分母可能接近0)
    # 当 alpha_s 接近90度 (天顶) 或 0度 (地平线) 时，方位角定义可能不稳定或无意义
    # 我们这里用一个很小的值来避免直接除以0的错误
    cos_gamma_s = np.divide(cos_gamma_s_numerator, cos_gamma_s_denominator, 
                            out=np.zeros_like(cos_gamma_s_numerator), 
                            where=np.abs(cos_gamma_s_denominator) > 1e-9) # 仅在分母不为0时计算
    
    gamma_s_rad_abs = np.arccos(np.clip(cos_gamma_s, -1.0, 1.0)) # clip确保值在-1到1之间
    gamma_s_degrees_abs = np.degrees(gamma_s_rad_abs)
    
    # 根据时角ω的符号判断方位角的符号 (东负西正)
    gamma_s_degrees = np.where(df_column_omega_deg < 0, -gamma_s_degrees_abs, gamma_s_degrees_abs)
    
    # 特殊处理：当太阳高度角 <=0 时，方位角无意义，可以设为 NaN 或 0
    gamma_s_degrees = np.where(df_column_alpha_s_deg <= 0, np.nan, gamma_s_degrees)

    # 太阳在哪个方向
    return gamma_s_degrees

def calculate_extraterrestrial_normal_irradiance(df_column_dateN):
    """
    计算大气外层法向太阳辐射 (Gon)，单位是 W/m^2。
    批量处理DataFrame的dateN列。

    参数:
    df_column_dateN (pd.Series): 一年中的第几天 (n)。

    返回:
    pd.Series: 大气外层法向太阳辐射 (Gon)，单位 W/m^2。
    """
    n = df_column_dateN
    gon = G_sc * (1 + 0.033 * np.cos(np.radians(360.0 * n / 365.0)))
    # 原始能量！
    return gon

def calculate_clear_sky_irradiances(df_column_Gon, df_column_alpha_s_deg, tau_b=TAU_B_DEFAULT, tau_d=TAU_D_DEFAULT):
    """
    估算晴空条件下的法向直接辐射(Gcnb)和水平面散射辐射(Gcdh)。
    以及水平面总辐射(Gch)。
    这是一个简化的模型，tau_b 和 tau_d 是经验系数。

    参数:
    df_column_Gon (pd.Series): 大气外层法向太阳辐射 (W/m^2)。
    df_column_alpha_s_deg (pd.Series): 太阳高度角 (度)。
    tau_b (float): 直射辐射的经验透射系数。
    tau_d (float): 散射辐射的经验透射系数 (用于G_on * sin(alpha_s) 部分)。

    返回:
    tuple: (Gcnb_series, Gcdh_series, Gch_series)
           Gcnb: 法向直接辐射 (W/m^2)
           Gcdh: 水平面散射辐射 (W/m^2)
           Gch: 水平面总辐射 (W/m^2)
    """
    alpha_s_rad = np.radians(df_column_alpha_s_deg)
    sin_alpha_s = np.sin(alpha_s_rad)
    
    # 太阳在地平线以下时，辐射为0
    is_sun_up = df_column_alpha_s_deg > 0
    
    Gcnb = df_column_Gon * tau_b * is_sun_up
    
    # Gcdh ≈ Gon * sin(αs) * τd  (基于题目给的简化思路)
    # 注意: 这里的 Gon * sin(αs) 是大气外层水平面辐射
    Gcdh = df_column_Gon * sin_alpha_s * tau_d * is_sun_up
    Gcdh = np.maximum(0, Gcdh) # 确保非负

    # Gch = Gcnb * sin(αs) + Gcdh
    Gch = Gcnb * sin_alpha_s + Gcdh
    Gch = np.maximum(0, Gch * is_sun_up) # 确保非负且太阳升起时才有
    
    # 地面上的晴空阳光分量！
    return Gcnb, Gcdh, Gch

def calculate_poa_irradiance(df_column_Gcnb, df_column_Gcdh, df_column_Gch, 
                             df_column_alpha_s_deg, df_column_gamma_s_deg, 
                             df_column_panel_tilt_beta_deg, df_column_panel_azimuth_gamma_deg, 
                             rho_g=RHO_G_DEFAULT):
    """
    计算到达倾斜光伏板的总辐射 (GT - POA Irradiance)，单位 W/m^2。
    批量处理相关DataFrame列。

    参数:
    df_column_Gcnb (pd.Series): 法向直接辐射 (W/m^2)。
    df_column_Gcdh (pd.Series): 水平面散射辐射 (W/m^2)。
    df_column_Gch (pd.Series): 水平面总辐射 (W/m^2)。
    df_column_alpha_s_deg (pd.Series): 太阳高度角 (度)。
    df_column_gamma_s_deg (pd.Series): 太阳方位角 (度)。
    df_column_panel_tilt_beta_deg (pd.Series or float): 光伏板倾角 (β)，单位度。
    df_column_panel_azimuth_gamma_deg (pd.Series or float): 光伏板方位角 (γ)，单位度。
    rho_g (float): 地面反射率。

    返回:
    pd.Series: 倾斜面总辐射 (GT)，单位 W/m^2。
    """
    alpha_s_rad = np.radians(df_column_alpha_s_deg)
    gamma_s_rad = np.radians(df_column_gamma_s_deg)
    beta_rad = np.radians(df_column_panel_tilt_beta_deg)
    panel_gamma_rad = np.radians(df_column_panel_azimuth_gamma_deg)
    
    # 计算入射角余弦 cos(θ)
    cos_theta = np.sin(alpha_s_rad) * np.cos(beta_rad) + \
                np.cos(alpha_s_rad) * np.sin(beta_rad) * np.cos(gamma_s_rad - panel_gamma_rad)
    cos_theta = np.maximum(0, cos_theta) # 确保非负，太阳在板子背面则为0
    
    # 太阳在地平线以下或入射角>90度时，直接辐射为0
    is_sun_up_on_panel = (df_column_alpha_s_deg > 0) & (cos_theta > 1e-6) # 加个小阈值避免浮点问题

    # 倾斜面直接辐射 (GbT)
    GbT = df_column_Gcnb * cos_theta * is_sun_up_on_panel
    
    # 倾斜面天空散射辐射 (GdT) - Liu & Jordan 各向同性模型
    GdT = df_column_Gcdh * (1 + np.cos(beta_rad)) / 2.0 * (df_column_alpha_s_deg > 0) # 仅当太阳升起
    
    # 倾斜面地面反射辐射 (GgT)
    GgT = df_column_Gch * rho_g * (1 - np.cos(beta_rad)) / 2.0 * (df_column_alpha_s_deg > 0) # 仅当太阳升起
    
    # 倾斜面总辐射 (GT)
    GT = GbT + GdT + GgT
    GT = np.maximum(0, GT) # 确保最终辐射非负

    # 光伏板实际感受到的阳光强度
    return GT

def calculate_theoretical_power(df_column_GT_poa, df_column_P_install):
    """
    计算理论可发功率 (P_theoretical)，单位与P_install一致。
    批量处理相关DataFrame列。

    参数:
    df_column_GT_poa (pd.Series): 倾斜面总辐射 (GT)，单位 W/m^2。
    df_column_P_install (pd.Series or float): 电站装机容量 (单位例如 W 或 kW 或 MW)。

    返回:
    pd.Series: 理论可发功率 (P_theoretical)，单位与P_install一致。
    """
    # P_theoretical = P_install * (GT / G_STC)
    # 注意 P_install 的单位，如果 P_install 是 MW，而 GT 是 W/m^2, G_STC 是 W/m^2，
    # 那么 P_theoretical 也会是 MW。
    P_theoretical = df_column_P_install * (df_column_GT_poa / G_STC) / 1000000
    
    # 理论功率不应超过装机容量 (作为一种简单的上限约束)
    # 并且确保非负
    P_theoretical = np.clip(P_theoretical, 0, df_column_P_install)
    
    # 电站理想中的发电量
    return P_theoretical

# --- 主协调函数 ---
def run_problem1_calculations(df, 
                              dateN_col='dateN', 
                              latitude_col='Dimensions', 
                              longitude_col='longitude',
                              panel_tilt_col='beta',
                              panel_azimuth_col='gamma',
                              p_install_col='P_install',
                              local_time_hour_col='local_time_hour_of_day', # 需要根据 'date' 列创建这一列
                              std_meridian_deg=120.0, # 假设一个标准经线，比如中国东八区120度
                              tau_b=TAU_B_DEFAULT,
                              tau_d=TAU_D_DEFAULT,
                              rho_g=RHO_G_DEFAULT
                             ):
    """
    执行问题一的所有计算步骤，并将中间结果和最终理论功率添加到DataFrame中。

    参数:
    df (pd.DataFrame): 包含所需输入数据的DataFrame。
                       必须包含以下列名 (或通过参数指定列名):
                       - dateN_col: 一年中的第几天 (n)
                       - latitude_col: 纬度 (φ)，度
                       - longitude_col: 经度 (λ)，度 (如果缺失会按0处理，提前填充)
                       - panel_tilt_col: 光伏板倾角 (β)，度
                       - panel_azimuth_col: 光伏板方位角 (γ)，度 (如果缺失会按0处理，提前填充)
                       - p_install_col: 装机容量 (P_install)
                       - local_time_hour_col: 本地标准时间的小时值 (0-23.99)
    std_meridian_deg (float): 时区标准经线，度。
    tau_b, tau_d, rho_g (float): 大气透明度及地面反射率参数。


    返回:
    pd.DataFrame: 增加了所有计算列（包括最终的 'P_theoretical'）的原始DataFrame。
                  新增列名示例: 'delta_deg', 'Et_minutes', 'omega_deg', 'alpha_s_deg', 
                               'gamma_s_deg', 'Gon_Wm2', 'Gcnb_Wm2', 'Gcdh_Wm2', 
                               'Gch_Wm2', 'GT_poa_Wm2', 'P_theoretical'
    """
    # 确保经度和面板方位角缺失时按0处理 
    # df[longitude_col] = df[longitude_col].fillna(0)
    # df[panel_azimuth_col] = df[panel_azimuth_col].fillna(0)

    # 0 时间与基础角度换算
    df['delta_deg'] = calculate_declination_angle(df[dateN_col])
    df['Et_minutes'] = calculate_equation_of_time(df[dateN_col])
    df['omega_deg'] = calculate_hour_angle(df[local_time_hour_col], df['Et_minutes'], df[longitude_col], std_meridian_deg)
    
    # 1 太阳在天空中的位置
    df['alpha_s_deg'] = calculate_solar_altitude_angle(df[latitude_col], df['delta_deg'], df['omega_deg'])
    df['gamma_s_deg'] = calculate_solar_azimuth_angle(df[latitude_col], df['delta_deg'], df['alpha_s_deg'], df['omega_deg'])
    
    # 2 晴空下的太阳辐射强度
    df['Gon_Wm2'] = calculate_extraterrestrial_normal_irradiance(df[dateN_col])
    df['Gcnb_Wm2'], df['Gcdh_Wm2'], df['Gch_Wm2'] = calculate_clear_sky_irradiances(
        df['Gon_Wm2'], df['alpha_s_deg'], tau_b=tau_b, tau_d=tau_d
    )
    
    # 3 阳光洒在倾斜的光伏板上
    df['GT_poa_Wm2'] = calculate_poa_irradiance(
        df['Gcnb_Wm2'], df['Gcdh_Wm2'], df['Gch_Wm2'],
        df['alpha_s_deg'], df['gamma_s_deg'],
        df[panel_tilt_col], df[panel_azimuth_col],
        rho_g=rho_g
    )
    
    # 4 理论发电功率的诞生
    df['p_logic'] = calculate_theoretical_power(df['GT_poa_Wm2'], df[p_install_col])
    
    print("DataFrame已经更新！")
    return df
    
def helloworld():
  print("Hello World!")

if __name__ == "__main__":
    try:
        df1 = pd.read_csv("testproblem1.csv")
        # 确保 'local_time_hour_of_day' 存在，如果它是由 'date' 列生成的
        # 例如: df1['local_time_hour_of_day'] = pd.to_datetime(df1['date']).dt.hour + pd.to_datetime(df1['date']).dt.minute / 60.0
        # 确保所有需要的输入列都存在于 df1 中

        # 调用计算函数 (假设 std_meridian_deg 等参数使用默认值)
        df_calculated = run_problem1_calculations(df1.copy()) # 使用 .copy() 避免 SettingWithCopyWarning
        
        # 保存包含计算结果的DataFrame到新的Excel文件
        df_calculated.to_csv("testproblem1_with_calculations.csv", index=False)
        print("\n已将计算结果保存到 testproblem1_with_calculations.csv")

    except FileNotFoundError:
        print(f"找不到 testproblem1.csv 文件，请检查文件路径和名称")
    except KeyError as e:
        print(f"DataFrame中好像缺少了必要的列: {e}，请检查Excel文件的列名是否与代码期望的一致")
    except Exception as e:
        print(f"发生了一个意料之外的错误：{e}")