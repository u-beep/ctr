# 导入核心数据处理与机器学习库
import pandas as pd
import numpy as np
import scipy as sc
import scipy.sparse as sp
from sklearn.utils import check_random_state  # 随机数种子工具
import pylab  # 绘图库
import sys
import time

# 添加XGBoost包装器路径，确保能导入xgboost
sys.path.append('/home/zzhang/Downloads/xgboost/wrapper')
import xgboost as xgb
from joblib import dump, load, Parallel, delayed  # 模型/数据保存加载工具
import utils  # 自定义工具模块（包含路径、函数等配置）
from utils import *

# 从自定义工具模块获取数据路径配置
raw_data_path = utils.raw_data_path  # 原始数据路径
tmp_data_path = utils.tmp_data_path  # 临时数据保存路径

# ===================== 1. 加载原始数据 =====================
# 加载训练集和测试集（ra模式读取避免编码问题）
t0org0 = pd.read_csv(open(raw_data_path + "train", "ra"))
h0org = pd.read_csv(open(raw_data_path + "test", "ra"))

# 如果配置了采样比例（小于1），对训练集进行随机采样（减少数据量加速调试）
if utils.sample_pct < 1.0:
    np.random.seed(999)  # 固定随机种子保证可复现
    r1 = np.random.uniform(0, 1, t0org0.shape[0])  # 生成0-1随机数
    t0org0 = t0org0.ix[r1 < utils.sample_pct, :]  # 按比例筛选数据
    print("testing with small sample of training data, ", t0org0.shape)

# 测试集添加click列（值为0，统一数据结构）
h0org['click'] = 0
# 合并训练集和测试集（方便统一做特征工程）
t0org = pd.concat([t0org0, h0org])
print("finished loading raw data, ", t0org.shape)

# ===================== 2. 构建基础时间/标识特征 =====================
print("to add some basic features ...")
# 从hour字段提取日期（hour格式为：年月日时分，取万位以上为日期）
t0org['day'] = np.round(t0org.hour % 10000 / 100)
# 从hour字段提取小时（取后两位）
t0org['hour1'] = np.round(t0org.hour % 100)
# 构建日时特征（从21日开始的小时数，方便计算相邻小时）
t0org['day_hour'] = (t0org.day.values - 21) * 24 + t0org.hour1.values
# 前一小时、后一小时特征
t0org['day_hour_prev'] = t0org['day_hour'] - 1
t0org['day_hour_next'] = t0org['day_hour'] + 1
# 标识特征：是否为特定app_id（ecad2386），区分app/web场景
t0org['app_or_web'] = 0
t0org.ix[t0org.app_id.values == 'ecad2386', 'app_or_web'] = 1

# 复制数据到新变量，避免修改原数据
t0 = t0org

# 组合特征：app_id + site_id（拼接两个标识特征）
t0['app_site_id'] = np.add(t0.app_id.values, t0.site_id.values)

# ===================== 3. 类别特征编码（单变量） =====================
print("to encode categorical features using mean responses from earlier days -- univariate")
sys.stdout.flush()  # 强制刷新输出

# 自定义函数：基于历史点击均值编码类别特征（app_or_web）
calc_exptv(t0, ['app_or_web'])

# 定义需要均值编码的类别特征列表
exptv_vn_list = ['app_site_id', 'as_domain', 'C14', 'C17', 'C21', 'device_model', 'device_ip', 'device_id', 'dev_ip_aw',
                 'app_site_model', 'site_model', 'app_model', 'dev_id_ip', 'C14_aw', 'C17_aw', 'C21_aw']

# 批量对类别特征进行均值编码
calc_exptv(t0, exptv_vn_list)
# 对app_site_id特征编码并添加计数特征
calc_exptv(t0, ['app_site_id'], add_count=True)

# ===================== 4. 类别特征编码（多变量） =====================
print("to encode categorical features using mean responses from earlier days -- multivariate")
# 定义多变量编码的特征列表
vns = ['app_or_web', 'device_ip', 'app_site_id', 'device_model', 'app_site_model', 'C1', 'C14', 'C17', 'C21',
       'device_type', 'device_conn_type', 'app_site_model_aw', 'dev_ip_app_site']
# 筛选21-31天的数据（核心训练区间），仅保留目标特征列
dftv = t0.ix[np.logical_and(t0.day.values >= 21, t0.day.values < 32), ['click', 'day', 'id'] + vns].copy()

# 构建组合特征（拼接类别特征）
dftv['app_site_model'] = np.add(dftv.device_model.values, dftv.app_site_id.values)
dftv['app_site_model_aw'] = np.add(dftv.app_site_model.values, dftv.app_or_web.astype('string').values)
dftv['dev_ip_app_site'] = np.add(dftv.device_ip.values, dftv.app_site_id.values)

# 将特征转换为类别型（为后续编码做准备）
for vn in vns:
    dftv[vn] = dftv[vn].astype('category')
    print(vn)

# 定义每个特征的编码参数（n_ks：编码分箱数）
n_ks = {'app_or_web': 100, 'app_site_id': 100, 'device_ip': 10, 'C14': 50, 'app_site_model': 50, 'device_model': 100,
        'device_id': 50,
        'C17': 100, 'C21': 100, 'C1': 100, 'device_type': 100, 'device_conn_type': 100, 'banner_pos': 100,
        'app_site_model_aw': 100, 'dev_ip_app_site': 10, 'device_model': 500}

# 初始化编码结果字典
exp2_dict = {}
for vn in vns:
    exp2_dict[vn] = np.zeros(dftv.shape[0])

# 提取日期数组，方便后续按日期筛选
days_npa = dftv.day.values

# ===================== 5. 按日期迭代编码（留一法） =====================
for day_v in range(22, 32):
    # 训练集：小于当前日期且小于31天的数据
    df1 = dftv.ix[np.logical_and(dftv.day.values < day_v, dftv.day.values < 31), :].copy()
    # 验证集：等于当前日期的数据
    df2 = dftv.ix[dftv.day.values == day_v, :]
    print("Validation day:", day_v, ", train data shape:", df1.shape, ", validation data shape:", df2.shape)

    # 初始化预测值为训练集点击均值
    pred_prev = df1.click.values.mean() * np.ones(df1.shape[0])

    # 移除已存在的exp2_前缀特征（避免重复）
    for vn in vns:
        if 'exp2_' + vn in df1.columns:
            df1.drop('exp2_' + vn, inplace=True, axis=1)

    # 迭代3次优化编码结果
    for i in range(3):
        for vn in vns:
            # 自定义函数：留一法编码（Leave-One-Out）
            p1 = calcLeaveOneOut2(df1, vn, 'click', n_ks[vn], 0, 0.25, mean0=pred_prev)
            pred = pred_prev * p1
            print(day_v, i, vn, "change = ", ((pred - pred_prev) ** 2).mean())
            pred_prev = pred  # 更新预测值

        # 合并编码结果到验证集
        pred1 = df1.click.values.mean()
        for vn in vns:
            print("=" * 20, "merge", day_v, vn)
            diff1 = mergeLeaveOneOut2(df1, df2, vn)
            pred1 *= diff1
            exp2_dict[vn][days_npa == day_v] = diff1  # 保存当前日期的编码结果

        # 归一化预测值
        pred1 *= df1.click.values.mean() / pred1.mean()
        print("logloss = ", logloss(pred1, df2.click.values))  # 计算验证集logloss

# 将编码后的特征合并到主数据
for vn in vns:
    t0['exp2_' + vn] = exp2_dict[vn]

# ===================== 6. 构建IP相关统计特征 =====================
print("to count prev/current/next hour by ip ...")
# 自定义函数：统计IP在相邻小时的点击数
cntDualKey(t0, 'device_ip', None, 'day_hour', 'day_hour_prev', fill_na=0)
cntDualKey(t0, 'device_ip', None, 'day_hour', 'day_hour', fill_na=0)
cntDualKey(t0, 'device_ip', None, 'day_hour', 'day_hour_next', fill_na=0)

# 构建日期差特征
print("to create day diffs")
t0['pday'] = t0.day - 1  # 前一天
# 自定义函数：计算IP在日期维度的点击统计特征
calcDualKey(t0, 'device_ip', None, 'day', 'pday', 'click', 10, None, True, True)
# IP点击数的日期差
t0['cnt_diff_device_ip_day_pday'] = t0.cnt_device_ip_day.values - t0.cnt_device_ip_pday.values
# 小时特征（区分app/web）
t0['hour1_web'] = t0.hour1.values
t0.ix[t0.app_or_web.values == 0, 'hour1_web'] = -1
# 统计每个IP对应的app数量
t0['app_cnt_by_dev_ip'] = my_grp_cnt(t0.device_ip.values.astype('string'), t0.app_id.values.astype('string'))

# 重复计算小时特征（确保数据一致性）
t0['hour1'] = np.round(t0.hour.values % 100)
t0['cnt_diff_device_ip_day_pday'] = t0.cnt_device_ip_day.values - t0.cnt_device_ip_pday.values

# ===================== 7. 构建排名特征 =====================
# IP相关排名特征
t0['rank_dev_ip'] = my_grp_idx(t0.device_ip.values.astype('string'), t0.id.values.astype('string'))
t0['rank_day_dev_ip'] = my_grp_idx(np.add(t0.device_ip.values, t0.day.astype('string').values).astype('string'),
                                   t0.id.values.astype('string'))
t0['rank_app_dev_ip'] = my_grp_idx(np.add(t0.device_ip.values, t0.app_id.values).astype('string'),
                                   t0.id.values.astype('string'))

# ===================== 8. 构建计数特征（截断处理） =====================
# 统计IP/设备ID的计数特征
t0['cnt_dev_ip'] = get_agg(t0.device_ip.values, t0.id, np.size)
t0['cnt_dev_id'] = get_agg(t0.device_id.values, t0.id, np.size)

# 计数特征截断（最大值300，避免极端值影响）
t0['dev_id_cnt2'] = np.minimum(t0.cnt_dev_id.astype('int32').values, 300)
t0['dev_ip_cnt2'] = np.minimum(t0.cnt_dev_ip.astype('int32').values, 300)

# 标识特征：是否为唯一设备ID/IP（计数为1则标记）
t0['dev_id2plus'] = t0.device_id.values
t0.ix[t0.cnt_dev_id.values == 1, 'dev_id2plus'] = '___only1'
t0['dev_ip2plus'] = t0.device_ip.values
t0.ix[t0.cnt_dev_ip.values == 1, 'dev_ip2plus'] = '___only1'

# ===================== 9. 构建差值特征（结合app/web标识） =====================
# IP小时点击数差值 * app/web权重
t0['diff_cnt_dev_ip_hour_phour_aw2_prev'] = (
                                                    t0.cnt_device_ip_day_hour.values - t0.cnt_device_ip_day_hour_prev.values) * (
                                                (t0.app_or_web * 2 - 1))
t0['diff_cnt_dev_ip_hour_phour_aw2_next'] = (
                                                    t0.cnt_device_ip_day_hour.values - t0.cnt_device_ip_day_hour_next.values) * (
                                                (t0.app_or_web * 2 - 1))

# ===================== 10. 保存特征工程后的数据 =====================
print("to save t0 ...")
dump(t0, tmp_data_path + 't0.joblib_dat')  # 保存到joblib文件（高效序列化）

# ===================== 11. 构建模型输入特征矩阵 =====================
print("to generate t0tv_mx .. ")
app_or_web = None
_start_day = 22
# 基础特征列表
list_param = ['C1', 'C14', 'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21', 'banner_pos', 'device_type',
              'device_conn_type']
feature_list_dict = {}

# 定义最终模型输入的特征集合（包含编码特征、统计特征、差值特征等）
feature_list_name = 'tvexp3'
feature_list_dict[feature_list_name] = list_param + \
                                       ['exptv_' + vn for vn in ['app_site_id', 'as_domain',
                                                                 'C14', 'C17', 'C21', 'device_model', 'device_ip',
                                                                 'device_id', 'dev_ip_aw',
                                                                 'dev_id_ip', 'C14_aw', 'C17_aw', 'C21_aw']] + \
                                       ['cnt_diff_device_ip_day_pday',
                                        'app_cnt_by_dev_ip', 'cnt_device_ip_day_hour', 'app_or_web',
                                        'rank_dev_ip', 'rank_day_dev_ip', 'rank_app_dev_ip',
                                        'diff_cnt_dev_ip_hour_phour_aw2_prev', 'diff_cnt_dev_ip_hour_phour_aw2_next',
                                        'exp2_device_ip', 'exp2_app_site_id', 'exp2_device_model',
                                        'exp2_app_site_model',
                                        'exp2_app_site_model_aw', 'exp2_dev_ip_app_site',
                                        'cnt_dev_ip', 'cnt_dev_id', 'hour1_web']

# 筛选22-30天的数据作为模型训练/验证集
filter_tv = np.logical_and(t0.day.values >= _start_day, t0.day.values < 31)
filter_t1 = np.logical_and(t0.day.values < 30, filter_tv)  # 训练集：22-29天
filter_v1 = np.logical_and(~filter_t1, filter_tv)  # 验证集：30天

print(filter_tv.sum())  # 输出筛选后的数据量

# 检查特征是否存在（避免缺失）
for vn in feature_list_dict[feature_list_name]:
    if vn not in t0.columns:
        print("=" * 60 + vn)

# 提取验证集点击标签
yv = t0.click.values[filter_v1]

# 转换为矩阵格式（模型输入要求）
t0tv_mx = t0.as_matrix(feature_list_dict[feature_list_name])

print(t0tv_mx.shape)  # 输出特征矩阵形状

# ===================== 12. 保存模型输入特征矩阵 =====================
print("to save t0tv_mx ...")
t0tv_mx_save = {}
t0tv_mx_save['t0tv_mx'] = t0tv_mx  # 特征矩阵
t0tv_mx_save['click'] = t0.click.values  # 点击标签
t0tv_mx_save['day'] = t0.day.values  # 日期标签
t0tv_mx_save['site_id'] = t0.site_id.values  # 站点ID
dump(t0tv_mx_save, tmp_data_path + 't0tv_mx.joblib_dat')  # 保存特征矩阵