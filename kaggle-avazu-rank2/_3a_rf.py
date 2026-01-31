# 导入核心库
import pandas as pd
import numpy as np
import scipy as sc
import scipy.sparse as sp
from sklearn.utils import check_random_state
import pylab
import sys
import time
import utils
from utils import *
import os

from joblib import dump, load  # 数据加载/保存工具

# ===================== 1. 加载最终特征矩阵 =====================
t0tv_mx_save = load(utils.tmp_data_path + 't0tv_mx3.joblib_dat')
t0tv_mx3 = t0tv_mx_save['t0tv_mx']  # 合并后的特征矩阵
click_values = t0tv_mx_save['click']  # 点击标签
day_values = t0tv_mx_save['day']  # 日期标签
print("t0tv_mx3 loaded with shape", t0tv_mx3.shape)

# ===================== 2. 初始化随机森林模型 =====================
from sklearn.ensemble import RandomForestClassifier

# 验证日期：默认30天，tvh=Y时为31天（线上测试）
day_test = 30
if utils.tvh == 'Y':
    day_test = 31

print("to create Random Forest using day", day_test, " as validation")

# 随机森林参数配置
clf = RandomForestClassifier(
    n_estimators=32,  # 决策树数量
    max_depth=40,  # 树最大深度
    min_samples_split=100,  # 分裂最小样本数
    min_samples_leaf=10,  # 叶节点最小样本数
    random_state=0,  # 随机种子
    criterion='entropy',  # 分裂准则（信息熵）
    max_features=8,  # 每次分裂选择的最大特征数
    verbose=1,  # 输出训练过程
    n_jobs=-1,  # 使用所有CPU核心
    bootstrap=False  # 不使用自助采样（全样本训练）
)

_start_day = 22  # 训练起始日期

# ===================== 3. 准备验证集数据 =====================
predv = 0  # 累计预测值
ctr = 0  # 迭代计数
xv = t0tv_mx3[day_values == day_test, :]  # 验证集特征
yv = click_values[day_values == day_test]  # 验证集标签
nn = t0tv_mx3.shape[0]  # 总数据量

# ===================== 4. 多轮训练（不同随机种子） =====================
for i1 in range(8):
    clf.random_state = i1  # 更新随机种子
    np.random.seed(i1)  # 固定随机种子
    # 生成0-1随机数，用于采样训练集
    r1 = np.random.uniform(0, 1, nn)
    # 训练集筛选：22-测试日前 + 随机采样30%
    filter1 = np.logical_and(np.logical_and(day_values >= _start_day, day_values < day_test),
                             np.logical_and(r1 < .3, True))
    xt1 = t0tv_mx3[filter1, :]  # 训练集特征
    yt1 = click_values[filter1]  # 训练集标签

    # 训练随机森林
    rf1 = clf.fit(xt1, yt1)
    # 预测验证集（取正类概率）
    y_hat = rf1.predict_proba(xv)[:, 1]
    predv += y_hat  # 累计预测值
    ctr += 1  # 计数+1
    # 计算当前平均预测值的logloss
    ll = logloss(predv / ctr, yv)
    print("iter", i1, ", logloss = ", ll)
    sys.stdout.flush()  # 强制刷新输出

# ===================== 5. 特征重要性分析 =====================
# 特征列表（与特征矩阵对应）
list_param = ['C1', 'C14', 'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21', 'banner_pos', 'device_type',
              'device_conn_type']
feature_list = list_param + \
               ['exptv_' + vn for vn in ['app_site_id', 'as_domain',
                                         'C14', 'C17', 'C21', 'device_model', 'device_ip', 'device_id', 'dev_ip_aw',
                                         'dev_id_ip', 'C14_aw', 'C17_aw', 'C21_aw']] + \
               ['cnt_diff_device_ip_day_pday',
                'app_cnt_by_dev_ip', 'cnt_device_ip_day_hour', 'app_or_web',
                'rank_dev_ip', 'rank_day_dev_ip', 'rank_app_dev_ip',
                'diff_cnt_dev_ip_hour_phour_aw2_prev', 'diff_cnt_dev_ip_hour_phour_aw2_next',
                'exp2_device_ip', 'exp2_app_site_id', 'exp2_device_model', 'exp2_app_site_model',
                'exp2_app_site_model_aw', 'exp2_dev_ip_app_site',
                'cnt_dev_ip', 'cnt_dev_id', 'hour1_web'] + \
               ['all_withid', 'all_noid', 'all_but_ip', 'fm_5vars']

# 构建特征重要性DataFrame
rf1_imp = pd.DataFrame({'feature': feature_list, 'impt': clf.feature_importances_})
# 按重要性排序（Python3兼容：sort_values替代sort）
print(rf1_imp.sort_values('impt'))

# ===================== 6. 保存随机森林预测结果 =====================
print("to save validation predictions ...")
dump(predv / ctr, utils.tmp_data_path + 'rf_pred_v.joblib_dat')