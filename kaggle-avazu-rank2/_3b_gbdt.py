# 导入核心库
import pandas as pd
import numpy as np
import scipy as sc
import scipy.sparse as sp
from sklearn.utils import check_random_state
import pylab
import sys
import time
from joblib import dump, load, Parallel, delayed
import utils
from utils import *

# 添加XGBoost路径
sys.path.append(utils.xgb_path)
import xgboost as xgb

# ===================== 1. 加载最终特征矩阵 =====================
t0tv_mx_save = load(utils.tmp_data_path + 't0tv_mx3.joblib_dat')
t0tv_mx3 = t0tv_mx_save['t0tv_mx']  # 特征矩阵
click_values = t0tv_mx_save['click']  # 点击标签
day_values = t0tv_mx_save['day']  # 日期标签
print("t0tv_mx3 loaded with shape", t0tv_mx3.shape)

# ===================== 2. 配置XGBoost参数 =====================
n_trees = utils.xgb_n_trees  # 树数量（从配置文件读取）
# 验证日期：默认30天，tvh=Y时为31天
day_test = 30
if utils.tvh == 'Y':
    day_test = 31

# XGBoost核心参数
param = {
    'max_depth': 15,  # 树最大深度
    'eta': .02,  # 学习率
    'objective': 'binary:logistic',  # 二分类逻辑回归
    'verbose': 0,  # 静默模式
    'subsample': 1.0,  # 样本采样率
    'min_child_weight': 50,  # 叶节点最小权重
    'gamma': 0,  # 分裂增益阈值
    'nthread': 16,  # 线程数
    'colsample_bytree': .5,  # 特征采样率
    'base_score': 0.16,  # 初始预测值
    'seed': 999  # 随机种子
}

# ===================== 3. 数据采样（4折） =====================
nn = t0tv_mx3.shape[0]  # 总数据量
np.random.seed(999)  # 固定随机种子
# 生成0-3的随机整数（4折）
sample_idx = np.random.random_integers(0, 3, nn)

# ===================== 4. 4折训练XGBoost =====================
predv_xgb = 0  # 累计预测值
ctr = 0  # 折数计数
for idx in [0, 1, 2, 3]:
    # 训练集筛选：22-测试日前 + 当前折
    filter1 = np.logical_and(np.logical_and(day_values >= 22, day_values < day_test),
                             np.logical_and(sample_idx == idx, True))
    filter_v1 = day_values == day_test  # 验证集：测试日

    xt1 = t0tv_mx3[filter1, :]  # 训练集特征
    yt1 = click_values[filter1]  # 训练集标签

    # 数据校验：避免空数据或形状不匹配
    if xt1.shape[0] <= 0 or xt1.shape[0] != yt1.shape[0]:
        print(xt1.shape, yt1.shape)
        raise ValueError('wrong shape!')

    # 转换为XGBoost数据格式
    dtrain = xgb.DMatrix(xt1, label=yt1)
    dvalid = xgb.DMatrix(t0tv_mx3[filter_v1], label=click_values[filter_v1])
    watchlist = [(dtrain, 'train'), (dvalid, 'valid')]  # 监控训练/验证集
    print(xt1.shape, yt1.shape)

    # 拼接参数（添加logloss评估指标）
    plst = list(param.items()) + [('eval_metric', 'logloss')]
    # 训练XGBoost
    xgb1 = xgb.train(plst, dtrain, n_trees, watchlist)

    # 累计预测值
    ctr += 1
    predv_xgb += xgb1.predict(dvalid)
    # 计算当前平均预测值的logloss
    print('-' * 30, ctr, logloss(predv_xgb / ctr, click_values[filter_v1]))

# ===================== 5. 保存XGBoost预测结果 =====================
print("to save validation predictions ...")
dump(predv_xgb / ctr, utils.tmp_data_path + 'xgb_pred_v.joblib_dat')