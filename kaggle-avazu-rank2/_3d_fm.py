# 导入核心库
import pandas as pd
import numpy as np
import scipy as sc
import scipy.sparse as sp
import pylab
import sys
import time
import os
import utils
from utils import *
from joblib import dump, load, Parallel, delayed

# 添加XGBoost路径
sys.path.append(utils.xgb_path)
import xgboost as xgb

# ===================== 1. 解析命令行参数 =====================
rseed = 0  # 默认随机种子
xgb_eta = .3  # XGBoost学习率
tvh = utils.tvh  # 验证/线上标记
n_passes = 5  # FM迭代次数
n_trees = 40  # XGBoost树数量
n_iter = 7  # FM迭代次数
n_threads = 8  # FM线程数
nr_factor = 4  # FM因子维度

i = 1
while i < len(sys.argv):
    if sys.argv[i] == '-rseed':  # 随机种子
        i += 1
        rseed = int(sys.argv[i])
    elif sys.argv[i] == '-passes':  # 迭代次数
        i += 1
        n_passes = int(sys.argv[i])
    else:
        raise ValueError("unrecognized parameter [" + sys.argv[i] + "]")
    i += 1

learning_rate = .1  # FM学习率

# ===================== 2. 配置文件路径 =====================
path1 = utils.tmp_data_path  # 临时数据路径
param_names = '_r' + str(rseed)  # 文件名后缀
# FM训练/测试文件
fn_t = path1 + 'fm_' + param_names + '_t.txt'
fn_v = path1 + 'fm_' + param_names + '_v.txt'

# 测试日期：默认30天，tvh=Y时为31天
test_day = 30
if tvh == 'Y':
    test_day = 31


# ===================== 3. 构建FM输入数据（XGBoost叶子特征 + 原始特征） =====================
def build_data():
    # 加载基础特征矩阵
    t0tv_mx_save = load(utils.tmp_data_path + 't0tv_mx.joblib_dat')
    t0tv_mx = t0tv_mx_save['t0tv_mx']
    click_values = t0tv_mx_save['click']
    day_values = t0tv_mx_save['day']
    print("t0tv_mx loaded with shape ", t0tv_mx.shape)

    # 随机采样训练集（25%）
    np.random.seed(rseed)
    nn = t0tv_mx.shape[0]
    r1 = np.random.uniform(0, 1, nn)
    filter1 = np.logical_and(np.logical_and(day_values >= 22, day_values < test_day), np.logical_and(r1 < 0.25, True))
    filter_v1 = day_values == test_day  # 验证集

    # 训练集/验证集数据
    xt1 = t0tv_mx[filter1, :]
    yt1 = click_values[filter1]
    # 数据校验
    if xt1.shape[0] <= 0 or xt1.shape[0] != yt1.shape[0]:
        print(xt1.shape, yt1.shape)
        raise ValueError('wrong shape!')

    # 转换为XGBoost数据格式
    dtrain = xgb.DMatrix(xt1, label=yt1)
    dvalid = xgb.DMatrix(t0tv_mx[filter_v1], label=click_values[filter_v1])
    watchlist = [(dtrain, 'train'), (dvalid, 'valid')]
    print(xt1.shape, yt1.shape)

    # XGBoost参数（生成叶子特征）
    param = {
        'max_depth': 6,  # 浅树
        'eta': .5,  # 高学习率
        'objective': 'binary:logistic',
        'verbose': 0,
        'subsample': 1.0,
        'min_child_weight': 50,
        'gamma': 0,
        'nthread': 16,
        'colsample_bytree': .5,
        'base_score': 0.16,
        'seed': rseed
    }
    plst = list(param.items()) + [('eval_metric', 'logloss')]
    # 训练XGBoost
    xgb_test_basis_d6 = xgb.train(plst, dtrain, n_trees, watchlist)

    # 预测所有数据的叶子节点
    dtv = xgb.DMatrix(t0tv_mx)
    xgb_leaves = xgb_test_basis_d6.predict(dtv, pred_leaf=True)

    # 构建叶子特征矩阵
    t0 = pd.DataFrame({'click': click_values})
    print(xgb_leaves.shape)
    for i in range(n_trees):
        pred2 = xgb_leaves[:, i]
        print(i, np.unique(pred2).size)
        t0['xgb_basis' + str(i)] = pred2  # 叶子特征列

    # 加载编码后的特征矩阵
    t3a_save = load(utils.tmp_data_path + 't3a.joblib_dat')
    t3a = t3a_save['t3a']
    idx_base = 0
    # 叶子特征编码
    for vn in ['xgb_basis' + str(i) for i in range(n_trees)]:
        _cat = np.asarray(t0[vn].astype('category').values.codes, dtype='int32')
        _cat1 = _cat + idx_base
        print(vn, idx_base, _cat1.min(), _cat1.max(), np.unique(_cat).size)
        t3a[vn] = _cat1
        idx_base += _cat.max() + 1

    # ===================== 4. 写入FM训练/测试文件 =====================
    # 训练集：22-测试日前
    t3a.ix[np.logical_and(np.logical_and(day_values < test_day, day_values >= 22), True), :].to_csv(open(fn_t, 'w'),
                                                                                                    sep='\t',
                                                                                                    header=False,
                                                                                                    index=False)
    # 测试集：测试日
    t3a.ix[day_values == test_day, :].to_csv(open(fn_v, 'w'), sep='\t', header=False, index=False)


# 执行数据构建函数
build_data()
# 垃圾回收（释放内存）
import gc

gc.collect()

# ===================== 5. FM模型训练命令 =====================
fm_cmd = utils.fm_path + ' -k ' + str(nr_factor) + ' -t ' + str(n_iter) + ' -s ' + str(n_threads) + ' '
fm_cmd += ' -d ' + str(rseed) + ' -r ' + str(learning_rate) + ' ' + fn_v + ' ' + fn_t
print(fm_cmd)
os.system(fm_cmd)  # 执行FM训练

# ===================== 6. 删除临时文件 =====================
os.system("rm " + fn_t)
os.system("rm " + fn_v)