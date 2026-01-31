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
n_passes = 4  # VW迭代次数

i = 1
while i < len(sys.argv):
    if sys.argv[i] == '-rseed':  # 随机种子参数
        i += 1
        rseed = int(sys.argv[i])
    else:
        raise ValueError("unrecognized parameter [" + sys.argv[i] + "]")
    i += 1

# ===================== 2. 配置文件路径 =====================
file_name1 = '_r' + str(rseed)  # 文件名后缀（区分不同随机种子）
path1 = utils.tmp_data_path  # 临时数据路径
# VW训练/测试文件
fn_t = path1 + 'vwV12_' + file_name1 + '_train.txt'
fn_v = path1 + 'vwV12_' + file_name1 + '_test.txt'


# ===================== 3. 构建VW输入数据（XGBoost叶子特征 + 原始特征） =====================
def build_data():
    # 加载基础特征矩阵
    t0tv_mx_save = load(utils.tmp_data_path + 't0tv_mx.joblib_dat')
    t0tv_mx = t0tv_mx_save['t0tv_mx']
    click_values = t0tv_mx_save['click']
    day_values = t0tv_mx_save['day']
    print("t0tv_mx loaded with shape ", t0tv_mx.shape)

    # 测试日期：默认30天，tvh=Y时为31天
    test_day = 30
    if tvh == 'Y':
        test_day = 31

    # 随机采样训练集（25%）
    np.random.seed(rseed)
    nn = t0tv_mx.shape[0]
    r1 = np.random.uniform(0, 1, nn)
    filter1 = np.logical_and(np.logical_and(day_values >= 22, day_values < test_day), np.logical_and(r1 < .25, True))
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
    n_trees = 30  # 树数量
    n_parallel_tree = 1  # 并行树数量
    param = {
        'max_depth': 6,  # 树深度（浅树生成叶子特征）
        'eta': xgb_eta,  # 学习率
        'objective': 'binary:logistic',
        'verbose': 1,
        'subsample': 1.0,
        'min_child_weight': 50,
        'gamma': 0,
        'nthread': 16,
        'colsample_bytree': .5,
        'base_score': 0.16,
        'seed': rseed,
        'num_parallel_tree': n_parallel_tree
    }
    plst = list(param.items()) + [('eval_metric', 'logloss')]
    # 训练XGBoost（生成叶子特征）
    xgb_test_basis_d6 = xgb.train(plst, dtrain, n_trees, watchlist)

    print("to score gbdt ...")
    # 预测所有数据的叶子节点（pred_leaf=True）
    dtv = xgb.DMatrix(t0tv_mx)
    xgb_leaves = xgb_test_basis_d6.predict(dtv, pred_leaf=True)

    # 构建叶子特征矩阵
    t0 = pd.DataFrame({'click': click_values})
    print(xgb_leaves.shape)
    for i in range(n_trees * n_parallel_tree):
        pred2 = xgb_leaves[:, i]
        print(i, np.unique(pred2).size)
        t0['xgb_basis' + str(i)] = pred2  # 叶子特征列

    # 加载编码后的特征矩阵
    t3a_save = load(utils.tmp_data_path + 't3a.joblib_dat')
    t3a = t3a_save['t3a']
    idx_base = 0
    # 叶子特征编码（避免重叠）
    for vn in ['xgb_basis' + str(i) for i in range(30 * n_parallel_tree)]:
        _cat = np.asarray(t0[vn].astype('category').values.codes, dtype='int32')
        _cat1 = _cat + idx_base
        print(vn, idx_base, _cat1.min(), _cat1.max(), np.unique(_cat).size)
        t3a[vn] = _cat1
        idx_base += _cat.max() + 1

    # ===================== 4. 构建VW格式特征（分字段） =====================
    # 点击标签转换（VW要求：1/-1）
    t3a['click1'] = t3a.click.values * 2 - 1
    # 字段分隔符（VW格式：|C |D 等）
    t3a['ns_C'] = '|C'
    t3a['ns_D'] = '|D'
    t3a['ns_M'] = '|M'
    t3a['ns_S'] = '|S'
    t3a['ns_W'] = '|W'
    t3a['ns_N'] = '|N'
    t3a['ns_X'] = '|X'
    t3a['ns_Y'] = '|Y'
    t3a['ns_Z'] = '|Z'

    # VW输入字段列表（按字段分组）
    field_list = ['click1']
    field_list += ['ns_C', 'banner_pos', 'C1'] + ['C' + str(x) for x in range(14, 22)]  # C组：基础特征
    field_list += ['ns_D', 'dev_ip2plus', 'dev_id2plus']  # D组：设备ID/IP
    field_list += ['ns_M', 'device_model', 'device_type', 'device_cnn_type']  # M组：设备特征
    field_list += ['ns_S', 'app_site_id', 'as_domain', 'as_category']  # S组：站点特征
    field_list += ['ns_W', 'app_or_web']  # W组：app/web标识
    field_list += ['ns_N', 'cnt_device_ip_day_hour', 'cnt_device_ip_pday',
                   'cnt_diff_device_ip_day_pday', 'dev_id_cnt2', 'dev_ip_cnt2',
                   'cnt_device_ip_day_hour_prev', 'cnt_device_ip_day_hour_next']  # N组：统计特征
    field_list += ['ns_X'] + ['xgb_basis' + str(i) for i in range(0, 10)]  # X组：叶子特征1-10
    field_list += ['ns_Y'] + ['xgb_basis' + str(i) for i in range(10, 20)]  # Y组：叶子特征11-20
    field_list += ['ns_Z'] + ['xgb_basis' + str(i) for i in range(20, 30)]  # Z组：叶子特征21-30

    # ===================== 5. 筛选训练/测试数据 =====================
    if tvh == 'Y':
        # 线上模式：22-30天为训练集
        row_idx = np.logical_and(day_values >= 22, day_values <= 30)
        print(row_idx.shape, row_idx.sum())
    else:
        # 验证模式：7折交叉验证（每7行取1行作为验证）
        row_idx = np.zeros(t3a.shape[0])
        # 计算各阶段数据量
        pre_t_lmt = (day_values < 22).sum()
        t_lmt = (day_values < 30).sum()
        v_lmt = (day_values < 31).sum()
        t_cnt = t_lmt - pre_t_lmt
        v_cnt = v_lmt - t_lmt

        # 随机打乱索引
        t_idx = np.random.permutation(t_cnt) + pre_t_lmt
        v_idx = np.random.permutation(v_cnt) + t_lmt

        # 构建训练/验证索引
        i = 0
        i_t = 0
        i_v = 0
        while True:
            if i % 7 == 6:  # 每7行取1行作为验证
                row_idx[i] = v_idx[i_v]
                i_v += 1
                if i_v >= v_cnt:
                    i_v = 0
            else:  # 其余为训练
                row_idx[i] = t_idx[i_t]
                i_t += 1
                if i_t >= t_cnt:
                    break
            i += 1
        row_idx = row_idx[:i]
        print(t3a.shape, t_cnt, v_cnt, row_idx.shape)
        # 设置索引（方便筛选）
        t3a['idx'] = np.arange(t3a.shape[0])
        t3a.set_index('idx', inplace=True)

    # ===================== 6. 写入VW训练文件 =====================
    print("to write training file, this may take a long time")
    import gzip
    # 写入训练文件（空格分隔，无表头）
    t3a.ix[row_idx, field_list].to_csv(open(fn_t, 'w'), sep=' ', header=False, index=False)
    os.system("gzip -f " + fn_t)  # 压缩文件（加速VW读取）

    # ===================== 7. 写入VW测试文件 =====================
    print("to write test file, this shouldn't take too long")
    if tvh == 'Y':
        # 线上模式：31天为测试集
        t3a.ix[day_values == 31, field_list].to_csv(open(fn_v, 'w'), sep=' ', header=False, index=False)
    else:
        # 验证模式：30天为测试集
        t3a.ix[day_values == 30, field_list].to_csv(open(fn_v, 'w'), sep=' ', header=False, index=False)
    os.system("gzip -f " + fn_v)  # 压缩文件


# 执行数据构建函数
build_data()

# ===================== 8. VW模型训练命令 =====================
# 配置VW参数（根据验证/线上模式调整）
if tvh == 'Y':
    holdout_str = " --holdout_off "  # 线上模式：关闭验证
else:
    holdout_str = " --holdout_period 7 "  # 验证模式：7折验证

mdl_name = 'vw' + file_name1 + ".mdl"  # 模型文件名
# VW训练命令：包含特征交互、正则化、学习率等参数
vw_cmd_str = utils.vw_path + fn_t + ".gz --random_seed " + str(rseed) + " " + \
             "--passes " + str(n_passes) + " -c --progress 1000000 --loss_function logistic -b 25 " + holdout_str + \
             "--l2 1e-7 -q CS -q CM -q MS -l .1 --power_t .5 -q NM -q NS --decay_learning_rate .75 --hash all " + \
             " -q SX -q MX -q SY -q MY -q SZ -q MZ -q NV -q MV -q VX -q VY -q VZ" + \
             " --ignore H -f " + mdl_name + " -k --compressed"
print(vw_cmd_str)
os.system(vw_cmd_str)  # 执行训练命令

# ===================== 9. VW模型预测命令 =====================
vw_cmd_str = utils.vw_path + fn_v + ".gz --hash all " + \
             "-i " + mdl_name + " -p " + fn_v + "_pred.txt -t --loss_function logistic --progress 200000"
print(vw_cmd_str)
os.system(vw_cmd_str)  # 执行预测命令