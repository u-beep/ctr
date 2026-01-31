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

# ===================== 1. 加载特征矩阵和编码后数据 =====================
# 加载基础特征矩阵
t0tv_mx_save = load(utils.tmp_data_path + 't0tv_mx.joblib_dat')
t0tv_mx = t0tv_mx_save['t0tv_mx']
click_values = t0tv_mx_save['click']  # 点击标签
day_values = t0tv_mx_save['day']  # 日期标签
print("t0tv_mx loaded with shape", t0tv_mx.shape)

# 加载编码后的特征矩阵
t0 = load(utils.tmp_data_path + 't3a.joblib_dat')['t3a']
print("t0 loaded with shape", t0.shape)

# ===================== 2. 定义FM模型的特征子集 =====================
vns = {}
# 基础特征子集（无设备ID）
_vns1 = ['app_or_web', 'banner_pos', 'C1', 'C15', 'C16', 'C20', 'C14',
         'cnt_device_ip_day_hour', 'cnt_device_ip_day_hour_prev',
         'cnt_device_ip_pday', 'dev_ip_cnt2', 'app_site_id', 'device_model']

# 不同特征子集（用于对比FM效果）
vns['all_noid'] = _vns1  # 无设备ID
vns['all_withid'] = _vns1 + ['dev_id2plus']  # 包含设备ID
vns['fm_5vars'] = ['app_or_web', 'banner_pos', 'C1', 'C15', 'device_model']  # 仅5个核心特征
vns['all_but_ip'] = ['app_or_web', 'device_conn_type', 'C18', 'device_type',
                     'banner_pos', 'C1', 'C15', 'C16', 'hour1', 'as_category', 'C21',
                     'C19', 'C20', 'cnt_device_ip_day_hour', 'cnt_device_ip_pday',
                     'cnt_device_ip_day_hour_prev', 'cnt_device_ip_day_hour_next',
                     'dev_id_cnt2', 'dev_ip_cnt2', 'cnt_diff_device_ip_day_pday', 'C17',
                     'C14', 'device_model', 'as_domain', 'app_site_id', '_A_app_or_web',
                     '_A_C1', '_A_banner_pos', '_A_C16', '_A_C15', '_A_C18', '_A_C19',
                     '_A_C21', '_A_C20', '_A_C17', '_A_C14', 'as_model', 'dev_id2plus']  # 排除IP特征

# ===================== 3. FM模型训练命令（调用外部FM工具） =====================
# FM训练参数：迭代4次、线程8、学习率1e-5，输入/输出为临时文件
cmd_str = utils.fm_path + ' -t 4 -s 8 -l 1e-5 /dev/shm/_tmp_2way_v.txt /dev/shm/_tmp_2way_t.txt'

# ===================== 4. 按日期迭代训练FM模型 =====================
day_bgn = 22  # 起始日期
day_end = 32  # 结束日期
fm_vecs = {}  # 保存FM预测结果

for day_v in range(day_bgn, day_end):
    fm_vecs[day_v] = {}  # 按日期保存不同特征子集的预测结果
    for vns_name in vns.keys():
        vns2 = vns[vns_name]  # 当前特征子集

        print(day_v, vns_name)
        # 初始化特征矩阵（仅保留click列）
        t1 = t0.ix[:, ['click']].copy()

        idx_base = 0  # 编码起始值

        # 特征数值化（类别特征转整数）
        for vn in vns2:
            t1[vn] = t0[vn].values
            t1[vn] = np.asarray(t1[vn].astype('category').values.codes, np.int32) + idx_base
            idx_base = t1[vn].values.max() + 1  # 更新编码起始值

        # 临时文件路径（/dev/shm为内存文件，加速IO）
        path1 = '/dev/shm/'
        fn_t = path1 + '_tmp_2way_t.txt'  # 训练集文件
        fn_v = path1 + '_tmp_2way_v.txt'  # 验证集文件

        print("to write data files ...")

        # 写入训练集（21天到当前日期前）
        t1.ix[np.logical_and(day_values >= 21, day_values < day_v), :].to_csv(open(fn_t, 'w'), sep='\t', header=False,
                                                                              index=False)
        # 写入验证集（当前日期）
        t1.ix[day_values == day_v, :].to_csv(open(fn_v, 'w'), sep='\t', header=False, index=False)

        # 执行FM训练命令
        print(cmd_str)
        os.system(cmd_str)

        # 加载FM预测结果
        print("load results ...")
        fm_predv = pd.read_csv(open(path1 + '_tmp_2way_v.txt.out', 'r'), header=None).ix[:, 0].values

        # 计算归一化Gini系数（评估模型效果）
        print("--- gini_norm:", gini_norm(fm_predv, click_values[day_values == day_v], None))

        # 保存预测结果
        fm_vecs[day_v][vns_name] = fm_predv
        print('=' * 60)

# ===================== 5. 合并FM预测结果到特征矩阵 =====================
t2 = t0.ix[:, ['click']].copy()  # 初始化结果矩阵
nn = t2.shape[0]  # 数据量

# 按特征子集合并预测结果
for vns_name in vns.keys():
    t2[vns_name] = np.zeros(nn)  # 初始化预测列
    for day_v in range(day_bgn, day_end):
        print(day_v, vns_name)
        # 将对应日期的预测结果赋值到矩阵
        t2.ix[day_values == day_v, vns_name] = fm_vecs[day_v][vns_name]

# ===================== 6. 保存FM预测特征 =====================
print("to save FM features ...")
dump(t2, utils.tmp_data_path + 't2.joblib_dat')

# ===================== 7. 合并基础特征矩阵和FM特征 =====================
# 拼接矩阵：前43列基础特征 + FM预测特征
t0tv_mx3 = np.concatenate([t0tv_mx[:, :43], t2.ix[:, 1:].as_matrix()], axis=1)
print("t0tv_mx3 generated with shape", t0tv_mx3.shape)

# ===================== 8. 保存最终特征矩阵 =====================
t0tv_mx_save = {}
t0tv_mx_save['t0tv_mx'] = t0tv_mx3  # 合并后的特征矩阵
t0tv_mx_save['click'] = click_values  # 点击标签
t0tv_mx_save['day'] = day_values  # 日期标签
dump(t0tv_mx_save, utils.tmp_data_path + '/t0tv_mx3.joblib_dat')