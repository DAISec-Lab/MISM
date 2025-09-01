# -*- coding: utf-8 -*-
import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import networkx as nx
from tqdm import tqdm
import pandas as pd
import math
from collections import Counter

doc = open('baseline.txt', 'w')
df = pd.DataFrame(columns=['neighborhood size', 'Max Boldness', 'Average Boldness', 'Min Boldness', 'Max Vengefulness', 'Average Vengefulness', 'Min Vengefulness'])

T = 3
H = -1
P = -9
E = -2

LS = 0.142857  #1/7
ER = 0.01
epsilon = 0.1
init_tau = 1.0
atten_factor = 0.01
alpha = 0.8  #学习率
gamma = 0.8  # 折扣因子

# diff = 1/(num_strat - 1)
diff = 0.5  #二元时diff = 1
num_strat = 2
neighbors_number = 6
SIZE = 51
TryTime = 10
Separate_Run = 1000
Players = []  #玩家编号

strategy_distribution_total = []
offender_num = []
offend_amount = []
hurt_amount = []
punisher_num = []
punish_amount = []
mateoffender_num = []
matepunisher_num = []
total_DS = []
total_PS = []
total_POS = []

class Ag():
    def __init__(self, boldness=None, index_b=None, vengefulness=None, o=None, S=None, TS=None, DS=None, PS=None, POS=None, DDS=None, PPS=None, DS0=None, update1=None, update2=None, learn_time=None, TS0= None, PS0= None, POS0= None,
                 Punish=None, see=None):
        self.B = [0] * num_strat
        self.boldness = boldness
        self.index_b = 0
        self.q_table = np.zeros((num_strat,))
        self.mean_reward = np.zeros(num_strat)
        self.num_chosen = np.zeros(num_strat)
        self.max_reward = 0
        self.vengefulness = vengefulness
        self.DS_max = 0
        self.DS_min = 0
        self.o = o
        self.S = S
        self.TS = TS
        self.DS = DS
        self.PS = PS
        self.POS = POS
        self.DDS = DDS  # 一个时间步的违法量
        self.PPS = PPS  # 一个时间步的被惩罚量
        self.DS0 = DS0  # 一个时间步的违法收益
        self.update1 = update1  #一个时间步的更新情况（只需要满足低于邻居收益）
        self.update2 = update2  #一个时间步的更新情况（需要满足在真正更新B时）
        self.learn_time = learn_time #一次实验总的学习时间
        self.TS0 = TS0  #当前时间步的各项收益
        self.PS0 = PS0
        self.POS0 = POS0
        self.Punish = Punish
        self.see = see
        self.neighbors = {}
    def __setitem__(self, index, neighbors):
        self.neighbors[index] = neighbors

def lattice():
    for m in range(0, SIZE):
        for n in range(-neighbors_number // 2, (neighbors_number // 2) + 1):
            if n != 0:
                if n < 0:
                    Players[m].neighbors[n + (neighbors_number // 2)] = (m + n + SIZE) % SIZE
                else:
                    Players[m].neighbors[n + (neighbors_number // 2) - 1] = (m + n + SIZE) % SIZE
            else:
                continue

def Initial():
    for i in range(0, SIZE):
        # Players[i].B = np.random.dirichlet(np.ones(num_strat), size=1)[0] # 随机初始化所有的策略
        # 先初始化B[0]，后随机初始化所有违法策略
        # Players[i].B[0] = random.uniform(0, 1)
        Players[i].B[0] = 0.5  # 初始B[0]需相等
        Players[i].remaining_prob = 1 - Players[i].B[0]

        # B[1]及之后元素随机分配
        # if num_strat > 1:
        #     for j in range(1, num_strat):
        #         Players[i].B[j] = random.uniform(0, Players[i].remaining_prob)
        #         Players[i].remaining_prob -= Players[i].B[j]
        # Players[i].B[-1] = Players[i].remaining_prob

        # B[1]及之后元素服从均匀分布
        if num_strat > 1:
            uniform_prob = Players[i].remaining_prob / (num_strat - 1)
            for j in range(1, num_strat):
                Players[i].B[j] = uniform_prob
            Players[i].remaining_prob = 0

        # Players[i].boldness = random.choice(Players[i].B[1:]) #玻尔兹曼
        # Players[i].index_b = np.where(np.isclose(Players[i].B, Players[i].boldness))[0][0] #玻尔兹曼
        Players[i].mean_reward = [0] * len(Players[i].B)
        Players[i].num_chosen = [0] * len(Players[i].B)
        Players[i].max_reward = 0
        Players[i].vengefulness = random.random()
        Players[i].DS_max = 0
        Players[i].DS_min = 0
        Players[i].S = random.random()
        # Players[i].S = 0.7
        Players[i].TS = 0
        Players[i].DS = 0
        Players[i].PS = 0
        Players[i].POS = 0
        Players[i].DDS = 0
        Players[i].PPS = 0
        Players[i].DS0 = 0
        Players[i].update1 = 0
        Players[i].update2 = 0
        Players[i].learn_time = 0
        Players[i].TS0 = 0
        Players[i].PS0 = 0
        Players[i].POS0 = 0
        Players[i].see = 0
        Players[i].Punish = 0

def Interact_proportional(x): #T、H和P与b的下标index成正比；1-b0>S判断违法，B中随机抽样b；若采用玻尔兹曼或epsilon-贪婪或归一化，则注释掉策略选择语句和赋值index_b
    global offender_n
    global offend_a
    global hurt_a
    global punisher_n
    global punish_a
    global matepunisher_n
    global mateoffender_n
    global total_D
    global total_P
    global total_PO
    for Players[x].o in range(0, 4):
        # Players[x].S = random.random()  #每次机会重新初始化S
        if 1-Players[x].B[0] > Players[x].S:
        # if Players[x].boldness != Players[x].B[0] #若采用玻尔兹曼或epsilon-贪婪或归一化，是否违法的判断
            Players[x].boldness = random.choice(Players[x].B[1:])  #若采用玻尔兹曼或epsilon-贪婪或归一化，则在策略更新部分进行策略选择
            # Players[x].index_b = np.where(Players[x].B == Players[x].boldness)[0][0]  #若采用玻尔兹曼或epsilon-贪婪或归一化，则在策略更新部分赋值index_b
            Players[x].index_b = np.where(np.isclose(Players[x].B, Players[x].boldness))[0][0] #若采用玻尔兹曼或epsilon-贪婪或归一化，则在策略更新部分赋值index_b
            Players[x].DS += Players[x].index_b * T
            Players[x].DS0 += Players[x].index_b * T
            offend_a += Players[x].index_b * T
            offender_n += 1  #因为四次机会，所以违法者数量可能大于51
            for i in range(0, neighbors_number):
                Players[Players[x].neighbors[i]].TS += Players[x].index_b * H
                Players[Players[x].neighbors[i]].TS0 += Players[x].index_b * H
                # hurt_a += Players[x].index_b * H
                sx = random.random()
                if sx < Players[x].S: #S为违法者x被观测的概率
                # if sx < Players[Players[x].neighbors[i]].S: #S为邻居i的观测能力
                    V = random.random()
                    if V < Players[Players[x].neighbors[i]].vengefulness:
                        # punisher_n += 1
                        Players[Players[x].neighbors[i]].PS += E
                        Players[Players[x].neighbors[i]].PS0 += E
                        Players[x].DS += Players[x].index_b * P
                        Players[x].DS0 += Players[x].index_b * P
                        punish_a += Players[x].index_b * P
                    else:
                        # mateoffender_n += 1  #元违法者总量
                        for k in range(0, neighbors_number):
                            if Players[Players[x].neighbors[i]].neighbors[k] == x:
                                continue
                            else:
                                for m in range(0, neighbors_number):  #元惩罚者:违法者和元违法者的邻居、不是违法者
                                    if Players[x].neighbors[m] == Players[Players[x].neighbors[i]].neighbors[k]:
                                        sx = random.random()
                                        if sx < Players[Players[x].neighbors[i]].S:
                                            V = random.random()
                                            if V < Players[Players[Players[x].neighbors[i]].neighbors[k]].vengefulness:
                                                # matepunisher_n += 1  #元惩罚者总量
                                                Players[Players[Players[x].neighbors[i]].neighbors[k]].PS += E
                                                Players[Players[Players[x].neighbors[i]].neighbors[k]].PS0 += E
                                                Players[Players[x].neighbors[i]].POS += P
                                                Players[Players[x].neighbors[i]].POS0 += P

def Interact_average(x): #T、H和P与b的平均水平与原模型一致；1-b0>S判断违法，B中随机抽样b；若采用玻尔兹曼或epsilon-贪婪或归一化，则注释掉策略选择语句和赋值index_b
    global offender_n
    global offend_a
    global hurt_a
    global punisher_n
    global punish_a
    global matepunisher_n
    global mateoffender_n
    global total_D
    global total_P
    global total_PO
    for Players[x].o in range(0, 1):
        # Players[x].S = random.random()  #每次机会重新初始化S

        # 以下代码有误。。
        # Players[x].boldness = Players[x].B[0] # 其实B[0]初始化为0.5已经符合所有多元情况的初始的平均违法量是相等的了，初始的boldness应该是根据概率分布随机选取
        # Players[x].index_b = np.where(np.isclose(Players[x].B, Players[x].boldness))[0][0]

        # 修改后的代码
        Players[x].index_b = random.choices(range(len(Players[x].B)), weights=Players[x].B, k=1)[0]
        Players[x].boldness = Players[x].B[Players[x].index_b]

        #先判断是否违法后选择违法策略（原模型的思路）
        if Players[x].index_b != 0 and 1-Players[x].B[0] > Players[x].S:  # 虽然B[0]相等，但S是随机初始化的，因此有人违法有人不违法
        # if Players[x].boldness != Players[x].B[0]: #玻尔兹曼
        #     Players[x].boldness = random.choice(Players[x].B[1:])  #随机采样
        #     Players[x].boldness = random.choices(Players[x].B[1:], k=1)[0]  #根据概率分布采样
        #     Players[x].index_b = np.where(np.isclose(Players[x].B, Players[x].boldness))[0][0]  #更适合处理浮点数

        # # 先选择策略，如果是违法策略，再实施违法
        # Players[x].boldness = random.choice(Players[x].B)
        # if Players[x].boldness != Players[x].B[0]:

        # # 先根据概率选择策略，如果是违法策略，再实施违法
        # Players[x].index_b = random.choices(B_list, Players[x].B, k=1)[0]  #选取的是B_list中的元素，也就是对应策略的下标
        # Players[x].boldness = Players[x].B[Players[x].index_b]
        # if Players[x].boldness != Players[x].B[0]:

            Players[x].DS += Players[x].index_b * (T * (num_strat - 1)/sum(range(1, num_strat)))
            Players[x].DDS += Players[x].index_b * (T * (num_strat - 1)/sum(range(1, num_strat)))
            Players[x].DS0 += Players[x].index_b * (T * (num_strat - 1)/sum(range(1, num_strat)))
            offend_a += Players[x].index_b * (T * (num_strat - 1)/sum(range(1, num_strat)))
            offender_n += 1  #因为四次机会，所以违法者数量可能大于51
            for i in range(0, neighbors_number):
                Players[Players[x].neighbors[i]].TS += Players[x].index_b * (H * (num_strat - 1)/sum(range(1, num_strat)))
                Players[Players[x].neighbors[i]].TS0 += Players[x].index_b * (H * (num_strat - 1)/sum(range(1, num_strat)))
                # hurt_a += Players[x].index_b * (H * (num_strat - 1)/sum(range(1, num_strat)))
                sx = random.random()
                if sx < Players[x].S: #S为违法者x被观测的概率
                # if sx < Players[Players[x].neighbors[i]].S: #S为邻居i的观测能力
                    V = random.random()
                    if V < Players[Players[x].neighbors[i]].vengefulness:
                        # punisher_n += 1
                        Players[Players[x].neighbors[i]].PS += E
                        Players[Players[x].neighbors[i]].PS0 += E
                        Players[x].DS += Players[x].index_b * (P * (num_strat - 1)/sum(range(1, num_strat)))
                        Players[x].PPS += Players[x].index_b * (P * (num_strat - 1)/sum(range(1, num_strat)))
                        Players[x].DS0 += Players[x].index_b * (P * (num_strat - 1)/sum(range(1, num_strat)))
                        punish_a += Players[x].index_b * (P * (num_strat - 1)/sum(range(1, num_strat)))
                    else:
                        # mateoffender_n += 1  #元违法者总量
                        for k in range(0, neighbors_number):
                            if Players[Players[x].neighbors[i]].neighbors[k] == x:
                                continue
                            else:
                                for m in range(0, neighbors_number):  #元惩罚者:违法者和元违法者的邻居、不是违法者
                                    if Players[x].neighbors[m] == Players[Players[x].neighbors[i]].neighbors[k]:
                                        sx = random.random()
                                        if sx < Players[Players[x].neighbors[i]].S:
                                            V = random.random()
                                            if V < Players[Players[Players[x].neighbors[i]].neighbors[k]].vengefulness:
                                                # matepunisher_n += 1  #元惩罚者总量
                                                Players[Players[Players[x].neighbors[i]].neighbors[k]].PS += E
                                                Players[Players[Players[x].neighbors[i]].neighbors[k]].PS0 += E
                                                Players[Players[x].neighbors[i]].POS += P
                                                Players[Players[x].neighbors[i]].POS0 += P

def Multi_arm(x):  #基于多臂老虎机：只更新当前的b，然后归一化；关注邻居平均收益；B和V同时更新；探索率=0.01
    ave_NTS = 0.0
    for i in range(0, neighbors_number):
        ave_NTS += Players[Players[x].neighbors[i]].TS
    ave_NTS /= neighbors_number
    if Players[x].TS < ave_NTS:
        er = random.random()
        if er < ER:
            Players[x].B = np.random.dirichlet(np.ones(num_strat), size=1)[0]
            Players[x].vengefulness = random.random()
        else:
            if Players[x].DS < 0:
                Players[x].B[Players[x].index_b] = max(Players[x].B[Players[x].index_b]-LS, 0)
            else:
                Players[x].B[Players[x].index_b] = min(np.max(Players[x].B[Players[x].index_b])+LS, 1)
            for m in range(len(Players[x].B)):
                Players[x].B[m] *= (1 / sum(Players[x].B))
            if Players[x].POS > Players[x].PS:
                Players[x].vengefulness = max(Players[x].vengefulness - LS, 0)
            else:
                Players[x].vengefulness = min(Players[x].vengefulness + LS, 1)

def BVL_update1(x):  #策略更新a：只更新b和b0；关注邻居平均收益；B和V同时更新；探索率=0.01
    ave_NTS = 0.0
    for i in range(0, neighbors_number):
        ave_NTS += Players[Players[x].neighbors[i]].TS
    ave_NTS /= neighbors_number
    if Players[x].TS < ave_NTS:
        Players[x].update1 = 1
        er = random.random()
        if er < ER:
            # Players[x].B = np.random.dirichlet(np.ones(num_strat), size=1)[0]
            Players[x].B[0] = random.uniform(0, 1)
            # Players[x].B[0] = 0.5
            Players[x].remaining_prob = 1 - Players[x].B[0]
            if num_strat > 1:
                for j in range(1, num_strat):
                    Players[x].B[j] = random.uniform(0, Players[x].remaining_prob)
                    Players[x].remaining_prob -= Players[x].B[j]
            Players[x].B[-1] = Players[x].remaining_prob
            Players[x].vengefulness = random.random()
        else:
            if Players[x].DS < 0:
                Players[x].update2 = 1
                Players[x].learn_time += 1
                Players[x].B[Players[x].index_b] = max(Players[x].B[Players[x].index_b]-LS, 0)
                Players[x].B[0] = min(Players[x].B[0] + LS, 1)
            else:
                Players[x].B[Players[x].index_b] = min(np.max(Players[x].B[Players[x].index_b])+LS, 1)
                Players[x].B[0] = max(Players[x].B[0] - LS, 0)
            for m in range(len(Players[x].B)):
                Players[x].B[m] *= (1 / sum(Players[x].B))
            if Players[x].POS > Players[x].PS:
                Players[x].vengefulness = max(Players[x].vengefulness - LS, 0)
            else:
                Players[x].vengefulness = min(Players[x].vengefulness + LS, 1)

def BVL_update2(x):  #策略更新b：无差异地更新所有违法策略；关注邻居平均收益；B和V同时更新；探索率=0.01
    ave_NTS = 0.0
    for i in range(0, neighbors_number):
        ave_NTS += Players[Players[x].neighbors[i]].TS
    ave_NTS /= neighbors_number
    if Players[x].TS < ave_NTS:
        er = random.random()
        if er < ER:
            # Players[x].B = np.random.dirichlet(np.ones(num_strat), size=1)[0]
            Players[x].B[0] = random.uniform(0, 1)
            # Players[x].B[0] = 0.5
            Players[x].remaining_prob = 1 - Players[x].B[0]
            if num_strat > 1:
                for j in range(1, num_strat):
                    Players[x].B[j] = random.uniform(0, Players[x].remaining_prob)
                    Players[x].remaining_prob -= Players[x].B[j]
            Players[x].B[-1] = Players[x].remaining_prob
            Players[x].vengefulness = random.random()
        else:
            if Players[x].DS < 0:
                Players[x].B[0] = min(1, Players[x].B[0] + LS)
                for i in range(len(Players[x].B)):
                    if i != 0:
                        Players[x].B[i] = max(0, Players[x].B[i]-LS/(num_strat-1))
            else:
                Players[x].B[0] = max(0, Players[x].B[0] - LS)
                for i in range(len(Players[x].B)):
                    if i != 0:
                        Players[x].B[i] = min(1, Players[x].B[i] + LS / (num_strat - 1))
            for m in range(len(Players[x].B)):
                Players[x].B[m] *= (1 / sum(Players[x].B))
            if Players[x].POS > Players[x].PS:
                Players[x].vengefulness = max(Players[x].vengefulness - LS, 0)
            else:
                Players[x].vengefulness = min(Players[x].vengefulness + LS, 1)

def BVL_update3(x):  #策略更新c：有差异diff地更新所有违法策略；关注邻居平均收益；B和V同时更新；探索率=0.01
    ave_NTS = 0.0
    for i in range(0, neighbors_number):
        ave_NTS += Players[Players[x].neighbors[i]].TS
    ave_NTS /= neighbors_number
    if Players[x].TS < ave_NTS:
        er = random.random()
        if er < ER:
            Players[x].B = np.random.dirichlet(np.ones(num_strat), size=1)[0]
            Players[x].vengefulness = random.random()
        else:
            if Players[x].DS < 0:
                Players[x].B[0] = min(1, Players[x].B[0] + LS)
                Players[x].B[Players[x].index_b] = max(0, Players[x].B[Players[x].index_b] - diff*LS)
                for i in range(len(Players[x].B)):
                    if i != 0 and i != Players[x].index_b:
                        Players[x].B[i] = max(0, Players[x].B[i]-(1-diff)*LS/(num_strat-2))
            else:
                Players[x].B[0] = max(0, Players[x].B[0] - LS)
                Players[x].B[Players[x].index_b] = min(1, Players[x].B[Players[x].index_b] + diff*LS)
                for i in range(len(Players[x].B)):
                    if i != 0 and i != Players[x].index_b:
                        Players[x].B[i] = min(1, Players[x].B[i] + (1-diff)*LS / (num_strat - 2))
            for m in range(len(Players[x].B)):
                Players[x].B[m] *= (1 / sum(Players[x].B))
            if Players[x].POS > Players[x].PS:
                Players[x].vengefulness = max(Players[x].vengefulness - LS, 0)
            else:
                Players[x].vengefulness = min(Players[x].vengefulness + LS, 1)

def Dynamic_update(x):  #动态策略更新：根据DS的大小动态更新b和b0；关注邻居平均收益；B和V同时更新；探索率=0.01
    ave_NTS = 0.0
    for i in range(0, neighbors_number):
        ave_NTS += Players[Players[x].neighbors[i]].TS
    ave_NTS /= neighbors_number
    if Players[x].TS < ave_NTS:
        er = random.random()
        if er < ER:
            Players[x].B = np.random.dirichlet(np.ones(num_strat), size=1)[0]
            Players[x].vengefulness = random.random()
        else:
            if Players[x].DS0 < 0:
                Players[x].B[Players[x].index_b] = max(Players[x].B[Players[x].index_b]-(Players[x].DS0/Players[x].DS_min)*LS, 0)
                Players[x].B[0] = min(Players[x].B[0] + (Players[x].DS0/Players[x].DS_min)*LS, 1)
            else:
                Players[x].B[Players[x].index_b] = min(np.max(Players[x].B[Players[x].index_b])+
                                                       (Players[x].DS0/Players[x].DS_max)*LS, 1)
                Players[x].B[0] = max(Players[x].B[0] - (Players[x].DS0/Players[x].DS_max)*LS, 0)
            for m in range(len(Players[x].B)):
                Players[x].B[m] *= (1 / sum(Players[x].B))
            if Players[x].POS > Players[x].PS:
                Players[x].vengefulness = max(Players[x].vengefulness - LS, 0)
            else:
                Players[x].vengefulness = min(Players[x].vengefulness + LS, 1)

def Boltzmann(x):  #玻尔兹曼：根据平均收益数组更新被选中的概率，然后随机采样；不关注邻居收益；B和V分别更新；V的探索率=0.01
    ratio_sum = 0
    for i in range(0, len(Players[x].B)):
        ratio_sum += np.exp(Players[x].mean_reward[i] / tau)
    for i in range(0, len(Players[x].B)):
        Players[x].B[i] = np.exp(Players[x].mean_reward[i] / tau) / ratio_sum  #问题就出在/ ratio_sum上，但是ave_B运行时-inf？？？
        # Players[x].B[i] = np.exp(Players[x].mean_reward[i] / tau) / np.sum(np.exp(Players[x].mean_reward[j] / tau)
        #                                                                    for j in range(len(Players[x].B)))
    Players[x].boldness = random.choice(Players[x].B)
    # Players[x].boldness = random.choice(Players[x].B[1:])
    Players[x].index_b = np.where(np.isclose(Players[x].B, Players[x].boldness))[0][0]
    # Players[x].index_b = np.where(Players[x].B == Players[x].boldness)[0][0]
    er = random.random()
    if er < ER:
        Players[x].vengefulness = random.random()
    else:
        if Players[x].POS > Players[x].PS:
            Players[x].vengefulness = max(Players[x].vengefulness - LS, 0)
        else:
            Players[x].vengefulness = min(Players[x].vengefulness + LS, 1)

def Epsilon_greedy(x):  #epsilon-贪婪：根据平均收益数组进行探索或利用；不关注邻居收益；B和V分别更新；探索率分别为0.1和0.01
    ep = random.random()
    if ep < epsilon:
        Players[x].boldness = random.choice(Players[x].B)
        Players[x].index_b = np.where(Players[x].B == Players[x].boldness)[0][0]
    else:
        Players[x].max_reward = max(Players[x].mean_reward)
        Players[x].index_b = np.where(Players[x].mean_reward == Players[x].max_reward)[0][0]
        Players[x].boldness = Players[x].B[Players[x].index_b]
    er = random.random()
    if er < ER:
        Players[x].vengefulness = random.random()
    else:
        if Players[x].POS > Players[x].PS:
            Players[x].vengefulness = max(Players[x].vengefulness - LS, 0)
        else:
            Players[x].vengefulness = min(Players[x].vengefulness + LS, 1)

def Normalized(x): #归一化：将平均收益数组归一化后赋值给B，然后随机采样；不关注邻居收益；B和V分别更新；V的探索率=0.01
    Players[x].B = Players[x].mean_reward / sum(Players[x].mean_reward) #可能存在语法错误
    Players[x].boldness = random.choice(Players[x].B)
    Players[x].index_b = np.where(Players[x].B == Players[x].boldness)[0][0]
    er = random.random()
    if er < ER:
        Players[x].vengefulness = random.random()
    else:
        if Players[x].POS > Players[x].PS:
            Players[x].vengefulness = max(Players[x].vengefulness - LS, 0)
        else:
            Players[x].vengefulness = min(Players[x].vengefulness + LS, 1)

def Epsilon_greedy_B(x):  #基于epsilon-贪婪：DS同时用于更新平均收益数组和B(四种方案)，根据1-b0>S判断违法，之后用探索利用选b；不关注邻居收益；B和V分别更新；探索率分别为0.1和0.01
    Multi_arm(x) #选择一种DS-->B的算法(前三种都是TS-->B)
    # BVL_update1(x)
    # BVL_update2(x)
    # BVL_update3(x)
    # Dynamic_update(x)
    ep = random.random()
    if ep < epsilon:
        Players[x].boldness = random.choice(Players[x].B)
        Players[x].index_b = np.where(Players[x].B == Players[x].boldness)[0][0]
    else:
        Players[x].max_reward = max(Players[x].mean_reward)
        Players[x].index_b = np.where(Players[x].mean_reward == Players[x].max_reward)[0][0]
        Players[x].boldness = Players[x].B[Players[x].index_b]
    er = random.random()
    if er < ER:
        Players[x].vengefulness = random.random()
    else:
        if Players[x].POS > Players[x].PS:
            Players[x].vengefulness = max(Players[x].vengefulness - LS, 0)
        else:
            Players[x].vengefulness = min(Players[x].vengefulness + LS, 1)

def Q_learning(x):  #基于Q-learning和epsilon-贪婪的策略更新算法，状态是epsilon-贪婪维护的平均收益数组，“利用”的是Q表
    #策略更新——Q-learning + VL
    LR = random.random()
    # if LR < ER:
    if LR < epsilon:
        # Players[x].B = np.random.dirichlet(np.ones(3), size=1)[0]
        Players[x].boldness = random.choice(Players[x].B[1:])  # 从第2个元素开始
        Players[x].index_b = np.where(Players[x].B == Players[x].boldness)[0][0]  # boldness在B中的下标
    else:
        Players[x].max_reward = max(Players[x].mean_reward)
        Players[x].index_b = np.where(Players[x].mean_reward == Players[x].max_reward)[0][0]  # max_reward在mean_reward中的下标
        Players[x].boldness = Players[x].B[Players[x].index_b]
    if LR < ER:
        Players[x].vengefulness = random.random()
    else:
        if Players[x].POS > Players[x].PS:
            if Players[x].vengefulness - LS <= 0:
                Players[x].vengefulness = 0
            else:
                Players[x].vengefulness = Players[x].vengefulness - LS
        else:
            if Players[x].vengefulness + LS >= 1:
                Players[x].vengefulness = 1
            else:
                Players[x].vengefulness += LS
    #策略选择——epsilon-贪婪算法
    if np.random.uniform() < epsilon:
        action = np.random.randint(num_strat)
    else:
        action = np.argmax(Players[x].q_table)
    return action

if __name__ == "__main__":
    stragey_data = [[] for _ in range(Separate_Run)]  #存储所有智能体在所有时间步上的违法策略
    illegal_data = [[] for _ in range(Separate_Run)]  #存储所有智能体在所有时间步上的违法量
    bepunished_data = [[] for _ in range(Separate_Run)]  #存储所有智能体在所有时间步上的惩罚损失
    DS0_data = [[] for _ in range(Separate_Run)]  # 存储所有智能体在所有时间步上的违法收益
    update1_data = [[] for _ in range(Separate_Run)]   #存储所有智能体在所有时间步上的学习情况（只需满足低于邻居平均收益）
    update2_data = [[] for _ in range(Separate_Run)]  # 存储所有智能体在所有时间步上的学习情况（只有在真正更新B时）
    # illegal_strategies_distribution_total = np.zeros((Separate_Run, 2))
    # illegal_strategies_distribution_total = np.zeros((TryTime, Separate_Run, 2))
    # illegal_strategies_distribution_total = [[0, 0] * Separate_Run for _ in range(TryTime)]
    labels = ['Strategy {}'.format(i) for i in range(num_strat)]
    illegal_strategies_distribution_total = np.zeros((Separate_Run, len(labels)))
    print('最初的策略分布：', illegal_strategies_distribution_total)
    print('\n')

    aveB = [0] * Separate_Run  #存储10次实验在每轮的平均B,一共1000轮
    aveV = [0] * Separate_Run  # 存储10次实验在每轮的平均V,一共1000轮
    # ave_B = [0] * Separate_Run * TryTime  # 存储10*1000个平均B
    ave_B = [[0] * Separate_Run for _ in range(TryTime)]  # 存储10*1000个平均B
    # ave_V = [0] * Separate_Run * TryTime  # 存储10*1000个平均V
    ave_V = [[0] * Separate_Run for _ in range(TryTime)]  # 存储10*1000个平均V

    AvgB = [0] * TryTime  #存储10次实验在最后一轮的平均B
    AvgV = [0] * TryTime  #存储10次实验在最后一轮的平均V
    B = 0.0      #10个平均值之和
    V = 0.0
    avg_B = 0.0  #10个平均值(最后100轮所有智能体)的平均值
    avg_V = 0.0
    max_B = 0.0  #10个平均值中的最大值
    max_V = 0.0
    min_B = 1.0  #10个平均值中的最小值
    min_V = 1.0
    # 绘图变量
    strategy_distribution_total = []  #从策略分布的角度分析时用到的

    offender_num = []
    offend_amount = []
    hurt_amount = []
    punisher_num = []
    punish_amount = []
    mateoffender_num = []
    matepunisher_num = []
    total_DS = []
    total_PS = []
    total_POS = []

    SSS = []
    bbb = []
    III = []

    B_list = [i for i in range(num_strat)]  # 包含num_strat个元素下标的列表


    for c in range(0, SIZE):
        Player = Ag()
        Players.append(Player)
    lattice()
    for p in range(0, SIZE):
        print(p, "的邻居", end=" ")
        for q in range(0, neighbors_number):
            print(Players[p].neighbors[q], end=" ")
        print('\n')
    for i in tqdm(range(TryTime)):
        sumB = 0.0  #第i次实验所有轮的所有参与者的1-b0之和
        sumV = 0.0
        Initial()
        strategy_distribution = []  #从策略分布(其实是平均违法水平)的角度分析时用到的
        # mean_b_values_smooth_2 = []
        # mean_b_values_smooth_8 = []
        # mean_b_values_smooth_14 = []
        # mean_b_values_smooth_20 = []
        interpolation_results = []
        interpolation_results2 = []
        interpolation_results8 = []

        interpolation_results_dict = {}
        num_strat_values2 = []
        interpolation_result_values2 = []
        num_strat_values8 = []
        interpolation_result_values8 = []

        for j in range(0, Separate_Run):
            tau = init_tau * math.exp(-atten_factor * Separate_Run)
            offender_n = 0
            offend_a = 0
            hurt_a = 0
            punisher_n = 0
            punish_a = 0
            mateoffender_n = 0
            matepunisher_n = 0
            total_D = 0
            total_P = 0
            total_PO = 0

            totalB = 0  # 累计一轮中所有智能体的B，一轮结束后置为0
            totalV = 0  # 累计一轮中所有智能体的V
            for l in range(0, SIZE):
                Players[l].DS_max = 4 * (num_strat - 1) * (T * (num_strat - 1)/sum(range(1, num_strat)))
                Players[l].DS_min = 4 * (num_strat - 1) * (T * (num_strat - 1)/sum(range(1, num_strat))) - \
                                    4 * len(Players[l].neighbors) * (num_strat - 1) * (P * (num_strat -
                                    1)/sum(range(1, num_strat)))

            for l in range(0, SIZE):
                Players[l].DDS = 0  #一个时间步结束之后清零，代表实际违法量
                Players[l].PPS = 0
                Players[l].DS0 = 0
                Players[l].update1 = 0
                Players[l].update2 = 0
                # Interact_proportional(l)
                Interact_average(l)
                SSS.append(Players[l].S)
                bbb.append(Players[l].boldness)
                III.append(Players[l].index_b)

                # totalB += sum(i * b for i, b in enumerate(Players[l].B))  # 平均违法水平
                # totalB += sum(i * b for i, b in enumerate(Players[l].B)) / sum(range(len(Players[l].B))) #平均违法水平
                totalB += sum(i * (T * (num_strat - 1) / sum(range(1, num_strat))) * b for i, b in enumerate(Players[l].B))  # 平均违法量（新指标）
                totalV += Players[l].vengefulness
                # totalB += 1- Players[l].B[0]  #违法概率
                # totalB += Players[l].index_b * (T * (num_strat - 1)/sum(range(1, num_strat)))  #违法量
                # totalB += 1 if 1 - Players[l].B[0] > Players[l].S else 0 #违法者数量

            # 将每个时间步上的所有智能体的违法策略、违法量、惩罚量分别存储在一个二维数组中
            for l in range(0, SIZE):
                stragey_data[j].append(Players[l].index_b)
                illegal_data[j].append(Players[l].DDS)
                bepunished_data[j].append(Players[l].PPS)
                DS0_data[j].append(Players[l].DS0)

            ave_B[i][j] = totalB / SIZE  # 当前实验i的当前时间步j所有智能体的平均违法量（新指标）
            # aveB[j] = totalB #违法者数量不需要取平均
            ave_V[i][j] = totalV / SIZE

            # 过程中的策略分布演变
            illegal_strategies_distribution = []
            # print('每一轮开始前的当前轮次策略分布：', illegal_strategies_distribution)
            # print('\n')

            for k in range(num_strat):
                strategy_counts = 0
                for l in range(0, SIZE):
                    if Players[l].index_b == k:
                        strategy_counts += 1
                strategy_probabilities = strategy_counts / SIZE
                illegal_strategies_distribution.append(strategy_probabilities)
            # illegal_strategies_distribution_total[i][j] = illegal_strategies_distribution
            # print('当前轮次的策略分布：', illegal_strategies_distribution)
            # print('\n')

            illegal_strategies_distribution_total[j] = illegal_strategies_distribution
            # print('当前轮次的总策略分布：', illegal_strategies_distribution_total)
            # print('\n')


            # 最后一轮的策略分布结果（从策略分布角度分析时用到的）
            if j == Separate_Run - 1:
                for k in range(num_strat):
                    strategy_counts = 0
                    for l in range(0, SIZE):
                        if k == Players[l].index_b:
                            strategy_counts += 1
                            # strategy_counts = Counter(Players[l].B[k])
                    # strategy_counts = Counter(Players[l].B[k] for l in range(SIZE))
                    strategy_probabilities = strategy_counts / SIZE
                    # strategy_probabilities = [strategy_counts[g] / SIZE for g in sorted(strategy_counts.keys())]
                    strategy_distribution.append(strategy_probabilities)
                # print("策略数量：", num_strat, "概率分布：", strategy_distribution)

            # 让sumB和sumV代表最后100轮的平均结果吧，所有轮次肯定是不合理的
            if j > Separate_Run - 100:
                for l in range(0, SIZE):
                    # sumB += 1-Players[l].B[0]
                    # sumB += Players[l].B[Players[l].index_b]
                    # sumB += sum(i * (T * (num_strat - 1) / sum(range(1, num_strat))) * b for i, b in enumerate(Players[l].B))  # 统计的是一次实验所有时间步所有智能体的B，这有什么意义？
                    # 用于验证二元时随着邻居数量的增加，收敛结果是否原模型一致
                    sumB += sum(Players[l].B[1:])
                    sumV += Players[l].vengefulness

            for l in range(0, SIZE):  #多臂和abc:遍历计算总分；玻尔兹曼或epsilon-贪婪或归一化:维护Q表或者平均收益数组
                Players[l].TS = Players[l].TS + Players[l].DS + Players[l].POS + Players[l].PS
                Players[l].TS0 = Players[l].TS0 + Players[l].DS0 + Players[l].POS0 + Players[l].PS0

                # 维护平均收益数组和被选次数数组
                # if Players[l].DS0 > 0:
                #     Players[l].mean_reward[Players[l].index_b] = (Players[l].mean_rewrad[Players[l].index_b]
                #         * Players[l].num_chosen[Players[l].index_b] + Players[l].DS0) / (
                #         Players[l].num_chosen[Players[l].index_b] + 1)  # 目前的平均收益=(历史平均收益*历史选中次数+新奖励)/(历史选中次数+1)
                #     Players[l].num_chosen[Players[l].index_b] += 1
                # else:
                #     Players[l].mean_reward[0] = (Players[l].mean_reward[0] * Players[l].num_chosen[0] -
                #         Players[l].DS0) / (Players[l].num_chosen[0] + 1)  # 目前的平均收益=(历史平均收益*历史选中次数+新奖励)/(历史选中次数+1)
                #     Players[l].num_chosen[0] += 1

            for l in range(0, SIZE):
                # Multi_arm(l)
                BVL_update1(l)
                # BVL_update2(l)
                # BVL_update3(l)
                # Dynamic_update(l)
                # Boltzmann(l)
                # Epsilon_greedy(l)
                # Normalized(l)
                # Epsilon_greedy_B(l)
                # Q_learning(l)
                Players[l].DS0 = 0  #用于更新平均收益数组(或者新的总收益/新的被选次数)或Q表
                Players[l].TS0 = 0
                Players[l].PS0 = 0
                Players[l].POS0 = 0
                # 每个时间步上的所有智能体的学习情况（包括探索和不包括探索）存储在一个二维数组中
                update1_data[j].append(Players[l].update1)
                update2_data[j].append(Players[l].update2)

        # offender_num.append(offender_n) #10*1000个数据
            # offend_amount.append(offend_a)
            # hurt_amount.append(hurt_a)
            # punisher_num.append(punisher_n)
            # punish_amount.append(punish_a)
            # mateoffender_num.append(mateoffender_n)
            # matepunisher_num.append(matepunisher_n)
            # total_DS.append(total_D)
            # total_PS.append(total_P)
            # total_POS.append(total_PO)

        avepro_offend = 0
        for l in range(0, SIZE):
            avepro_offend += 1 - Players[l].B[0]
        print("在策略数量等于", num_strat, "时的平均违法概率：", avepro_offend / SIZE)

        offender_num.append(offender_n)
        offend_amount.append(offend_a)
        AvgB[i] = sumB / (SIZE * 100)  # 第i次实验最后100轮的的平均B
        AvgV[i] = sumV / (SIZE * 100)

        print(AvgB[i], "  ", AvgV[i], "  ", end=" ")
        print(AvgB[i], "  ", AvgV[i], "  ", end=" ", file=doc)
        print('\n')
        print('\n', file=doc)  #输出10次实验的AvgB[i]和AvgV[i]到baseline.txt中
        if AvgB[i] >= max_B:
            max_B = AvgB[i]
        if AvgV[i] >= max_V:
            max_V = AvgV[i]
        if AvgB[i] <= min_B:
            min_B = AvgB[i]
        if AvgV[i] <= min_V:
            min_V = AvgV[i]
        B += AvgB[i]  # 10次实验的平均B之和
        V += AvgV[i]

        # 一次实验结束后，将二维列表数据存储在一个DataFrame中，并将DataFrame导出到Excel文件中
        # 由于需要进行10次单独实验，因此暂时将此部分注释掉
        # df = pd.DataFrame(stragey_data, index=range(Separate_Run), columns=range(SIZE))
        # df.to_excel("stragey_data8+2.xlsx", index_label="Time Step")
        # df = pd.DataFrame(illegal_data, index=range(Separate_Run), columns=range(SIZE))
        # df.to_excel("illegal_data8+2.xlsx", index_label="Time Step")
        # df = pd.DataFrame(bepunished_data, index=range(Separate_Run), columns=range(SIZE))
        # df.to_excel("bepunished_data8+2.xlsx", index_label="Time Step")
        # df = pd.DataFrame(DS0_data, index=range(Separate_Run), columns=range(SIZE))
        # df.to_excel("DS0_data8+2.xlsx", index_label="Time Step")
        # df = pd.DataFrame(update1_data, index=range(Separate_Run), columns=range(SIZE))
        # df.to_excel("update1_data8+2.xlsx", index_label="Time Step")
        # df = pd.DataFrame(update2_data, index=range(Separate_Run), columns=range(SIZE))
        # df.to_excel("update2_data8+2.xlsx", index_label="Time Step")

    # 绘制策略分布随时间步的演变折线图
    plt.figure(figsize=(8, 6))
    # cumulative_data = np.cumsum(illegal_strategies_distribution_total, axis=1)

    # for i in range(num_strat):
    #     print('第', i, '列数据:', illegal_strategies_distribution_total[:, i])
    #     print('\n')

    labels = ['Strategy {}'.format(i) for i in range(num_strat)]
    moving_average_window = 10  # 设置移动平均的窗口大小
    for i in range(0, num_strat):
        moving_average = np.convolve(illegal_strategies_distribution_total[:, i], np.ones(moving_average_window) / moving_average_window, mode='valid')
        plt.plot(range(moving_average_window, Separate_Run + 1), moving_average, label=labels[i])
    plt.xlabel('Time Steps')
    plt.ylabel('Distribution of Illegal Strategies')
    plt.title('Evolution of the Distribution of Illegal Strategies')
    plt.legend()
    plt.show()

    # 绘制策略分布随时间步的演变堆叠面积图
    new_array = [
        illegal_strategies_distribution_total[0],
        illegal_strategies_distribution_total[100],
        illegal_strategies_distribution_total[200],
        illegal_strategies_distribution_total[500],
        illegal_strategies_distribution_total[999]
    ]
    print("new array:", new_array)

    # 为方便实验，先注释掉
    # # stacked_data = np.cumsum(illegal_strategies_distribution_total[:, 1:], axis=1)
    # stacked_data = np.cumsum(illegal_strategies_distribution_total, axis=1)  #包含不违法的策略
    # # stacked_data = np.cumsum(new_array, axis=1)  # 包含不违法的策略
    # stacked_data_normalized = stacked_data / np.sum(stacked_data, axis=1, keepdims=True)  #归一化处理（前提是包含不违法的策略）
    # # plt.figure()
    # plt.figure(figsize=(8, 6))
    # # plt.stackplot(range(Separate_Run), stacked_data.T,labels=['Strategy 1', 'Strategy 2', 'Strategy 3', 'Strategy 4', 'Strategy 5', 'Strategy 6'])
    # plt.stackplot(range(Separate_Run), stacked_data_normalized.T, labels=['Strategy 1', 'Strategy 2', 'Strategy 3', 'Strategy 4', 'Strategy 5', 'Strategy 6'])
    # # plt.stackplot(range(5), stacked_data_normalized.T, labels=['Strategy 1', 'Strategy 2', 'Strategy 3', 'Strategy 4', 'Strategy 5', 'Strategy 6'])
    # # plt.stackplot(range(Separate_Run), stacked_data_normalized.T[1:, :],labels=['Strategy 1', 'Strategy 2', 'Strategy 3', 'Strategy 4', 'Strategy 5', 'Strategy 6'])
    # # plt.legend(loc='upper right')
    # plt.xlabel('Time Step')
    # plt.ylabel('Distribution of Illegal Strategies')
    # plt.title('Evolution of the Distribution of Illegal Strategies')
    # plt.legend(loc='upper left')
    # plt.show()

    print(illegal_strategies_distribution_total[0])
    print(illegal_strategies_distribution_total[100])
    print(illegal_strategies_distribution_total[200])
    print(illegal_strategies_distribution_total[500])
    print(illegal_strategies_distribution_total[999])


    #绘制平均违法水平、平均违法概率、平均违法量、违法者数量随时间步演变的曲线
    # print(ave_B)
    # print('\n')
    # data_matrix = np.array(ave_B).reshape(TryTime, Separate_Run)
    # aveB = np.mean(data_matrix, axis=0)
    aveB = np.mean(ave_B, axis=0)  # 按列求平均值
    aveV = np.mean(ave_V, axis=0)
    # plt.plot(range(1, Separate_Run + 1), aveB.tolist())
    # plt.plot(range(1, Separate_Run + 1), aveV.tolist())

    # 使用移动平均技术使得上述曲线更加平缓
    moving_average_window = 40  # 设置移动平均的窗口大小
    # 平均违法量的演化
    moving_average1 = np.convolve(aveB, np.ones(moving_average_window) / moving_average_window, mode='valid')
    plt.plot(range(moving_average_window, Separate_Run + 1), moving_average1)
    plt.xlabel('Time Steps')
    plt.ylabel('Average Violation Volume')
    # plt.ylabel('Average Probability of Violation')
    # plt.ylabel('Average Amount of Violations')
    # plt.ylabel('Number of Offenders')
    plt.title('Group Behavior Evolution')
    plt.show()

    # 平均举报水平的演化
    moving_average2 = np.convolve(aveV, np.ones(moving_average_window) / moving_average_window, mode='valid')
    plt.plot(range(moving_average_window, Separate_Run + 1), moving_average2)
    plt.xlabel('Time Steps')
    plt.ylabel('Average Reporting Level')
    # plt.ylabel('Average Probability of Violation')
    # plt.ylabel('Average Amount of Violations')
    # plt.ylabel('Number of Offenders')
    plt.title('Group Behavior Evolution')
    plt.show()


    print('aveB=', aveB.tolist())
    print('\n')
    print('aveV=', aveV.tolist())


    # average_strategy_distribution = [
    #     [sum(strategy_distribution_total[k][j] for k in range(TryTime)) / TryTime
    #      for j in range(len(strategy_distribution_total))]
    #     for i in range(len(strategy_distribution_total[0]))
    # ]

    # average_strategy_distribution = [
    #     sum(strategy_distribution_total[k][j] for k in range(TryTime)) / TryTime
    #     for j in range(len(strategy_distribution_total[0]))
    # ]
    # print(num_strat, "元时运行", TryTime, "次单独实验后的平均概率分布情况：", average_strategy_distribution)

    # print(offend_amount)
    # print(offender_num)
    # print("平均违法量：", sum(offend_amount)/10/SIZE)
    # print("总违法者数量)：", sum(offender_num)/10)
    avg_B = B / TryTime  # 10个平均值的平均值，这里输出的是新的指标——平均违法量了
    avg_V = V / TryTime
    print("邻居数量：", neighbors_number)
    print("最大值为：", max_B, "  ", max_V, "  ", end=" ")
    print('\n')
    print("平均值为：", avg_B, "  ", avg_V, "  ", end=" ")
    print('\n')
    print("最小值为：", min_B, "  ", min_V, "  ", end=" ")
    print('\n')
    # 输出10次实验的max_B、max_V、avg_B、avg_V、min_B和min_V到baseline.txt中
    print("最大值为：", max_B, "  ", max_V, "  ", end=" ", file=doc)
    print('\n', file=doc)
    print("平均值为：", avg_B, "  ", avg_V, "  ", end=" ", file=doc)
    print('\n', file=doc)
    print("最小值为：", min_B, "  ", min_V, "  ", end=" ", file=doc)
    print('\n', file=doc)
    doc.close()
    # 输出10次实验的max_B、max_V、avg_B、avg_V、min_B和min_V到experiment_results.xlsx中
    result = {'number fo strategies': num_strat, 'neighborhood size': neighbors_number/2, 'Max Boldness': max_B, 'Average Boldness': avg_B, 'Min Boldness': min_B, 'Max Vengefulness': max_V, 'Average Vengefulness': avg_V, 'Min Vengefulness': min_V}
    df = df.append(result, ignore_index=True)
    df.to_excel('experiment_results22.xlsx', index=False)
    # # 将包含10*1000个数据的offender_num转换成10*1000的二维数组，并求每个时间步在10次实验中的平均值
    # data = np.array(offender_num).reshape((TryTime, Separate_Run)).T
    # avg_data = np.mean(data, axis=1).tolist()
    # data1 = np.array(offend_amount).reshape((TryTime, Separate_Run)).T
    # avg_data1 = np.mean(data1, axis=1).tolist()

    # # 绘制中间变量
    # plt.plot(range(Separate_Run), avg_data, label='num of offender')
    # plt.plot(range(Separate_Run), avg_data1, label='amount of offend')
    # plt.xlabel('Time step')
    # plt.ylabel('Intermediate variables')
    # plt.legend()
    # plt.show()

    # 绘制S、B或者V的概率分布
    S_values = [Players[i].S for i in range(SIZE)]
    # B_values = [1 - Players[i].B[0] for i in range(SIZE)]
    B_values = [sum(i * b for i, b in enumerate(Players[l].B)) / sum(range(len(Players[l].B)))for l in range(SIZE)]
    V_values = [Players[i].vengefulness for i in range(SIZE)]
    classified_data = {i / 10: [] for i in range(11)}
    for s, b in zip(S_values, B_values):
        category = round(s * 10) / 10
        classified_data[category].append(b)
    mean_b_values = [np.mean(classified_data[i]) if classified_data[i] else 0 for i in classified_data]

    for s, v in zip(S_values, V_values):
        category = round(s * 10) / 10
        classified_data[category].append(v)
    mean_v_values = [np.mean(classified_data[i]) if classified_data[i] else 0 for i in classified_data]
    # 修改mean_b_values
    for i in range(11):
        if mean_b_values[i] == 0:
            if i != 0 and i != 10:
                mean_b_values[i] = (mean_b_values[i - 1] + mean_b_values[i + 1]) / 2
            elif i == 0:
                mean_b_values[i] = mean_b_values[i + 1]
            elif i == 10:
                mean_b_values[i] = mean_b_values[i - 1]

    for i in range(11):
        if mean_v_values[i] == 0:
            if i != 0 and i != 10:
                mean_v_values[i] = (mean_v_values[i - 1] + mean_v_values[i + 1]) / 2
            elif i == 0:
                mean_v_values[i] = mean_v_values[i + 1]
            elif i == 10:
                mean_v_values[i] = mean_v_values[i - 1]

    S_categories = [i / 10 for i in range(11)]
    S_categories_smooth = np.linspace(0, 1, 100)
    interpolation_function_b = interp1d(S_categories, mean_b_values, kind='cubic')
    interpolation_function_v = interp1d(S_categories, mean_v_values, kind='cubic')
    # interpolation_results.append((num_strat, interpolation_function_b(S_categories_smooth)))
    interpolation_results.append((num_strat, interpolation_function_v(S_categories_smooth)))
    # interpolation_results_dict = {f'num_strat_{num_strat}': result for num_strat, result in interpolation_results}

    # interpolation_results[num_strat] = interpolation_function(S_categories_smooth)
    # if num_strat == 2:
    #     mean_b_values_smooth_2 = interpolation_function(S_categories_smooth)
    # elif num_strat == 8:
    #     mean_b_values_smooth_8 = interpolation_function(S_categories_smooth)
    # elif num_strat == 14:
    #     mean_b_values_smooth_14 = interpolation_function(S_categories_smooth)
    # elif num_strat == 20:
    #     mean_b_values_smooth_20 = interpolation_function(S_categories_smooth)
    # else:
    #     print(num_strat)

    # plt.plot(S_categories, mean_b_values, marker='o', linestyle='-', color='b')  # 折线图
    # plt.plot(S_categories_smooth, mean_b_values_smooth_2, color='b', label='Illegal strategy space equals 2')
    # plt.plot(S_categories_smooth, mean_b_values_smooth_8, color='r', label='Illegal strategy space equals 8')
    # plt.plot(S_categories_smooth, mean_b_values_smooth_14, color='g', label='Illegal strategy space equals 14')
    # plt.plot(S_categories_smooth, mean_b_values_smooth_20, color='y', label='Illegal strategy space equals 20')
    # for num_strat, interpolation_result in interpolation_results.items():
    #     plt.plot(S_categories_smooth, interpolation_result, label=f'Illegal strategy space equals {num_strat}')
    # for num_strat, interpolation_result in interpolation_results:
    #     plt.plot(S_categories_smooth, interpolation_result, label=f'Illegal strategy space equals {num_strat}')

    # 写2
    # df = pd.DataFrame.from_dict(interpolation_results_dict)
    # file_path = 'interpolation_results2.xlsx'
    # # df.to_excel(file_path, index=False)
    # df.to_excel(file_path, index=False, engine='openpyxl')

    #写8
    # df = pd.DataFrame.from_dict(interpolation_results_dict)
    # file_path = 'interpolation_results8.xlsx'
    # # df.to_excel(file_path, index=False)
    # df.to_excel(file_path, index=False, engine='openpyxl')

    # for num_strat, interpolation_result in interpolation_results:
    #     print(f'num_strat={num_strat}, interpolation_result={interpolation_result}')
    # for num_strat, interpolation_result in interpolation_results:
    #     print(f'num_strat={num_strat}, interpolation_result={interpolation_result}')
    # for num_strat, interpolation_result in interpolation_results:
    #     if num_strat not in result_dict:
    #         result_dict[num_strat] = [interpolation_result]
    #     else:
    #         result_dict[num_strat].append(interpolation_result)
    # plt.plot(S_categories_smooth, result_dict[2], label=f'Illegal strategy space equals 2')

    # 读2
    # file_path = 'interpolation_results2.xlsx'
    # df = pd.read_excel(file_path, engine='openpyxl')
    # num_strat_values2 = df[1].values
    # interpolation_result_values2 = df[1].values
    # print(num_strat_values2)
    # print(interpolation_result_values2)

    # 读8
    # file_path = 'interpolation_results8.xlsx'
    # df = pd.read_excel(file_path, engine='openpyxl')
    # num_strat_values8 = df['num_strat_8'].values
    # interpolation_result_values8 = df['num_strat_8'].values


    # file_path = 'interpolation_results8.xlsx'
    # df = pd.read_excel(file_path)
    # num_strat_values8 = df['num_strat'].values
    # interpolation_result_values8 = df['interpolation_result'].values

    # 画2
    # plt.plot(S_categories_smooth, interpolation_result_values2, label=f'Illegal strategy space equals 2')

    # 画8
    # for num_strat, interpolation_result in interpolation_results8:
    #     plt.plot(S_categories_smooth, interpolation_result, label=f'Illegal strategy space equals 8')

    # 为实验方便，先注释掉
    # for num_strat, interpolation_result in interpolation_results:
    #     plt.plot(S_categories_smooth, interpolation_result, label=f'Illegal strategy space equals {num_strat}')
    #
    # # plt.plot(num_strat_values, interpolation_result_values, marker='o', linestyle='-', color='b')
    # plt.xlabel('S')
    # plt.ylabel('Average V Value')
    # plt.title('Average V Value in Different S')
    # plt.xticks(np.arange(0, 1.1, 0.2))
    # plt.grid(True)
    # plt.legend()
    # plt.show()

    # for l in range(0, SIZE):
    #     print(Players[l].S, sum(i * b for i, b in enumerate(Players[l].B)) / sum(range(len(Players[l].B))))
    #     print('\n')

    # for i in range(num_strat):
    #     for l in range(0, SIZE):
    #         if Players[l].index_b == i:
    #             print()

    # 为实验方便，先注释掉
    # print("输出最后一次实验中所有智能体的策略下标、惩罚量、违法收益和学习时间")  # 惩罚量、违法收益和学习时间都是所有时间步累加的
    # print('\n')

    # 为实验方便，先注释掉
    # for l in range(0, SIZE):
    #     print(Players[l].index_b, Players[l].PPS, Players[l].DS, Players[l].learn_time)
    #     print('\n')
    for i in range(num_strat):
        DDS_i = 0
        PPS_i = 0
        DS_i = 0
        learn_time_i = 0  # 这里的学习时间只有在DS<0时进行更新时才会+1
        num_i = 0
        for l in range(0, SIZE):
            if Players[l].index_b == i:
                DDS_i += Players[l].DDS
                PPS_i += Players[l].PPS
                DS_i += Players[l].DS
                learn_time_i += Players[l].learn_time
                num_i += 1
        # print("违法水平为", i, "的平均违法量、平均惩罚量、平均违法收益和平均学习时间：", DDS_i/num_i,  PPS_i/num_i, DS_i/num_i, learn_time_i/num_i)
        # print("违法水平为", i, "的平均惩罚量：", PPS_i / num_i)

        # 为实验方便，先注释掉
        # print("违法水平为", i, "的平均惩罚量、平均违法收益和平均学习时间：", PPS_i / num_i, DS_i / num_i, learn_time_i / num_i)




