import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
from dataclasses import dataclass
from enum import Enum

# 设置中文字体和解决符号问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42



def visualize_frequency_heatmap(freq_matrix, title="LED频率分配热力图", cmap='viridis'):
    """
    简单的频率矩阵热力图可视化

    参数:
    freq_matrix: numpy数组, 频率矩阵
    title: 图表标题
    cmap: 颜色映射
    """
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 8))

    # 绘制热力图
    im = ax.imshow(freq_matrix, cmap=cmap, aspect='auto')

    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('频率 (Hz)')

    # 设置坐标轴
    n_leds = freq_matrix.shape[0]
    ax.set_xticks(np.arange(n_leds))
    ax.set_yticks(np.arange(n_leds))
    ax.set_xlabel('LED列索引')
    ax.set_ylabel('LED行索引')

    # 设置标题
    ax.set_title(title, fontsize=16, pad=20)

    # 在方格中显示频率值
    for i in range(n_leds):
        for j in range(n_leds):
            freq = freq_matrix[i, j]
            # 根据背景色亮度决定文字颜色
            color_val = im.norm(freq_matrix[i, j])
            text_color = 'white' if color_val < 0.5 else 'black'
            ax.text(j, i, f'{freq:.0f}',
                    ha='center', va='center',
                    color=text_color, fontsize=10)
    # 显示网格
    ax.set_xticks(np.arange(-0.5, n_leds, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_leds, 1), minor=True)
    ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
    plt.tight_layout()
    return fig, ax