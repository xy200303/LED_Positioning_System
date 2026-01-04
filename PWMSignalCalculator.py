"""
LED可见光通信系统仿真
版本: 1.0.0
作者: 小云 (GitHub: https://github.com/xy200303)
创建时间: 2026年
描述: 实现基于PWM调制的LED可见光通信系统仿真，包括频率分配、信号生成、信号强度计算等功能
版权声明: 本代码版权归小云所有，遵循MIT开源协议
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
from tqdm import tqdm
from scipy.spatial.distance import cdist

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 数据类型定义
# ============================================================================

class LEDOrientation(Enum):
    """LED安装方向枚举"""
    DOWNWARD = 0          # 垂直向下
    DOWNWARD_TILTED = 1   # 倾斜向下
    SPHERICAL = 2         # 球形分布


@dataclass
class LED:
    """LED灯数据结构

    属性:
        x: X坐标 (米)
        y: Y坐标 (米)
        z: Z坐标 (米)
        pwm_freq: PWM调制频率 (Hz)
        duty: 占空比 (0-1之间)
        orientation: 安装方向
        tilt_angle: 倾斜角度 (弧度)
        half_angle: 半功率角 (弧度)
        power: 发射功率 (瓦特)
    """
    x: float
    y: float
    z: float = 2.5
    pwm_freq: float = 100.0
    duty: float = 0.5
    orientation: LEDOrientation = LEDOrientation.DOWNWARD
    tilt_angle: float = 0.0
    half_angle: float = np.pi / 3
    power: float = 1.0


@dataclass
class Receiver:
    """接收器数据结构

    属性:
        x: X坐标 (米)
        y: Y坐标 (米)
        z: Z坐标 (米)
        fov: 视场角 (弧度)
        area: 接收面积 (平方米)
        gain: 接收增益 (无量纲)
    """
    x: float
    y: float
    z: float = 0.0
    fov: float = np.pi / 2
    area: float = 1e-4
    gain: float = 1.0


# ============================================================================
# 频率分配模块
# ============================================================================

def smart_grid_allocation_simple(n: int = 7, freq_min: float = 100.0,
                                freq_max: float = 1000.0) -> np.ndarray:
    """
    基于网格的智能频率分配算法

    该函数生成一个n×n的频率矩阵，确保相邻LED的频率差异最大化，
    以减少频率干扰和提高系统性能。

    算法步骤:
    1. 生成n×n个唯一频率
    2. 计算所有LED位置之间的距离矩阵
    3. 使用贪心算法分配频率，使相邻LED频率差异最大

    参数:
        n: LED网格大小 (n×n)
        freq_min: 最小频率 (Hz)
        freq_max: 最大频率 (Hz)

    返回:
        n×n的频率矩阵

    异常:
        ValueError: 输入参数无效
    """
    # 输入验证
    if n <= 0:
        raise ValueError("网格大小n必须为正整数")
    if freq_min >= freq_max:
        raise ValueError("freq_min必须小于freq_max")
    if freq_min <= 0 or freq_max <= 0:
        raise ValueError("频率必须为正数")

    n_total = n * n

    # 生成唯一频率序列
    all_freqs = np.linspace(freq_min, freq_max, n_total)

    # 创建LED位置网格
    positions = np.array([[i, j] for i in range(n) for j in range(n)])

    # 计算位置之间的距离矩阵
    dist_matrix = cdist(positions, positions, metric='euclidean')

    # 初始化频率矩阵
    freq_matrix = np.zeros((n, n), dtype=float)

    # 贪心算法分配频率
    used_positions = []
    used_freqs = []

    # 随机选择第一个位置
    first_pos = np.random.randint(0, n_total)
    first_freq = all_freqs[0]

    freq_matrix.flat[first_pos] = first_freq
    used_positions.append(first_pos)
    used_freqs.append(first_freq)

    # 剩余频率列表
    remaining_freqs = all_freqs[1:].tolist()

    # 分配剩余频率
    for _ in range(1, n_total):
        # 找到距离已分配位置最近的位置
        min_dist_sum = float('inf')
        best_pos = None

        for pos in range(n_total):
            if pos in used_positions:
                continue

            # 计算到所有已分配位置的距离和
            dist_sum = np.sum(dist_matrix[pos, used_positions])

            if dist_sum < min_dist_sum:
                min_dist_sum = dist_sum
                best_pos = pos

        if best_pos is None:
            break

        # 为最佳位置选择与相邻LED频率差异最大的频率
        best_freq = None
        max_min_diff = -1.0

        for freq in remaining_freqs:
            # 计算与所有相邻已分配LED的最小频率差异
            min_diff = float('inf')

            for used_pos in used_positions:
                if dist_matrix[best_pos, used_pos] <= np.sqrt(2) + 0.1:  # 相邻位置
                    used_freq = freq_matrix.flat[used_pos]
                    freq_diff = abs(freq - used_freq)
                    if freq_diff < min_diff:
                        min_diff = freq_diff

            if min_diff > max_min_diff:
                max_min_diff = min_diff
                best_freq = freq

        # 分配频率
        freq_matrix.flat[best_pos] = best_freq
        used_positions.append(best_pos)
        used_freqs.append(best_freq)
        remaining_freqs.remove(best_freq)

    return freq_matrix


def visualize_frequency_heatmap(freq_matrix: np.ndarray,
                                title: str = "LED频率分配热力图",
                                cmap: str = 'viridis') -> Tuple[plt.Figure, plt.Axes]:
    """
    可视化频率矩阵的热力图

    参数:
        freq_matrix: 频率矩阵 (n×n)
        title: 图表标题
        cmap: 颜色映射

    返回:
        (图形对象, 坐标轴对象)

    异常:
        TypeError: 输入类型错误
        ValueError: 输入值无效
    """
    # 输入验证
    if not isinstance(freq_matrix, np.ndarray):
        raise TypeError("freq_matrix必须是numpy数组")
    if len(freq_matrix.shape) != 2:
        raise ValueError("freq_matrix必须是二维数组")

    n_leds = freq_matrix.shape[0]

    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 8))

    # 绘制热力图
    im = ax.imshow(freq_matrix, cmap=cmap, aspect='auto')

    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('频率 (Hz)', fontsize=12)

    # 设置坐标轴
    ax.set_xticks(np.arange(n_leds))
    ax.set_yticks(np.arange(n_leds))
    ax.set_xlabel('LED列索引', fontsize=12)
    ax.set_ylabel('LED行索引', fontsize=12)
    ax.set_title(title, fontsize=16, pad=20, fontweight='bold')

    # 在方格中显示频率值
    for i in range(n_leds):
        for j in range(n_leds):
            freq = freq_matrix[i, j]
            # 根据背景色亮度决定文字颜色
            color_val = im.norm(freq_matrix[i, j])
            text_color = 'white' if color_val < 0.5 else 'black'

            ax.text(j, i, f'{freq:.0f}',
                   ha='center', va='center',
                   color=text_color, fontsize=10, fontweight='bold')

    # 显示网格
    ax.set_xticks(np.arange(-0.5, n_leds, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_leds, 1), minor=True)
    ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)

    plt.tight_layout()
    return fig, ax


# ============================================================================
# 信号生成模块
# ============================================================================

def generate_square_wave(frequency: float,
                        amplitude: float,
                        duration: float,
                        sample_rate: float,
                        duty: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成理想方波信号

    参数:
        frequency: 方波频率 (Hz)
        amplitude: 方波幅度
        duration: 信号持续时间 (秒)
        sample_rate: 采样率 (Hz)
        duty: 占空比 (0-1之间)

    返回:
        (时间向量, 方波信号)

    异常:
        ValueError: 输入参数无效
    """
    # 输入验证
    if frequency <= 0:
        raise ValueError("频率必须为正数")
    if amplitude <= 0:
        raise ValueError("幅度必须为正数")
    if duration <= 0:
        raise ValueError("持续时间必须为正数")
    if sample_rate <= 0:
        raise ValueError("采样率必须为正数")
    if not 0 < duty < 1:
        raise ValueError("占空比必须在0和1之间")

    # 生成时间向量
    t = np.arange(0, duration, 1 / sample_rate)

    # 计算周期
    period = 1.0 / frequency

    # 归一化的相位 (0-1)
    phase = (t % period) / period

    # 生成方波信号
    square_wave = amplitude * (phase < duty)

    return t, square_wave


def visualize_square_wave(t: np.ndarray,
                         square_wave: np.ndarray,
                         title: str = "方波信号",
                         figsize: Tuple[int, int] = (12, 4)) -> plt.Figure:
    """
    可视化方波信号

    参数:
        t: 时间向量
        square_wave: 方波信号
        title: 图表标题
        figsize: 图形大小

    返回:
        图形对象

    异常:
        ValueError: 输入长度不匹配
    """
    # 输入验证
    if len(t) != len(square_wave):
        raise ValueError("时间向量和信号长度必须相同")

    fig = plt.figure(figsize=figsize)
    plt.plot(t * 1000, square_wave, 'b-', linewidth=1.5)
    plt.xlabel('时间 (ms)', fontsize=12)
    plt.ylabel('幅度', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.ylim(-0.1 * np.max(square_wave), 1.1 * np.max(square_wave))

    # 添加网格线
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)

    plt.tight_layout()
    return fig


# ============================================================================
# 信号强度计算模块
# ============================================================================

def calculate_signal_strength(led: LED, receiver: Receiver) -> float:
    """
    使用朗伯模型计算单个LED到接收器的信号强度

    信号强度计算公式:
        S = (cosθ)^m * (1 / d²)
    其中:
        θ: LED与接收器连线与垂直方向的夹角
        m: 朗伯阶数
        d: LED与接收器之间的距离

    参数:
        led: LED灯对象
        receiver: 接收器对象

    返回:
        归一化的信号强度 (0-1之间)
    """
    # 计算水平距离
    dx = receiver.x - led.x
    dy = receiver.y - led.y
    horizontal_distance = np.sqrt(dx**2 + dy**2)

    # 计算垂直距离
    dz = led.z - receiver.z

    # 计算3D距离
    distance_3d = np.sqrt(horizontal_distance**2 + dz**2)

    # 避免除零
    if distance_3d < 1e-6:
        return 1.0

    # 计算余弦值 (垂直方向)
    cos_theta = dz / distance_3d

    # 检查角度是否有效
    if cos_theta <= 0:
        return 0.0  # 在LED上方或水平方向

    # 朗伯阶数 (典型值为1)
    m = 1

    # 角度衰减因子
    angle_factor = cos_theta ** m

    # 距离衰减因子 (遵循平方反比定律)
    distance_factor = 1.0 / (distance_3d ** 2)

    # 总信号强度
    signal_strength = angle_factor * distance_factor

    # 归一化处理
    max_strength = 1.0  # 假设最大强度为1
    normalized_strength = min(signal_strength, max_strength)

    return normalized_strength


def calculate_led_contribution(led: LED,
                              receiver: Receiver,
                              duration: float = 0.1,
                              sample_rate: float = 10000) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    计算单个LED在接收点的贡献

    参数:
        led: LED灯对象
        receiver: 接收器对象
        duration: 信号持续时间 (秒)
        sample_rate: 采样率 (Hz)

    返回:
        (时间向量, LED的方波信号, 信号幅度)

    异常:
        ValueError: 输入参数无效
    """
    # 输入验证
    if duration <= 0:
        raise ValueError("持续时间必须为正数")
    if sample_rate <= 0:
        raise ValueError("采样率必须为正数")

    # 计算信号强度
    amplitude = calculate_signal_strength(led, receiver)

    # 生成方波信号
    t, square_wave = generate_square_wave(
        frequency=led.pwm_freq,
        amplitude=amplitude,
        duration=duration,
        sample_rate=sample_rate,
        duty=led.duty
    )

    return t, square_wave, amplitude


# ============================================================================
# PWM信号计算器主类
# ============================================================================

class PWMSignalCalculator:
    """
    PWM信号计算器主类

    功能:
    1. 管理LED阵列布局
    2. 计算每个LED到接收器的信号强度
    3. 生成和叠加所有LED的信号
    4. 可视化LED布局和信号

    属性:
        freq_matrix: LED频率矩阵
        led_spacing: LED灯间距 (米)
        sample_rate: 采样率 (Hz)
        duration: 信号持续时间 (秒)
        room_size: 房间大小 (米)
        leds: LED对象列表
        t: 时间向量
    """

    def __init__(self,
                 freq_matrix: np.ndarray,
                 led_spacing: float = 2.0,
                 sample_rate: float = 100000.0,
                 duration: float = 1.0,
                 led_height: float = 2.5):
        """
        初始化PWM信号计算器

        参数:
            freq_matrix: LED频率矩阵
            led_spacing: LED灯间距 (米)
            sample_rate: 采样率 (Hz)
            duration: 信号持续时间 (秒)
            led_height: LED安装高度 (米)

        异常:
            TypeError: 输入类型错误
            ValueError: 输入参数无效
        """
        # 输入验证
        if not isinstance(freq_matrix, np.ndarray):
            raise TypeError("freq_matrix必须是numpy数组")
        if len(freq_matrix.shape) != 2:
            raise ValueError("频率矩阵必须是二维数组")
        if led_spacing <= 0:
            raise ValueError("LED间距必须为正数")
        if sample_rate <= 0:
            raise ValueError("采样率必须为正数")
        if duration <= 0:
            raise ValueError("持续时间必须为正数")
        if led_height <= 0:
            raise ValueError("LED高度必须为正数")

        # 基本参数
        self.freq_matrix = freq_matrix
        self.led_spacing = led_spacing
        self.sample_rate = sample_rate
        self.duration = duration
        self.led_height = led_height

        # LED网格维度
        self.grid_rows = freq_matrix.shape[0]
        self.grid_cols = freq_matrix.shape[1]

        # 计算房间大小
        self.room_size = (max(self.grid_rows, self.grid_cols) + 1) * led_spacing

        # 计算LED位置
        self.leds = self._calculate_led_positions()

        # 时间向量
        self.t = np.linspace(0, duration, int(sample_rate * duration))

    def _calculate_led_positions(self) -> List[LED]:
        """
        计算LED灯的物理位置坐标

        返回:
            LED对象列表
        """
        leds = []

        # 计算网格总宽度和高度
        total_width = (self.grid_cols - 1) * self.led_spacing
        total_height = (self.grid_rows - 1) * self.led_spacing

        # 计算偏移量使LED阵列居中
        offset_x = (self.room_size - total_width) / 2
        offset_y = (self.room_size - total_height) / 2

        # 遍历网格创建LED对象
        for i in range(self.grid_rows):
            for j in range(self.grid_cols):
                # 计算LED坐标
                x = offset_x + j * self.led_spacing
                y = offset_y + i * self.led_spacing

                # 获取频率
                freq = self.freq_matrix[i, j]

                # 创建LED对象
                led = LED(
                    x=x,
                    y=y,
                    z=self.led_height,
                    pwm_freq=freq
                )
                leds.append(led)

        return leds

    def _get_system_info(self) -> Dict[str, Any]:
        """
        获取系统配置信息

        返回:
            包含系统信息的字典
        """
        info = {
            'room_size': self.room_size,
            'grid_rows': self.grid_rows,
            'grid_cols': self.grid_cols,
            'num_leds': len(self.leds),
            'led_spacing': self.led_spacing,
            'led_height': self.led_height,
            'sample_rate': self.sample_rate,
            'duration': self.duration,
            'time_vector_length': len(self.t)
        }

        # LED位置范围
        if self.leds:
            x_coords = [led.x for led in self.leds]
            y_coords = [led.y for led in self.leds]
            info['led_x_range'] = (min(x_coords), max(x_coords))
            info['led_y_range'] = (min(y_coords), max(y_coords))

        # 频率统计
        if isinstance(self.freq_matrix, np.ndarray):
            info['freq_min'] = float(np.min(self.freq_matrix))
            info['freq_max'] = float(np.max(self.freq_matrix))
            info['freq_mean'] = float(np.mean(self.freq_matrix))
            info['freq_std'] = float(np.std(self.freq_matrix))

        return info

    def print_system_info(self) -> None:
        """打印系统配置信息"""
        info = self._get_system_info()

        print("=" * 60)
        print("PWM信号计算器 - 系统配置信息")
        print("=" * 60)
        print(f"房间尺寸: {info['room_size']:.2f}m × {info['room_size']:.2f}m")
        print(f"LED网格: {info['grid_rows']}×{info['grid_cols']} ({info['num_leds']}个LED)")
        print(f"LED间距: {info['led_spacing']:.2f}m")
        print(f"LED安装高度: {info['led_height']:.2f}m")
        print(f"采样率: {info['sample_rate']:.0f} Hz")
        print(f"信号时长: {info['duration']:.2f} s")
        print(f"时间向量长度: {info['time_vector_length']}")

        if 'led_x_range' in info:
            x_min, x_max = info['led_x_range']
            y_min, y_max = info['led_y_range']
            print(f"LED X范围: [{x_min:.2f}, {x_max:.2f}] m")
            print(f"LED Y范围: [{y_min:.2f}, {y_max:.2f}] m")

        if 'freq_min' in info:
            print(f"LED频率范围: [{info['freq_min']:.2f}, {info['freq_max']:.2f}] Hz")
            print(f"LED频率均值: {info['freq_mean']:.2f} Hz")
            print(f"LED频率标准差: {info['freq_std']:.2f} Hz")
        print("=" * 60)

    def visualize_leds(self,
                      figsize: Tuple[int, int] = (14, 10),
                      show_freq: bool = True,
                      show_grid: bool = True) -> Tuple[plt.Figure, plt.Axes]:
        """
        可视化LED位置布局

        参数:
            figsize: 图形大小
            show_freq: 是否显示频率
            show_grid: 是否显示网格

        返回:
            (图形对象, 坐标轴对象)
        """
        fig, ax = plt.subplots(figsize=figsize)

        # 设置坐标轴
        ax.set_xlim(0, self.room_size)
        ax.set_ylim(0, self.room_size)
        ax.set_xlabel('X坐标 (米)', fontsize=12)
        ax.set_ylabel('Y坐标 (米)', fontsize=12)
        ax.set_title(f'LED阵列布局\n房间大小: {self.room_size}m × {self.room_size}m',
                    fontsize=14, fontweight='bold')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3, linestyle='--')

        # 绘制房间边界
        room_rect = plt.Rectangle(
            (0, 0), self.room_size, self.room_size,
            linewidth=2, edgecolor='black', facecolor='none', zorder=1
        )
        ax.add_patch(room_rect)

        # 提取LED坐标和频率
        x_coords = [led.x for led in self.leds]
        y_coords = [led.y for led in self.leds]
        frequencies = [led.pwm_freq for led in self.leds]

        # 绘制LED点
        scatter = ax.scatter(
            x_coords, y_coords, c=frequencies,
            cmap='viridis', s=300, alpha=0.8,
            edgecolors='black', linewidth=1.5, zorder=3
        )

        # 添加颜色条
        cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
        cbar.set_label('PWM频率 (Hz)', fontsize=12)

        # 显示频率标签
        if show_freq:
            for led in self.leds:
                # 在LED点上方显示频率
                ax.text(led.x, led.y + 0.4, f'{led.pwm_freq:.0f}Hz',
                        ha='center', va='bottom', fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

                # 显示LED坐标
                ax.text(led.x, led.y - 0.4, f'({led.x:.1f},{led.y:.1f})',
                        ha='center', va='top', fontsize=9, color='red',
                        bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.5))

        # 显示网格线
        if show_grid:
            for i in range(self.grid_cols + 1):
                x_pos = ((self.room_size - (self.grid_cols - 1) * self.led_spacing) / 2
                         + (i - 0.5) * self.led_spacing)
                if 0 <= x_pos <= self.room_size:
                    ax.axvline(x=x_pos, color='gray', alpha=0.2, linestyle=':', zorder=0)

            for i in range(self.grid_rows + 1):
                y_pos = ((self.room_size - (self.grid_rows - 1) * self.led_spacing) / 2
                         + (i - 0.5) * self.led_spacing)
                if 0 <= y_pos <= self.room_size:
                    ax.axhline(y=y_pos, color='gray', alpha=0.2, linestyle=':', zorder=0)

        # 添加统计信息
        stats_text = (
            f'LED总数: {len(self.leds)}\n'
            f'网格: {self.grid_rows}×{self.grid_cols}\n'
            f'间距: {self.led_spacing:.1f}m\n'
            f'高度: {self.led_height:.1f}m\n'
            f'频率范围: {min(frequencies):.0f}-{max(frequencies):.0f} Hz'
        )

        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                verticalalignment='top', horizontalalignment='left',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontsize=10)

        plt.tight_layout()
        return fig, ax

    def visualize_3d_layout(self, figsize: Tuple[int, int] = (12, 10)) -> Optional[plt.Figure]:
        """
        3D可视化LED布局

        参数:
            figsize: 图形大小

        返回:
            图形对象 (如果3D功能可用)
        """
        try:
            from mpl_toolkits.mplot3d import Axes3D

            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111, projection='3d')

            # 提取坐标
            x_coords = [led.x for led in self.leds]
            y_coords = [led.y for led in self.leds]
            z_coords = [led.z for led in self.leds]
            frequencies = [led.pwm_freq for led in self.leds]

            # 绘制3D散点
            scatter = ax.scatter(x_coords, y_coords, z_coords,
                                 c=frequencies, cmap='viridis', s=200, alpha=0.8)

            # 绘制从LED到地面的线
            for led in self.leds:
                ax.plot([led.x, led.x], [led.y, led.y], [led.z, 0],
                        'gray', alpha=0.3, linewidth=0.5)

            # 设置坐标轴标签
            ax.set_xlabel('X (m)', fontsize=12)
            ax.set_ylabel('Y (m)', fontsize=12)
            ax.set_zlabel('高度 (m)', fontsize=12)
            ax.set_title('LED 3D布局', fontsize=14, fontweight='bold')

            # 设置坐标轴范围
            ax.set_xlim(0, self.room_size)
            ax.set_ylim(0, self.room_size)
            ax.set_zlim(0, self.led_height + 0.5)  # 留出空间

            # 颜色条
            plt.colorbar(scatter, ax=ax, pad=0.1, label='频率 (Hz)')

            plt.tight_layout()
            return fig

        except ImportError:
            return None

    def get_led_at_position(self, grid_i: int, grid_j: int) -> LED:
        """
        根据网格位置获取LED对象

        参数:
            grid_i: 网格行索引
            grid_j: 网格列索引

        返回:
            LED对象

        异常:
            IndexError: 索引超出范围
        """
        if grid_i < 0 or grid_i >= self.grid_rows:
            raise IndexError(f"行索引{grid_i}超出范围[0, {self.grid_rows-1}]")
        if grid_j < 0 or grid_j >= self.grid_cols:
            raise IndexError(f"列索引{grid_j}超出范围[0, {self.grid_cols-1}]")

        index = grid_i * self.grid_cols + grid_j
        return self.leds[index]

    def get_led_nearest_to_point(self, x: float, y: float) -> LED:
        """
        获取距离给定点最近的LED

        参数:
            x: 点的X坐标
            y: 点的Y坐标

        返回:
            最近的LED对象

        异常:
            ValueError: LED列表为空
        """
        if not self.leds:
            raise ValueError("LED列表为空")

        min_distance = float('inf')
        nearest_led = None

        for led in self.leds:
            distance = np.sqrt((led.x - x) ** 2 + (led.y - y) ** 2)
            if distance < min_distance:
                min_distance = distance
                nearest_led = led

        return nearest_led

    def calculate_distance_matrix(self) -> np.ndarray:
        """
        计算LED之间的距离矩阵

        返回:
            n×n的距离矩阵，其中n为LED数量
        """
        n_leds = len(self.leds)
        distance_matrix = np.zeros((n_leds, n_leds))

        for i in range(n_leds):
            for j in range(n_leds):
                if i != j:
                    led_i = self.leds[i]
                    led_j = self.leds[j]
                    distance = np.sqrt((led_i.x - led_j.x) ** 2 +
                                       (led_i.y - led_j.y) ** 2)
                    distance_matrix[i, j] = distance

        return distance_matrix

    def export_led_positions(self, filename: str = "led_positions.csv") -> None:
        """
        导出LED位置到CSV文件

        参数:
            filename: 输出文件名
        """
        import csv

        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['index', 'grid_i', 'grid_j', 'x', 'y', 'z', 'frequency', 'duty']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            writer.writeheader()
            for idx, led in enumerate(self.leds):
                grid_i = idx // self.grid_cols
                grid_j = idx % self.grid_cols

                writer.writerow({
                    'index': idx,
                    'grid_i': grid_i,
                    'grid_j': grid_j,
                    'x': f"{led.x:.4f}",
                    'y': f"{led.y:.4f}",
                    'z': f"{led.z:.4f}",
                    'frequency': f"{led.pwm_freq:.4f}",
                    'duty': f"{led.duty:.4f}"
                })

    def calculate_total_signal(self, receiver: Receiver) -> Tuple[np.ndarray, np.ndarray, List[Dict], List[float]]:
        """
        计算所有LED在接收点的总信号

        参数:
            receiver: 接收器对象

        返回:
            (时间向量, 总信号, 单个信号列表, 幅度列表)
        """
        n_samples = int(self.duration * self.sample_rate)
        total_signal = np.zeros(n_samples)
        individual_signals = []
        amplitudes = []

        # 计算时间向量
        t = np.linspace(0, self.duration, n_samples)

        # 遍历所有LED
        for i, led in enumerate(self.leds):
            # 计算单个LED贡献
            _, led_signal, amplitude = calculate_led_contribution(
                led, receiver, self.duration, self.sample_rate
            )

            # 确保信号长度一致
            if len(led_signal) != len(total_signal):
                led_signal = led_signal[:len(total_signal)]

            # 存储单个信号信息
            signal_info = {
                'index': i,
                'position': (led.x, led.y, led.z),
                'frequency': led.pwm_freq,
                'amplitude': amplitude,
                'signal': led_signal
            }
            individual_signals.append(signal_info)
            amplitudes.append(amplitude)

            # 叠加到总信号
            total_signal += led_signal

        return t, total_signal, individual_signals, amplitudes

    def calculate_total_signal_with_progress(self, receiver: Receiver) -> Tuple[np.ndarray, np.ndarray, List[Dict], List[float]]:
        """
        计算所有LED在接收点的总信号（带进度条）

        参数:
            receiver: 接收器对象

        返回:
            (时间向量, 总信号, 单个信号列表, 幅度列表)
        """
        n_samples = int(self.duration * self.sample_rate)
        total_signal = np.zeros(n_samples)
        individual_signals = []
        amplitudes = []

        # 计算时间向量
        t = np.linspace(0, self.duration, n_samples)

        # 遍历所有LED（带进度条）
        for i, led in enumerate(tqdm(self.leds, desc="计算LED信号", unit="LED")):
            # 计算单个LED贡献
            _, led_signal, amplitude = calculate_led_contribution(
                led, receiver, self.duration, self.sample_rate
            )

            # 确保信号长度一致
            if len(led_signal) != len(total_signal):
                led_signal = led_signal[:len(total_signal)]

            # 存储单个信号信息
            signal_info = {
                'index': i,
                'position': (led.x, led.y, led.z),
                'frequency': led.pwm_freq,
                'amplitude': amplitude,
                'signal': led_signal
            }
            individual_signals.append(signal_info)
            amplitudes.append(amplitude)

            # 叠加到总信号
            total_signal += led_signal

        return t, total_signal, individual_signals, amplitudes

    def analyze_signal_statistics(self, receiver: Receiver) -> Dict[str, Any]:
        """
        分析信号统计信息

        参数:
            receiver: 接收器对象

        返回:
            包含统计信息的字典
        """
        # 计算总信号
        _, total_signal, individual_signals, amplitudes = self.calculate_total_signal(receiver)

        # 统计信息
        stats = {
            'num_leds': len(self.leds),
            'receiver_position': (receiver.x, receiver.y, receiver.z),
            'total_signal_stats': {
                'mean': float(np.mean(total_signal)),
                'std': float(np.std(total_signal)),
                'min': float(np.min(total_signal)),
                'max': float(np.max(total_signal)),
                'rms': float(np.sqrt(np.mean(total_signal**2))),
            },
            'amplitude_stats': {
                'mean': float(np.mean(amplitudes)),
                'std': float(np.std(amplitudes)),
                'min': float(np.min(amplitudes)),
                'max': float(np.max(amplitudes)),
            },
            'frequency_stats': {
                'min': float(np.min([sig['frequency'] for sig in individual_signals])),
                'max': float(np.max([sig['frequency'] for sig in individual_signals])),
                'mean': float(np.mean([sig['frequency'] for sig in individual_signals])),
            }
        }

        return stats