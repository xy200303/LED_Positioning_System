# -*- coding: utf-8 -*-
"""
LED室内定位系统仿真软件 (PyQt6版)

该软件用于仿真LED可见光室内定位系统的信号生成、接收和处理过程。
提供实时波形显示、频谱分析、轨迹记录和数据导出功能。

版权所有 (C) 2024 小云
GitHub: https://github.com/xy200303
"""

import json
import os
import sys
import time
import warnings
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any

# --- 第三方库导入 ---
import matplotlib
import pandas as pd
import numpy as np

# 设置 Matplotlib 后端为 QtAgg 以兼容 PyQt6
matplotlib.use('QtAgg')

# Matplotlib PyQt6 后端导入
# 尝试导入通用的 QtAgg，它会自动检测 PyQt6。
# 如果失败，则尝试显式导入 Qt6Agg。
try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
except ImportError:
    from matplotlib.backends.backend_qt6agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt6agg import NavigationToolbar2QT as NavigationToolbar

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

# PyQt6 导入
from PyQt6.QtCore import QTimer, pyqtSignal, QThread, pyqtSlot, Qt, QSize
from PyQt6.QtGui import QFont, QIcon, QAction
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QGroupBox, QPushButton, QTextEdit,
    QDoubleSpinBox, QSpinBox, QCheckBox, QTabWidget, QStatusBar,
    QRadioButton, QFileDialog, QMessageBox, QDialog, QDialogButtonBox,
    QFormLayout, QStyleFactory
)

# --- 本地模块导入 ---
# 尝试导入信号计算器核心模块。如果不存在，则使用模拟对象以保证界面可运行。
try:
    from PWMSignalCalculator import PWMSignalCalculator, LED, Receiver

    SIGNAL_CALCULATOR_AVAILABLE = True
except ImportError:
    print("警告: 未找到 PWMSignalCalculator.py，仿真核心功能将使用模拟数据。")
    SIGNAL_CALCULATOR_AVAILABLE = False


    # 提供必要的模拟类定义，防止因缺少定义而报错
    @dataclass
    class LED:
        x: float
        y: float
        pwm_freq: float


    class Receiver:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = x, y, z

# 忽略部分非关键警告
# warnings.filterwarnings('ignore')

# 设置 Matplotlib 中文字体显示，优先使用黑体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
# 解决负号显示为方块的问题
matplotlib.rcParams['axes.unicode_minus'] = False


# ==========================================
# 数据结构定义
# ==========================================

@dataclass
class TrajectoryPoint:
    """
    定义单个轨迹点的数据结构。

    存储接收器在特定时间点的位置、时间戳以及接收到的信号数据。
    """
    x: float
    y: float
    z: float
    t: np.ndarray  # 时间轴数据
    timestamp: float  # 相对开始记录的时间戳
    total_signal: Optional[np.ndarray] = None  # 叠加后的总信号
    amplitudes: Optional[List[float]] = None  # 各个LED的信号幅度
    individual_signals: Optional[List[Dict]] = None  # 各个LED的详细信号信息

    def to_dict(self) -> Dict[str, Any]:
        """将轨迹点转换为用于 CSV 存储的基础字典格式。"""
        return {
            'timestamp': self.timestamp,
            'x': self.x,
            'y': self.y,
            'z': self.z,
            # 将 numpy 数组转换为列表以便序列化
            'signals': self.total_signal.tolist() if self.total_signal is not None else [],
            't': self.t.tolist() if self.t is not None else [],
        }

    def to_detailed_dict(self) -> Dict[str, Any]:
        """获取包含详细信号信息的字典格式（包括每个LED的独立信号）。"""
        data = self.to_dict()
        if self.individual_signals is not None:
            # 处理嵌套的字典列表，确保 numpy 数组被转换
            converted_list = []
            for item in self.individual_signals:
                if isinstance(item, dict):
                    converted_dict = {}
                    for key, value in item.items():
                        if hasattr(value, 'tolist'):
                            converted_dict[key] = value.tolist()
                        else:
                            converted_dict[key] = value
                    converted_list.append(converted_dict)
                else:
                    converted_list.append(item)
            data['individual_signals'] = converted_list

        # 计算并添加信号统计特征
        if self.total_signal is not None and len(self.total_signal) > 0:
            data['signal_min'] = np.min(self.total_signal)
            data['signal_max'] = np.max(self.total_signal)
            data['signal_mean'] = np.mean(self.total_signal)
        else:
            data['signal_min'] = data['signal_max'] = data['signal_mean'] = 0
        return data


# ==========================================
# 核心逻辑类
# ==========================================

class TrajectoryRecorder:
    """
    轨迹记录器类。

    负责管理接收器移动轨迹的记录、存储、清理和导出。
    实现了基于时间间隔的采样和最大点数限制的环形缓冲区逻辑。
    """

    def __init__(self, max_points: int = 1000):
        """
        初始化轨迹记录器。

        Args:
            max_points: 允许记录的最大轨迹点数，超过后将覆盖旧数据。
        """
        self.max_points = max_points
        self.is_recording = False
        self.start_time: Optional[float] = None
        self.current_trajectory: List[TrajectoryPoint] = []
        self.record_interval = 0.1  # 默认记录时间间隔 (秒)
        self.last_record_time = 0.0

    def start_recording(self):
        """开始记录轨迹，重置时间戳。"""
        self.is_recording = True
        self.current_trajectory = []
        self.start_time = time.time()
        self.last_record_time = 0.0

    def stop_recording(self):
        """停止记录轨迹。"""
        self.is_recording = False

    def add_point(self, point: TrajectoryPoint):
        """
        向轨迹中添加一个新的点。

        会自动检查是否处于记录状态，是否满足时间间隔要求，并维护最大点数限制。

        Args:
            point: 要添加的 TrajectoryPoint 对象。
        """
        if not self.is_recording:
            return

        current_time = time.time()
        if self.start_time is None:
            self.start_time = current_time

        # 检查是否满足记录时间间隔
        if current_time - self.last_record_time < self.record_interval:
            return

        # 计算相对时间戳
        point.timestamp = current_time - self.start_time
        self.current_trajectory.append(point)
        self.last_record_time = current_time

        # 维护固定长度的缓冲区（类似环形缓冲区的效果）
        if len(self.current_trajectory) > self.max_points:
            self.current_trajectory.pop(0)

    def clear(self):
        """清除所有已记录的轨迹数据。"""
        self.current_trajectory = []
        self.start_time = None

    def get_trajectory_df(self, detailed: bool = False) -> pd.DataFrame:
        """
        将当前轨迹转换为 Pandas DataFrame。

        Args:
            detailed: 是否包含详细的个体信号数据。

        Returns:
            包含轨迹数据的 DataFrame。
        """
        if not self.current_trajectory:
            return pd.DataFrame()

        if detailed:
            data = [point.to_detailed_dict() for point in self.current_trajectory]
        else:
            data = [point.to_dict() for point in self.current_trajectory]

        return pd.DataFrame(data)

    def save_to_csv(self, filename: str, detailed: bool = False) -> bool:
        """
        将轨迹数据保存为 CSV 文件。

        Args:
            filename: 保存的文件路径。
            detailed: 是否保存详细数据。

        Returns:
            保存成功返回 True，否则返回 False。
        """
        df = self.get_trajectory_df(detailed)
        if not df.empty:
            # 使用 utf-8-sig 编码以兼容 Excel 打开中文
            df.to_csv(filename, index=False, encoding='utf-8-sig')
            return True
        return False

    def get_xy_coords(self) -> Tuple[List[float], List[float]]:
        """获取当前轨迹的所有 X 和 Y 坐标列表，用于绘图。"""
        if not self.current_trajectory:
            return [], []
        x = [p.x for p in self.current_trajectory]
        y = [p.y for p in self.current_trajectory]
        return x, y


class SignalCalculatorWorker(QThread):
    """
    信号计算工作线程。

    将密集的信号计算任务放在后台线程执行，避免阻塞主界面 UI。
    """

    # 定义信号：计算完成时发出，携带时间轴、总信号、个体信号列表、幅度列表
    calculation_complete = pyqtSignal(object, object, list, list)

    def __init__(self, calculator: Any, receiver: Any):
        """
        初始化工作线程。

        Args:
            calculator: 信号计算器实例 (PWMSignalCalculator 或其模拟对象)。
            receiver: 接收器实例。
        """
        super().__init__()
        self.calculator = calculator
        self.receiver = receiver
        self._is_running = True
        self._needs_calculation = False

    def run(self):
        """线程主循环。"""
        while self._is_running:
            if self._needs_calculation:
                try:
                    # 执行核心计算任务
                    # 注意：calculator 对象必须是线程安全的，或者在这里对其访问进行加锁
                    t, total_signal, individual_signals, amplitudes = self.calculator.calculate_total_signal(
                        self.receiver
                    )
                    # 发射信号通知主线程计算完成
                    self.calculation_complete.emit(t, total_signal, individual_signals, amplitudes)

                except Exception as e:
                    print(f"后台信号计算线程发生错误: {e}")
                    # 在实际应用中，这里可能需要发送一个错误信号给主线程

                finally:
                    # 重置计算标志位
                    self._needs_calculation = False

            # 短暂休眠，避免空转占用过多 CPU 资源
            self.msleep(50)

    def request_calculation(self):
        """请求执行一次新的计算。"""
        self._needs_calculation = True

    def stop(self):
        """安全停止线程。"""
        self._is_running = False
        self.wait()  # 等待线程实际结束


# ==========================================
# GUI 界面类
# ==========================================

class SettingsDialog(QDialog):
    """
    系统参数设置对话框。

    允许用户修改LED参数、信号参数、记录参数和显示设置。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("系统参数设置")
        self.setMinimumSize(500, 600)
        self.init_ui()

    def init_ui(self):
        """初始化对话框界面布局。"""
        main_layout = QVBoxLayout()

        # 创建选项卡控件来组织不同类型的参数
        self.tab_widget = QTabWidget()
        self.tab_widget.addTab(self._create_system_tab(), "系统参数")
        self.tab_widget.addTab(self._create_signal_tab(), "信号参数")
        self.tab_widget.addTab(self._create_record_tab(), "轨迹记录")
        self.tab_widget.addTab(self._create_display_tab(), "显示设置")

        main_layout.addWidget(self.tab_widget)

        # 创建标准按钮框 (确定/取消)
        # PyQt6 使用全限定枚举名 QDialogButtonBox.StandardButton
        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        main_layout.addWidget(button_box)

        self.setLayout(main_layout)

    # --- 私有辅助方法用于创建各个标签页 ---

    def _create_system_tab(self) -> QWidget:
        """创建系统参数标签页。"""
        tab = QWidget()
        layout = QFormLayout()
        layout.addRow(QLabel("<b>LED阵列参数</b>"))

        self.led_spacing_input = QDoubleSpinBox()
        self.led_spacing_input.setRange(0.5, 10.0)
        self.led_spacing_input.setSingleStep(0.1)
        self.led_spacing_input.setSuffix(" m")
        layout.addRow("LED间距:", self.led_spacing_input)

        self.led_height_input = QDoubleSpinBox()
        self.led_height_input.setRange(1.0, 10.0)
        self.led_height_input.setSingleStep(0.1)
        self.led_height_input.setSuffix(" m")
        layout.addRow("LED高度:", self.led_height_input)

        layout.addRow(QLabel(""))  # 分隔符

        layout.addRow(QLabel("<b>接收器参数</b>"))
        self.receiver_height_input = QDoubleSpinBox()
        self.receiver_height_input.setRange(0.0, 5.0)
        self.receiver_height_input.setSingleStep(0.1)
        self.receiver_height_input.setSuffix(" m")
        layout.addRow("接收器高度:", self.receiver_height_input)

        tab.setLayout(layout)
        return tab

    def _create_signal_tab(self) -> QWidget:
        """创建信号参数标签页。"""
        tab = QWidget()
        layout = QFormLayout()

        self.sample_rate_input = QSpinBox()
        self.sample_rate_input.setRange(1000, 200000)
        self.sample_rate_input.setSingleStep(1000)
        self.sample_rate_input.setSuffix(" Hz")
        layout.addRow("采样率:", self.sample_rate_input)

        self.duration_input = QDoubleSpinBox()
        self.duration_input.setRange(0.01, 2.0)
        self.duration_input.setSingleStep(0.01)
        self.duration_input.setSuffix(" s")
        layout.addRow("信号时长:", self.duration_input)

        self.duty_cycle_input = QDoubleSpinBox()
        self.duty_cycle_input.setRange(0.1, 0.9)
        self.duty_cycle_input.setSingleStep(0.1)
        self.duty_cycle_input.setToolTip("PWM信号的占空比 (0.1 - 0.9)")
        layout.addRow("占空比:", self.duty_cycle_input)

        tab.setLayout(layout)
        return tab

    def _create_record_tab(self) -> QWidget:
        """创建轨迹记录参数标签页。"""
        tab = QWidget()
        layout = QFormLayout()

        self.record_interval_input = QDoubleSpinBox()
        self.record_interval_input.setRange(0.01, 1.0)
        self.record_interval_input.setSingleStep(0.01)
        self.record_interval_input.setSuffix(" s")
        self.record_interval_input.setToolTip("两次记录点之间的最小时间间隔")
        layout.addRow("记录间隔:", self.record_interval_input)

        self.max_points_input = QSpinBox()
        self.max_points_input.setRange(100, 50000)
        self.max_points_input.setSingleStep(100)
        self.max_points_input.setToolTip("保留的最大轨迹点数，旧数据将被覆盖")
        layout.addRow("最大记录点数:", self.max_points_input)

        self.auto_clear_check = QCheckBox("每次开始记录前自动清除旧轨迹")
        layout.addRow(self.auto_clear_check)

        tab.setLayout(layout)
        return tab

    def _create_display_tab(self) -> QWidget:
        """创建显示设置标签页。"""
        tab = QWidget()
        layout = QFormLayout()

        self.trajectory_color_combo = QComboBox()
        colors = ['blue', 'red', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow', 'black']
        self.trajectory_color_combo.addItems(colors)
        layout.addRow("轨迹颜色:", self.trajectory_color_combo)

        self.trajectory_width_input = QSpinBox()
        self.trajectory_width_input.setRange(1, 10)
        layout.addRow("轨迹线宽:", self.trajectory_width_input)

        self.real_time_calc_check = QCheckBox("启用拖拽时的实时信号计算")
        self.real_time_calc_check.setToolTip("关闭后可提高拖拽流畅度，但在停止拖拽前不会更新信号图")
        layout.addRow(self.real_time_calc_check)

        tab.setLayout(layout)
        return tab

    # --- 公共方法 ---

    def get_settings(self) -> Dict[str, Any]:
        """从控件中读取当前设置并返回字典。"""
        return {
            'led_spacing': self.led_spacing_input.value(),
            'led_height': self.led_height_input.value(),
            'receiver_height': self.receiver_height_input.value(),
            'sample_rate': self.sample_rate_input.value(),
            'duration': self.duration_input.value(),
            'duty_cycle': self.duty_cycle_input.value(),
            'record_interval': self.record_interval_input.value(),
            'max_points': self.max_points_input.value(),
            'auto_clear': self.auto_clear_check.isChecked(),
            'trajectory_color': self.trajectory_color_combo.currentText(),
            'trajectory_width': self.trajectory_width_input.value(),
            'real_time_calc': self.real_time_calc_check.isChecked()
        }

    def set_settings(self, settings: Dict[str, Any]):
        """将传入的设置字典应用到对话框控件中。"""
        self.led_spacing_input.setValue(settings.get('led_spacing', 2.0))
        self.led_height_input.setValue(settings.get('led_height', 2.5))
        self.receiver_height_input.setValue(settings.get('receiver_height', 0.0))
        self.sample_rate_input.setValue(settings.get('sample_rate', 10000))
        self.duration_input.setValue(settings.get('duration', 0.1))
        self.duty_cycle_input.setValue(settings.get('duty_cycle', 0.5))
        self.record_interval_input.setValue(settings.get('record_interval', 0.1))
        self.max_points_input.setValue(settings.get('max_points', 1000))
        self.auto_clear_check.setChecked(settings.get('auto_clear', True))

        color = settings.get('trajectory_color', 'blue')
        index = self.trajectory_color_combo.findText(color)
        if index >= 0:
            self.trajectory_color_combo.setCurrentIndex(index)

        self.trajectory_width_input.setValue(settings.get('trajectory_width', 2))
        self.real_time_calc_check.setChecked(settings.get('real_time_calc', True))


class LEDRoomVisualizer(QMainWindow):
    """
    LED室内定位系统可视化主窗口。

    包含房间平面图、实时信号波形图、频谱图以及控制面板。
    协调各个组件之间的数据交互和事件处理。
    """

    # 定义界面样式表常量
    STYLESHEET = """
        QMainWindow {
            background-color: #f0f2f5;
        }
        QGroupBox {
            font-weight: bold;
            border: 1px solid #dcdcdc;
            border-radius: 6px;
            margin-top: 12px;
            padding-top: 12px;
            background-color: #ffffff;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
            color: #333333;
        }
        QPushButton {
            background-color: #007BFF;
            border: none;
            color: white;
            padding: 8px 16px;
            text-align: center;
            border-radius: 4px;
            font-weight: bold;
            min-width: 80px;
        }
        QPushButton:hover {
            background-color: #0056b3;
        }
        QPushButton:pressed {
            background-color: #004085;
        }
        QPushButton#recordButton {
            background-color: #28a745; /* 绿色 */
        }
        QPushButton#recordButton:checked {
            background-color: #dc3545; /* 红色 */
        }
        QPushButton#recordButton:checked:hover {
            background-color: #c82333;
        }
        QTextEdit {
            border: 1px solid #dcdcdc;
            border-radius: 4px;
            padding: 6px;
            background-color: #f8f9fa;
            font-family: Consolas, Monaco, monospace;
            font-size: 10pt;
        }
        QLabel {
            color: #555555;
        }
        QStatusBar {
            background-color: #e9ecef;
            border-top: 1px solid #dcdcdc;
        }
        QTabWidget::pane {
            border: 1px solid #dcdcdc;
            background-color: #ffffff;
            border-radius: 4px;
        }
        QTabBar::tab {
            background-color: #e9ecef;
            border: 1px solid #dcdcdc;
            padding: 8px 12px;
            margin-right: 2px;
            border-top-left-radius: 4px;
            border-top-right-radius: 4px;
        }
        QTabBar::tab:selected {
            background-color: #ffffff;
            border-bottom-color: #ffffff;
            font-weight: bold;
        }
    """

    CONFIG_FILE = './config.json'

    def __init__(self):
        super().__init__()

        # 1. 初始化设置
        self.settings = self._load_or_create_settings()

        # 2. 初始化核心后端对象
        self._init_backend_objects()

        # 3. 初始化UI界面
        self.init_ui()
        self.init_plots()

        # 4. 初始化后台计算线程
        self._init_worker_thread()

        # 5. 启动定时器
        self._start_timers()

    # --- 初始化辅助方法 ---

    def _load_or_create_settings(self) -> Dict[str, Any]:
        """加载配置文件，如果不存在则创建默认设置。"""
        default_settings = {
            'led_spacing': 2.0,
            'led_height': 2.5,
            'receiver_height': 0.0,
            'sample_rate': 10000,
            'duration': 0.1,
            'duty_cycle': 0.5,
            'record_interval': 0.1,
            'max_points': 1000,
            'auto_clear': True,
            'trajectory_color': 'blue',
            'trajectory_width': 2,
            'real_time_calc': True
        }

        if os.path.exists(self.CONFIG_FILE):
            try:
                with open(self.CONFIG_FILE, 'r', encoding='utf-8') as f:
                    loaded_settings = json.load(f)
                    # 合并设置，确保新添加的配置项也有默认值
                    default_settings.update(loaded_settings)
                    return default_settings
            except Exception as e:
                print(f"加载配置文件失败: {e}, 将使用默认设置。")

        # 保存默认设置到文件
        try:
            with open(self.CONFIG_FILE, 'w', encoding='utf-8') as f:
                json.dump(default_settings, f, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"保存默认配置文件失败: {e}")

        return default_settings

    def _init_backend_objects(self):
        """初始化计算器、接收器和记录器等后端对象。"""
        self.create_calculator()

        # 初始接收器位置设置在房间中心偏上位置
        initial_x = self.calculator.room_size / 2.0 if hasattr(self.calculator, 'room_size') else 8.0
        initial_y = self.calculator.room_size / 2.0 if hasattr(self.calculator, 'room_size') else 8.0
        self.receiver = Receiver(x=initial_x, y=initial_y, z=self.settings['receiver_height'])

        self.trajectory_recorder = TrajectoryRecorder(max_points=self.settings['max_points'])
        self.trajectory_recorder.record_interval = self.settings['record_interval']

        # 拖拽状态变量
        self.dragging = False
        self.drag_offset_x = 0.0
        self.drag_offset_y = 0.0

        # 信号缓存机制：用于避免重复计算相同位置的信号
        # Key: (x, y, z) 坐标元组 (保留2位小数)
        # Value: (time_array, signal_array, amplitudes_list)
        self.signal_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

        # 用于存储当前显示的信号数据，供信息面板使用
        self.current_signal_data = None

    def _init_worker_thread(self):
        """初始化并启动后台信号计算线程。"""
        self.calculator_worker = SignalCalculatorWorker(self.calculator, self.receiver)
        # 连接信号槽：当线程计算完成后触发主界面的更新槽函数
        self.calculator_worker.calculation_complete.connect(self.on_signal_calculated)
        self.calculator_worker.start()

    def _start_timers(self):
        """启动用于界面更新和计算请求的定时器。"""
        # 状态栏更新定时器 (100ms)
        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self.update_status_bar)
        self.status_timer.start(100)

        # 信号计算请求定时器 (200ms)
        # 限制计算频率，避免 UI 卡顿
        self.calc_request_timer = QTimer()
        self.calc_request_timer.timeout.connect(self.request_signal_calculation)
        self.calc_request_timer.start(200)

        # 触发一次初始计算
        QTimer.singleShot(500, self.request_initial_calculation)

    def create_calculator(self):
        """创建PWM信号计算器实例，处理依赖缺失情况。"""
        # LED频率矩阵配置
        self.freq_matrix = np.array([
            [831.25, 962.50, 568.75, 362.5, 587.50, 906.25, 681.25],
            [700.00, 343.75, 118.75, 775.0, 137.50, 287.50, 456.25],
            [512.50, 981.25, 550.00, 1000.0, 437.50, 943.75, 606.25],
            [306.25, 756.25, 325.00, 100.0, 718.75, 156.25, 381.25],
            [868.75, 193.75, 531.25, 925.0, 418.75, 887.50, 625.00],
            [662.50, 400.00, 737.50, 175.0, 643.75, 212.50, 793.75],
            [231.25, 493.75, 268.75, 475.0, 850.00, 250.00, 812.50]
        ], dtype=float)

        if SIGNAL_CALCULATOR_AVAILABLE:
            try:
                self.calculator = PWMSignalCalculator(
                    freq_matrix=self.freq_matrix,
                    led_spacing=self.settings['led_spacing'],
                    sample_rate=self.settings['sample_rate'],
                    duration=self.settings['duration'],
                    led_height=self.settings['led_height'],
                )
            except Exception as e:
                print(f"初始化 PWMSignalCalculator 失败: {e}，切换到模拟模式。")
                self._create_mock_calculator()
        else:
            self._create_mock_calculator()

    def _create_mock_calculator(self):
        """创建一个功能受限的模拟计算器，防止程序崩溃。"""

        class MockCalculator:
            def __init__(self, settings, freq_matrix):
                self.room_size = max(freq_matrix.shape) * settings['led_spacing']
                self.sample_rate = settings['sample_rate']
                self.leds = []
                # 创建一些虚拟 LED 用于绘图显示
                rows, cols = freq_matrix.shape
                for r in range(rows):
                    for c in range(cols):
                        led = LED(
                            x=(c + 0.5) * settings['led_spacing'],
                            y=(rows - 1 - r + 0.5) * settings['led_spacing'],
                            pwm_freq=freq_matrix[r, c]
                        )
                        self.leds.append(led)

            def calculate_total_signal(self, receiver):
                # 返回空数据，避免计算线程报错
                return np.array([]), np.array([]), [], []

        self.calculator = MockCalculator(self.settings, self.freq_matrix)
        if not SIGNAL_CALCULATOR_AVAILABLE:
            QTimer.singleShot(1000, lambda: QMessageBox.warning(
                self, "依赖缺失",
                "未找到 'PWMSignalCalculator.py' 核心文件。\n软件将以演示模式运行，无法进行真实的信号仿真计算。"
            ))

    # --- UI 构建方法 ---

    def init_ui(self):
        """初始化主窗口的用户界面布局。"""
        self.setWindowTitle('LED室内定位系统仿真软件 - v1.1.0 (PyQt6)')
        self.setMinimumSize(1280, 800)
        self.setStyleSheet(self.STYLESHEET)

        # 创建中心部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主水平布局
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # 左侧面板：房间平面图 (占用 60% 宽度)
        left_panel = self.create_left_panel()
        main_layout.addWidget(left_panel, 6)

        # 右侧面板：信号显示和控制 (占用 40% 宽度)
        right_panel = self.create_right_panel()
        main_layout.addWidget(right_panel, 4)

        # 初始化状态栏和菜单栏
        self.setup_status_bar()
        self.setup_menu_bar()

    def create_left_panel(self) -> QWidget:
        """创建包含房间布局图的左侧面板。"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        title_label = QLabel("<h2>LED房间布局视图</h2>")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)
        layout.addWidget(QLabel("提示：按住并拖动红色小球可移动接收器位置。"))

        # 初始化 Matplotlib 图形画布
        self.room_fig = Figure(figsize=(8, 8), dpi=100)
        self.room_canvas = FigureCanvas(self.room_fig)
        self.room_ax = self.room_fig.add_subplot(111)

        # 添加 Matplotlib 导航工具栏
        room_toolbar = NavigationToolbar(self.room_canvas, self)

        layout.addWidget(self.room_canvas)
        layout.addWidget(room_toolbar)

        # 连接 Matplotlib 事件处理函数
        self.room_canvas.mpl_connect('button_press_event', self.on_room_click)
        self.room_canvas.mpl_connect('motion_notify_event', self.on_room_motion)
        self.room_canvas.mpl_connect('button_release_event', self.on_room_release)

        return panel

    def create_right_panel(self) -> QWidget:
        """创建包含信号显示和控制选项卡的右侧面板。"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        self.tab_widget = QTabWidget()

        # 标签页 1: 实时信号分析
        self.tab_widget.addTab(self.create_signal_tab(), "实时信号分析")
        # 标签页 2: 轨迹记录与控制
        self.tab_widget.addTab(self.create_trajectory_tab(), "轨迹控制")

        layout.addWidget(self.tab_widget)
        return panel

    def create_signal_tab(self) -> QWidget:
        """创建信号显示标签页，包含时域图、频域图和信息文本框。"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(5, 10, 5, 5)

        # --- 1. 时域波形图 ---
        signal_group = QGroupBox("时域波形 (叠加信号)")
        signal_layout = QVBoxLayout()

        self.signal_fig = Figure(figsize=(6, 3.5), dpi=100)
        self.signal_canvas = FigureCanvas(self.signal_fig)
        self.signal_ax = self.signal_fig.add_subplot(111)
        signal_toolbar = NavigationToolbar(self.signal_canvas, self)

        signal_layout.addWidget(self.signal_canvas)
        signal_layout.addWidget(signal_toolbar)
        signal_group.setLayout(signal_layout)
        layout.addWidget(signal_group)

        # --- 2. 频谱分析图 ---
        spectrum_group = QGroupBox("频域分析 (FFT)")
        spectrum_layout = QVBoxLayout()

        self.spectrum_fig = Figure(figsize=(6, 3.5), dpi=100)
        self.spectrum_canvas = FigureCanvas(self.spectrum_fig)
        self.spectrum_ax = self.spectrum_fig.add_subplot(111)
        spectrum_toolbar = NavigationToolbar(self.spectrum_canvas, self)

        spectrum_layout.addWidget(self.spectrum_canvas)
        spectrum_layout.addWidget(spectrum_toolbar)
        spectrum_group.setLayout(spectrum_layout)
        layout.addWidget(spectrum_group)

        # --- 3. 信号详细信息 ---
        info_group = QGroupBox("实时状态信息")
        info_layout = QVBoxLayout()

        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMinimumHeight(120)
        info_layout.addWidget(self.info_text)

        # 缓存统计信息标签
        self.cache_label = QLabel("缓存状态: 初始化中...")
        self.cache_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        info_layout.addWidget(self.cache_label)

        info_group.setLayout(info_layout)
        layout.addWidget(info_group)

        return tab

    def create_trajectory_tab(self) -> QWidget:
        """创建轨迹控制标签页。"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(5, 10, 5, 5)

        # --- 1. 记录控制 ---
        control_group = QGroupBox("轨迹记录控制")
        control_layout = QVBoxLayout()

        # 记录按钮（可切换状态）
        self.record_btn = QPushButton("开始记录轨迹")
        self.record_btn.setCheckable(True)
        self.record_btn.setObjectName("recordButton")  # 用于样式表定制
        self.record_btn.setFixedHeight(40)
        self.record_btn.clicked.connect(self.toggle_recording)
        control_layout.addWidget(self.record_btn)

        clear_btn = QPushButton("清除当前轨迹")
        clear_btn.clicked.connect(self.clear_trajectory)
        control_layout.addWidget(clear_btn)

        control_group.setLayout(control_layout)
        layout.addWidget(control_group)

        # --- 2. 轨迹统计信息 ---
        info_group = QGroupBox("当前轨迹统计")
        info_layout = QFormLayout()

        self.traj_info_label = QLabel("0")
        info_layout.addRow("记录点数:", self.traj_info_label)

        self.traj_time_label = QLabel("0.00 s")
        info_layout.addRow("记录时长:", self.traj_time_label)

        self.traj_length_label = QLabel("0.00 m")
        info_layout.addRow("轨迹总长:", self.traj_length_label)

        info_group.setLayout(info_layout)
        layout.addWidget(info_group)

        # --- 3. 数据导出 ---
        export_group = QGroupBox("数据导出")
        export_layout = QVBoxLayout()

        # 导出格式选择
        format_layout = QHBoxLayout()
        format_layout.addWidget(QLabel("CSV数据格式:"))
        self.export_simple_radio = QRadioButton("简单 (坐标/时间)")
        self.export_simple_radio.setChecked(True)
        format_layout.addWidget(self.export_simple_radio)
        self.export_detailed_radio = QRadioButton("详细 (包含所有信号数据)")
        format_layout.addWidget(self.export_detailed_radio)
        export_layout.addLayout(format_layout)

        # 导出按钮区域
        export_btn_layout = QHBoxLayout()
        export_csv_btn = QPushButton("导出 CSV 数据")
        export_csv_btn.clicked.connect(self.export_trajectory)
        export_btn_layout.addWidget(export_csv_btn)

        export_plot_btn = QPushButton("保存轨迹图像")
        export_plot_btn.clicked.connect(self.export_trajectory_plot)
        export_btn_layout.addWidget(export_plot_btn)

        export_layout.addLayout(export_btn_layout)
        export_group.setLayout(export_layout)
        layout.addWidget(export_group)

        # 添加弹簧撑开布局
        layout.addStretch()

        return tab

    def setup_menu_bar(self):
        """初始化应用程序菜单栏。"""
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件(&F)")

        settings_action = QAction("参数设置(&S)...", self)
        settings_action.setShortcut("Ctrl+,")
        settings_action.setStatusTip("打开系统参数设置对话框")
        settings_action.triggered.connect(self.open_settings)
        file_menu.addAction(settings_action)

        file_menu.addSeparator()

        exit_action = QAction("退出(&X)", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.setStatusTip("退出应用程序")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 视图菜单
        view_menu = menubar.addMenu("视图(&V)")

        reset_view_action = QAction("重置视图和位置(&R)", self)
        reset_view_action.setStatusTip("将接收器重置到初始位置并清除轨迹")
        reset_view_action.triggered.connect(self.reset_view)
        view_menu.addAction(reset_view_action)

        # 帮助菜单
        help_menu = menubar.addMenu("帮助(&H)")

        about_action = QAction("关于(&A)...", self)
        about_action.setStatusTip("显示应用程序关于信息")
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def setup_status_bar(self):
        """初始化应用程序状态栏。"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        # 永久显示部件（右侧）
        self.time_label = QLabel()
        self.status_bar.addPermanentWidget(self.time_label)

        # 临时显示部件（左侧）
        self.position_label = QLabel("位置: 初始化中...")
        self.status_bar.addWidget(self.position_label, 1)  # stretch=1

        self.recording_label = QLabel("记录: 停止")
        self.recording_label.setStyleSheet("color: #dc3545; font-weight: bold; margin-left: 10px;")
        self.status_bar.addWidget(self.recording_label)

        self.calc_status_label = QLabel("计算状态: 空闲")
        self.calc_status_label.setStyleSheet("margin-left: 10px;")
        self.status_bar.addWidget(self.calc_status_label)

        # 初始更新
        self.update_status_bar()

    # --- 绘图初始化方法 ---

    def init_plots(self):
        """初始化所有 Matplotlib 图形视图。"""
        self.init_room_plot()
        self.init_signal_plot()
        self.init_spectrum_plot()

    def init_room_plot(self):
        """初始化左侧的房间平面布局图。"""
        self.room_ax.clear()

        room_size = self.calculator.room_size if hasattr(self.calculator, 'room_size') else 10.0

        # 设置坐标轴属性
        self.room_ax.set_xlim(0, room_size)
        self.room_ax.set_ylim(0, room_size)
        self.room_ax.set_xlabel('X 坐标 (米)', fontsize=10)
        self.room_ax.set_ylabel('Y 坐标 (米)', fontsize=10)
        self.room_ax.set_aspect('equal')
        self.room_ax.grid(True, alpha=0.3, linestyle='--')

        # 绘制房间边界矩形
        room_rect = Rectangle((0, 0), room_size, room_size,
                              linewidth=2, edgecolor='#333333', facecolor='none')
        self.room_ax.add_patch(room_rect)

        # 绘制 LED 阵列
        if hasattr(self.calculator, 'leds') and self.calculator.leds:
            led_x = [led.x for led in self.calculator.leds]
            led_y = [led.y for led in self.calculator.leds]
            frequencies = [led.pwm_freq for led in self.calculator.leds]

            # 使用散点图绘制 LED，颜色代表频率
            cmap = 'viridis'
            self.led_scatter = self.room_ax.scatter(led_x, led_y, c=frequencies,
                                                    cmap=cmap, s=350, alpha=0.9,
                                                    edgecolors='black', linewidth=1.5, zorder=2)

            # 添加颜色条
            self.colorbar = self.room_fig.colorbar(self.led_scatter, ax=self.room_ax, pad=0.03)
            self.colorbar.set_label('PWM 频率 (Hz)', fontsize=10)

            # 在每个 LED 旁边标注频率
            self.freq_texts = []
            for led in self.calculator.leds:
                text = self.room_ax.text(led.x, led.y + 0.4, f'{led.pwm_freq:.0f}Hz',
                                         ha='center', va='bottom', fontsize=9, fontweight='bold',
                                         color='#333333',
                                         bbox=dict(boxstyle='round,pad=0.2',
                                                   facecolor='white', alpha=0.8, edgecolor='#cccccc'))
                self.freq_texts.append(text)

        # 绘制接收器（红色圆点）
        self.receiver_dot, = self.room_ax.plot(
            self.receiver.x, self.receiver.y,
            'ro', markersize=18, zorder=4, label='接收器 (拖拽移动)',
            markerfacecolor='#dc3545', markeredgecolor='black',
            markeredgewidth=2, alpha=0.9
        )

        # 初始化轨迹线（初始为空）
        self.trajectory_line, = self.room_ax.plot([], [],
                                                  color=self.settings['trajectory_color'],
                                                  linewidth=self.settings['trajectory_width'],
                                                  alpha=0.7, label='运动轨迹', zorder=3)

        self.room_ax.legend(loc='upper right', frameon=True, framealpha=0.9)
        self.room_canvas.draw()

    def init_signal_plot(self):
        """初始化时域信号波形图。"""
        self.signal_ax.clear()
        self.signal_ax.set_xlabel('时间 (毫秒)', fontsize=9)
        self.signal_ax.set_ylabel('归一化幅度', fontsize=9)
        self.signal_ax.grid(True, alpha=0.3)
        self.signal_ax.tick_params(axis='both', which='major', labelsize=8)

        # 创建空数据线对象
        self.signal_line, = self.signal_ax.plot([], [], 'b-', linewidth=1.5, label='叠加信号')
        # 设置初始视图范围，避免一开始空白
        self.signal_ax.set_xlim(0, 20)
        self.signal_ax.set_ylim(-0.1, 1.1)
        self.signal_ax.legend(loc='upper right', fontsize=8)
        self.signal_canvas.draw()

    def init_spectrum_plot(self):
        """初始化频谱分析图。"""
        self.spectrum_ax.clear()
        self.spectrum_ax.set_xlabel('频率 (Hz)', fontsize=9)
        self.spectrum_ax.set_ylabel('幅度谱', fontsize=9)
        self.spectrum_ax.grid(True, alpha=0.3)
        self.spectrum_ax.tick_params(axis='both', which='major', labelsize=8)

        # 创建空数据线对象
        self.spectrum_line, = self.spectrum_ax.plot([], [], 'g-', linewidth=1.5, label='FFT 频谱')
        # 设置初始视图范围
        self.spectrum_ax.set_xlim(0, 5000)
        self.spectrum_ax.set_ylim(0, 0.1)
        self.spectrum_ax.legend(loc='upper right', fontsize=8)
        self.spectrum_canvas.draw()

    # --- 核心逻辑与事件处理 ---

    def request_initial_calculation(self):
        """在程序启动后请求进行第一次计算。"""
        if not self.calculator_worker.isRunning():
            self.calculator_worker.start()

        self.calculator_worker.request_calculation()
        self.calc_status_label.setText("计算状态: 初始计算中...")

    def request_signal_calculation(self):
        """
        定时请求信号计算。

        实现缓存机制：如果当前位置的信号已计算过，则直接使用缓存结果，
        否则向后台线程请求新的计算。
        """
        if not self.settings['real_time_calc'] and self.dragging:
            # 如果设置了拖拽时不实时计算，则跳过
            return

        # 生成缓存键：对坐标进行舍入以允许微小的误差
        cache_key = (round(self.receiver.x, 2), round(self.receiver.y, 2),
                     round(self.receiver.z, 2))

        # 1. 检查缓存
        if cache_key in self.signal_cache:
            self.cache_hits += 1
            t, signal, amplitudes, individual_signals = self.signal_cache[cache_key]
            # 使用缓存数据更新界面
            self.on_signal_calculated(t, signal, individual_signals, amplitudes, from_cache=True)
        else:
            # 2. 缓存未命中，请求新计算
            self.cache_misses += 1
            self.calculator_worker.request_calculation()
            self.calc_status_label.setText("计算状态: 计算中...")

        # 更新缓存统计信息显示
        total = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total * 100) if total > 0 else 0
        self.cache_label.setText(f"缓存命中: {self.cache_hits}/{total} ({hit_rate:.1f}%)")

    @pyqtSlot(object, object, list, list)
    def on_signal_calculated(self, t, total_signal, individual_signals, amplitudes, from_cache=False):
        """
        槽函数：处理后台线程计算完成或缓存命中的信号数据。

        Args:
            t: 时间轴数组。
            total_signal: 叠加后的总信号数组。
            individual_signals: 包含每个LED详细信号信息的列表。
            amplitudes: 每个LED的幅度列表。
            from_cache: 标识数据是否来自缓存。
        """
        # 如果数据不是来自缓存，则需要更新缓存
        if not from_cache:
            cache_key = (round(self.receiver.x, 2), round(self.receiver.y, 2),
                         round(self.receiver.z, 2))
            # 存储完整数据到缓存
            self.signal_cache[cache_key] = (t, total_signal, amplitudes, individual_signals)

            # 简单的缓存淘汰策略：限制最大缓存条目数，防止内存溢出
            if len(self.signal_cache) > 200:
                # 移除最早加入的键（字典迭代顺序即插入顺序）
                oldest_key = next(iter(self.signal_cache))
                del self.signal_cache[oldest_key]

            self.calc_status_label.setText("计算状态: 完成")

        # 1. 更新当前数据引用
        self.current_signal_data = (t, total_signal)

        # 2. 更新绘图视图
        self.update_signal_plots(t, total_signal)

        # 3. 更新文本信息面板
        self.update_signal_info(individual_signals, amplitudes)

        # 4. 处理轨迹记录
        if self.trajectory_recorder.is_recording:
            # 创建新的轨迹点对象
            point = TrajectoryPoint(
                x=self.receiver.x,
                y=self.receiver.y,
                z=self.receiver.z,
                timestamp=time.time(),  # 这里使用临时占位符，在 recorder.add_point 中会重新计算
                total_signal=total_signal.copy() if total_signal is not None else None,
                t=t.copy() if t is not None else None,
                amplitudes=amplitudes.copy() if amplitudes else None,
                # 如果正在导出详细数据，才保存详细的个体信号
                individual_signals=individual_signals.copy() if self.export_detailed_radio.isChecked() and individual_signals else None
            )
            self.trajectory_recorder.add_point(point)

            # 实时更新房间图上的轨迹线
            traj_x, traj_y = self.trajectory_recorder.get_xy_coords()
            self.trajectory_line.set_data(traj_x, traj_y)
            # 使用 draw_idle 进行非阻塞重绘
            self.room_canvas.draw_idle()

    def update_signal_plots(self, t, signal):
        """更新时域图和频谱图的数据。"""
        if t is None or signal is None or len(t) == 0:
            return

        # --- 更新时域波形图 ---
        # 只显示前 20ms 的数据，以便看清波形细节
        display_window_ms = 20.0
        mask = t <= (display_window_ms / 1000.0)
        t_display = t[mask] * 1000  # 转换为毫秒
        signal_display = signal[mask]

        self.signal_line.set_data(t_display, signal_display)

        # 动态调整 Y 轴范围
        if len(signal_display) > 0:
            s_min, s_max = np.min(signal_display), np.max(signal_display)
            margin = (s_max - s_min) * 0.1 + 0.05  # 添加最小边距
            self.signal_ax.set_ylim(s_min - margin, s_max + margin)
            self.signal_ax.set_xlim(0, display_window_ms)

        # --- 更新频谱图 ---
        n = len(signal)
        if n > 0:
            # 计算 FFT
            sample_rate = self.settings['sample_rate']
            freqs = np.fft.rfftfreq(n, 1 / sample_rate)
            # 归一化 FFT 幅度
            fft_values = np.abs(np.fft.rfft(signal)) / n * 2

            # 只显示关注的频率范围 (例如 0-5000Hz)
            max_freq_display = 5000
            mask = freqs <= max_freq_display

            freqs_display = freqs[mask]
            fft_display = fft_values[mask]

            if len(freqs_display) > 0:
                self.spectrum_line.set_data(freqs_display, fft_display)

                # 动态调整 Y 轴
                max_fft = np.max(fft_display) if len(fft_display) > 0 else 0.1
                self.spectrum_ax.set_ylim(0, max_fft * 1.2 + 0.01)
                self.spectrum_ax.set_xlim(0, max_freq_display)

                # 在频谱图上标记已知 LED 的频率位置
                self.mark_led_frequencies(freqs_display, fft_display)

        # 请求重绘
        self.signal_canvas.draw_idle()
        self.spectrum_canvas.draw_idle()

    def mark_led_frequencies(self, freqs, fft_values):
        """在频谱图上标记各个 LED 的预设频率点，便于对照观察。"""
        if not hasattr(self.calculator, 'leds') or not self.calculator.leds:
            return

        # 清除旧的标记点和文本
        for artist in self.spectrum_ax.collections + self.spectrum_ax.texts:
            if artist != self.spectrum_line:
                artist.remove()

        # 遍历所有 LED，找到其频率对应的 FFT 幅度并标记
        for led in self.calculator.leds:
            freq = led.pwm_freq
            if freq <= freqs[-1]:  # 只标记显示范围内的
                # 找到最接近的频率索引
                idx = np.argmin(np.abs(freqs - freq))
                amplitude = fft_values[idx]

                # 只有当幅度足够大时才标记，避免杂乱
                if amplitude > np.max(fft_values) * 0.05:
                    self.spectrum_ax.plot(freq, amplitude, 'ro', markersize=5, alpha=0.6, zorder=3)
                    self.spectrum_ax.text(freq, amplitude, f'{freq:.0f}',
                                          ha='center', va='bottom', fontsize=7, color='red', alpha=0.8)

    def update_signal_info(self, individual_signals, amplitudes):
        """更新右侧信息面板的文本内容。"""
        if not individual_signals or not amplitudes or not hasattr(self.calculator, 'leds'):
            self.info_text.setText("等待数据...")
            return

        # 1. 计算最近的 LED
        min_dist = float('inf')
        nearest_led = None
        nearest_idx = -1

        # 2. 找出信号最强的 3 个 LED
        # 创建 (索引, 幅度) 的列表并排序
        led_strength = []

        for i, led in enumerate(self.calculator.leds):
            dist = np.sqrt((led.x - self.receiver.x) ** 2 + (led.y - self.receiver.y) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest_led = led
                nearest_idx = i

            # 确保索引不越界
            if i < len(amplitudes):
                led_strength.append((i, led, dist, amplitudes[i]))

        # 按幅度降序排序
        led_strength.sort(key=lambda x: x[3], reverse=True)

        # 3. 计算信号基本统计量
        signal_mean = signal_max = signal_min = 0.0
        if self.current_signal_data:
            _, signal = self.current_signal_data
            if len(signal) > 0:
                signal_mean = np.mean(signal)
                signal_max = np.max(signal)
                signal_min = np.min(signal)

        # 4. 构建 HTML 格式的信息文本
        html = f"""
        <h3 style='margin:0; color:#007BFF;'>当前状态</h3>
        <p style='margin:5px 0;'><b>位置:</b> ({self.receiver.x:.2f}, {self.receiver.y:.2f}, {self.receiver.z:.2f}) m</p>
        <hr>
        <p style='margin:5px 0;'><b>信号统计 (归一化):</b></p>
        <ul style='margin:5px 0; padding-left:20px;'>
            <li>均值: {signal_mean:.4f}</li>
            <li>峰值: {signal_max:.4f}</li>
        </ul>
        <hr>
        <p style='margin:5px 0;'><b>最近信标 (LED-{nearest_idx + 1}):</b></p>
        <ul style='margin:5px 0; padding-left:20px;'>
            <li>频率: {nearest_led.pwm_freq:.1f} Hz</li>
            <li>距离: {min_dist:.2f} m</li>
        </ul>
        <hr>
        <p style='margin:5px 0;'><b>最强信号排行 (Top 3):</b></p>
        <ol style='margin:5px 0; padding-left:20px;'>
        """

        for i in range(min(3, len(led_strength))):
            idx, led, dist, amp = led_strength[i]
            html += f"<li><b>LED-{idx + 1}</b> ({led.pwm_freq:.0f}Hz): 幅度 <b>{amp:.4f}</b> (距离 {dist:.1f}m)</li>"

        html += "</ol>"

        self.info_text.setHtml(html)

    @pyqtSlot()
    def update_status_bar(self):
        """定时更新状态栏信息的槽函数。"""
        # 更新位置信息
        self.position_label.setText(f"当前位置: (X: {self.receiver.x:.2f} m, Y: {self.receiver.y:.2f} m)")

        # 更新系统时间
        self.time_label.setText(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        # 更新录制状态显示
        if self.trajectory_recorder.is_recording:
            self.recording_label.setText("● 正在记录轨迹...")
            self.recording_label.setStyleSheet("color: #28a745; font-weight: bold; margin-left: 10px;")
        else:
            self.recording_label.setText("记录: 已停止")
            self.recording_label.setStyleSheet("color: #dc3545; font-weight: bold; margin-left: 10px;")

        # 更新轨迹统计面板数据
        traj = self.trajectory_recorder.current_trajectory
        num_points = len(traj)
        self.traj_info_label.setText(str(num_points))

        if num_points > 0:
            duration = traj[-1].timestamp
            self.traj_time_label.setText(f"{duration:.2f} s")

            # 计算轨迹总长度
            length = 0.0
            if num_points > 1:
                coords = np.array([[p.x, p.y] for p in traj])
                # 计算相邻点之间的欧几里得距离并求和
                deltas = np.diff(coords, axis=0)
                length = np.sum(np.sqrt((deltas ** 2).sum(axis=1)))
            self.traj_length_label.setText(f"{length:.2f} m")
        else:
            self.traj_time_label.setText("0.00 s")
            self.traj_length_label.setText("0.00 m")

    # --- Matplotlib 交互事件处理 ---

    def on_room_click(self, event):
        """处理房间图上的鼠标按下事件（开始拖拽）。"""
        # 确保点击发生在正确的坐标轴内且是鼠标左键
        if event.inaxes != self.room_ax or event.button != 1:
            return

        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return

        # 计算点击位置与接收器的距离
        distance = np.sqrt((x - self.receiver.x) ** 2 + (y - self.receiver.y) ** 2)

        # 如果点击位置在接收器附近（例如半径 0.8 米内），则判定为选中接收器
        if distance < 0.8:
            self.dragging = True
            # 记录点击点与接收器中心的偏移量，实现平滑拖拽
            self.drag_offset_x = x - self.receiver.x
            self.drag_offset_y = y - self.receiver.y
            self.status_bar.showMessage("提示: 正在拖拽接收器，松开鼠标以放置。")
            # 改变光标形状
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def on_room_motion(self, event):
        """处理房间图上的鼠标移动事件（拖拽中）。"""
        if not self.dragging or event.inaxes != self.room_ax:
            return

        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return

        # 应用偏移量计算新的目标位置
        new_x = x - self.drag_offset_x
        new_y = y - self.drag_offset_y

        # 限制接收器不能移出房间边界
        room_size = self.calculator.room_size if hasattr(self.calculator, 'room_size') else 10.0
        margin = 0.1
        new_x = np.clip(new_x, margin, room_size - margin)
        new_y = np.clip(new_y, margin, room_size - margin)

        # 更新接收器对象坐标
        self.receiver.x = new_x
        self.receiver.y = new_y

        # 仅更新接收器图标的位置，使用高效绘图
        self.receiver_dot.set_data([new_x], [new_y])
        self.room_canvas.draw_idle()

    def on_room_release(self, event):
        """处理房间图上的鼠标释放事件（结束拖拽）。"""
        if self.dragging and event.button == 1:
            self.dragging = False
            self.status_bar.clearMessage()
            # 恢复光标形状
            self.setCursor(Qt.CursorShape.ArrowCursor)
            # 拖拽结束后立即触发一次计算，确保信号图更新
            self.request_signal_calculation()

    # --- 按钮槽函数 ---

    @pyqtSlot()
    def toggle_recording(self):
        """切换录制按钮状态的槽函数。"""
        if self.record_btn.isChecked():
            # 开始录制
            if self.settings['auto_clear']:
                self.clear_trajectory()
            self.trajectory_recorder.start_recording()
            self.record_btn.setText("停止记录")
        else:
            # 停止录制
            self.trajectory_recorder.stop_recording()
            self.record_btn.setText("开始记录轨迹")

        # 立即更新状态栏以反映变化
        self.update_status_bar()

    @pyqtSlot()
    def clear_trajectory(self):
        """清除轨迹按钮槽函数。"""
        if self.trajectory_recorder.current_trajectory:
            reply = QMessageBox.question(
                self, '确认清除', "确定要清除当前所有已记录的轨迹数据吗？此操作不可恢复。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.No:
                return

        self.trajectory_recorder.clear()
        self.trajectory_line.set_data([], [])
        self.room_canvas.draw_idle()
        self.update_status_bar()

    @pyqtSlot()
    def export_trajectory(self):
        """导出 CSV 数据按钮槽函数。"""
        if not self.trajectory_recorder.current_trajectory:
            QMessageBox.warning(self, "无法导出", "当前没有已记录的轨迹数据。请先进行记录。")
            return

        # 生成默认文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"trajectory_data_{timestamp}.csv"

        # 打开文件保存对话框
        filename, filter_selected = QFileDialog.getSaveFileName(
            self, "保存轨迹数据 (CSV)", default_name, "CSV 文件 (*.csv);;所有文件 (*.*)"
        )

        if filename:
            # 根据单选按钮决定是否导出详细数据
            detailed = self.export_detailed_radio.isChecked()
            try:
                if self.trajectory_recorder.save_to_csv(filename, detailed):
                    QMessageBox.information(self, "导出成功", f"轨迹数据已成功保存至:\n{filename}")
                else:
                    QMessageBox.critical(self, "导出失败", "保存文件时发生未知错误。")
            except Exception as e:
                QMessageBox.critical(self, "导出出错", f"保存文件时发生错误:\n{e}")

    @pyqtSlot()
    def export_trajectory_plot(self):
        """导出轨迹图像按钮槽函数。"""
        # 这里简单复用了房间图的保存功能
        # 更好的做法可能是创建一个新的 Figure 专门用于导出，仅包含轨迹和必要的元素
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"trajectory_plot_{timestamp}.png"

        filename, filter_selected = QFileDialog.getSaveFileName(
            self, "保存轨迹图像", default_name, "PNG 图像 (*.png);;JPEG 图像 (*.jpg);;PDF 文件 (*.pdf)"
        )

        if filename:
            try:
                # 保存当前房间图的视图
                self.room_fig.savefig(filename, dpi=300, bbox_inches='tight')
                QMessageBox.information(self, "保存成功", f"轨迹图像已保存至:\n{filename}")
            except Exception as e:
                QMessageBox.critical(self, "保存出错", f"保存图像时发生错误:\n{e}")

    @pyqtSlot()
    def open_settings(self):
        """打开设置对话框槽函数。"""
        dialog = SettingsDialog(self)
        # 将当前设置应用到对话框控件
        dialog.set_settings(self.settings)

        # 以模态方式运行对话框，等待用户操作结果
        if dialog.exec() == QDialog.DialogCode.Accepted:
            # 获取修改后的设置
            new_settings = dialog.get_settings()
            old_settings = self.settings.copy()
            self.settings.update(new_settings)

            # 应用设置变更
            self._apply_settings_changes(old_settings, new_settings)

            # 保存新设置到文件
            try:
                with open(self.CONFIG_FILE, 'w', encoding='utf-8') as f:
                    json.dump(self.settings, f, ensure_ascii=False, indent=4)
                self.status_bar.showMessage("参数设置已保存并更新。", 3000)
            except Exception as e:
                QMessageBox.warning(self, "保存失败", f"无法保存配置文件: {e}")

    def _apply_settings_changes(self, old_settings, new_settings):
        """应用设置变更，根据需要重建对象或清除缓存。"""
        # 更新记录器参数
        self.trajectory_recorder.max_points = new_settings['max_points']
        self.trajectory_recorder.record_interval = new_settings['record_interval']

        # 更新轨迹显示样式
        self.trajectory_line.set_color(new_settings['trajectory_color'])
        self.trajectory_line.set_linewidth(new_settings['trajectory_width'])
        self.room_canvas.draw_idle()

        # 更新接收器高度
        if old_settings['receiver_height'] != new_settings['receiver_height']:
            self.receiver.z = new_settings['receiver_height']
            self.signal_cache.clear()  # 高度改变，信号必然改变，清空缓存

        # 检查是否需要重建计算器 (如果关键参数发生变化)
        critical_keys = ['led_spacing', 'led_height', 'sample_rate', 'duration']
        needs_rebuild = any(old_settings[k] != new_settings[k] for k in critical_keys)

        if needs_rebuild:
            self.status_bar.showMessage("关键参数变更，正在重建仿真模型...", 2000)
            # 停止旧线程
            self.calculator_worker.stop()
            # 重建计算器
            self.create_calculator()
            # 重建并启动新线程
            self._init_worker_thread()
            # 清空缓存和绘图
            self.signal_cache.clear()
            self.init_room_plot()
            # 请求新计算
            QTimer.singleShot(500, self.request_initial_calculation)
            QMessageBox.information(self, "提示", "仿真模型参数已更新，系统已重置。")

    @pyqtSlot()
    def reset_view(self):
        """重置视图和状态槽函数。"""
        # 重置接收器位置到中心
        room_size = self.calculator.room_size if hasattr(self.calculator, 'room_size') else 10.0
        self.set_receiver_position(room_size / 2.0, room_size / 2.0)

        # 清除轨迹
        self.clear_trajectory()

        # 清除缓存并重置统计
        self.signal_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_label.setText("缓存状态: 已重置")

        # 立即请求一次计算
        self.request_signal_calculation()
        self.status_bar.showMessage("视图和状态已重置。", 2000)

    def set_receiver_position(self, x, y):
        """辅助方法：设置接收器位置并更新显示。"""
        self.receiver.x = x
        self.receiver.y = y
        self.receiver_dot.set_data([x], [y])
        self.room_canvas.draw_idle()

    @pyqtSlot()
    def show_about(self):
        """显示关于对话框槽函数。"""
        about_text = """
        <h2 style='color: #007BFF;'>LED室内定位系统仿真软件 (PyQt6版)</h2>
        <p><b>版本:</b> v1.1.0</p>
        <p><b>版权所有 (C) 2026 小云</b></p>
        <p><b>GitHub:</b> <a href='https://github.com/xy200303/LED_Positioning_System'>https://github.com/xy200303/LED_Positioning_System</a></p>
        <hr>
        <p><b>主要功能:</b></p>
        <ul>
            <li>基于物理模型的LED可见光信号实时仿真。</li>
            <li>交互式界面：支持拖拽移动接收器，实时观测信号变化。</li>
            <li>多视图显示：提供房间平面图、时域波形图和FFT频谱图。</li>
            <li>轨迹记录功能：支持记录运动轨迹并导出为CSV数据或图像。</li>
            <li>高度可配置：可自定义LED阵列参数和信号参数。</li>
        </ul>
        <p>本软件用于科研与教学演示，基于 Python 与 PyQt6 开发。</p>
        """
        # 使用 QMessageBox 显示 HTML 格式的关于信息
        QMessageBox.about(self, "关于软件", about_text)

    def closeEvent(self, event):
        """窗口关闭事件处理函数，负责清理资源。"""
        # 停止所有定时器
        if hasattr(self, 'status_timer') and self.status_timer.isActive():
            self.status_timer.stop()
        if hasattr(self, 'calc_request_timer') and self.calc_request_timer.isActive():
            self.calc_request_timer.stop()

        # 安全停止计算线程
        if hasattr(self, 'calculator_worker') and self.calculator_worker.isRunning():
            self.calculator_worker.stop()

        # 接受关闭事件
        event.accept()


# ==========================================
# 程序入口
# ==========================================

def main():
    """应用程序主入口函数。"""
    # 创建 Qt 应用程序实例
    app = QApplication(sys.argv)

    # 设置应用程序风格 (可选 'Fusion', 'Windows', 'macOS' 等)
    # Fusion 风格在不同平台上具有较好的一致性
    app.setStyle(QStyleFactory.create('Fusion'))

    # 设置全局默认字体
    font = QFont("Microsoft YaHei UI", 9)  # 优先使用微软雅黑
    font.setStyleHint(QFont.StyleHint.SansSerif)
    app.setFont(font)

    # 创建并显示主窗口
    window = LEDRoomVisualizer()
    window.show()

    # 进入应用程序主事件循环
    sys.exit(app.exec())


if __name__ == '__main__':
    main()