# LED室内定位系统仿真软件
import json
import os
import sys
import time
import warnings
from datetime import datetime

import matplotlib
import pandas as pd
from PyQt5.QtCore import QTimer, pyqtSignal, QThread, pyqtSlot
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QComboBox, QGroupBox,
                             QPushButton, QTextEdit, QDoubleSpinBox,
                             QSpinBox, QCheckBox, QTabWidget, QStatusBar, QRadioButton, QFileDialog,
                             QMessageBox, QDialog, QDialogButtonBox,
                             QFormLayout)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from PWMSignalCalculator import *

# warnings.filterwarnings('ignore')

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.use('Qt5Agg')


# 轨迹点数据结构
@dataclass
class TrajectoryPoint:
    """轨迹点数据结构"""
    x: float
    y: float
    z: float
    t:np.ndarray
    timestamp: float
    total_signal: np.ndarray = None
    amplitudes: List[float] = None
    individual_signals: List[Dict] = None


    def to_dict(self):
        """转换为字典格式"""
        data = {
            'timestamp': self.timestamp,
            'x': self.x,
            'y': self.y,
            'z': self.z,
            'signals':self.total_signal.tolist(),
            't':self.t.tolist(),
        }
        return data

    def to_detailed_dict(self):
        """获取详细数据（包括所有LED信息）"""
        data = self.to_dict()
        if self.individual_signals is not None:
            # 将字典列表中的 numpy 数组转换为列表
            converted_list = []
            for item in self.individual_signals:  # item 是字典
                if isinstance(item, dict):
                    converted_dict = {}
                    for key, value in item.items():
                        # 如果值是 numpy 数组，转换为列表
                        if hasattr(value, 'tolist'):
                            converted_dict[key] = value.tolist()
                        else:
                            converted_dict[key] = value
                    converted_list.append(converted_dict)
                else:
                    # 如果不是字典，保持原样
                    converted_list.append(item)
            data['individual_signals'] = converted_list
        signal_mean = np.mean(self.total_signal) if self.total_signal is not None else 0
        signal_max = np.max(self.total_signal) if self.total_signal is not None else 0
        signal_min = np.min(self.total_signal) if self.total_signal is not None else 0
        data['signal_min']=signal_min
        data['signal_max']=signal_max
        data['signal_mean']=signal_mean
        return data


class TrajectoryRecorder:
    """轨迹记录器"""

    def __init__(self, max_points=1000):
        self.points = []
        self.max_points = max_points
        self.is_recording = False
        self.start_time = None
        self.current_trajectory = []
        self.record_interval = 0.1  # 默认记录间隔
        self.last_record_time = 0

    def start_recording(self):
        """开始记录"""
        self.is_recording = True
        self.current_trajectory = []
        self.start_time = time.time()
        self.last_record_time = 0

    def stop_recording(self):
        """停止记录"""
        self.is_recording = False

    def add_point(self, point: TrajectoryPoint):
        """添加轨迹点"""
        if not self.is_recording:
            return

        current_time = time.time()
        if self.start_time is None:
            self.start_time = current_time

        # 检查记录间隔
        if current_time - self.last_record_time < self.record_interval:
            return

        point.timestamp = current_time - self.start_time
        self.current_trajectory.append(point)
        self.last_record_time = current_time

        # 限制轨迹长度
        if len(self.current_trajectory) > self.max_points:
            self.current_trajectory.pop(0)

    def clear(self):
        """清除轨迹"""
        self.current_trajectory = []
        self.start_time = None

    def get_trajectory_df(self, detailed=False):
        """获取轨迹的DataFrame"""
        if not self.current_trajectory:
            return pd.DataFrame()
        if detailed:
            data = [point.to_detailed_dict() for point in self.current_trajectory]
        else:
            data = [point.to_dict() for point in self.current_trajectory]

        return pd.DataFrame(data)

    def save_to_csv(self, filename, detailed=False):
        """保存为CSV文件"""
        df = self.get_trajectory_df(detailed)
        if not df.empty:
            df.to_csv(filename, index=False, encoding='utf-8-sig')
            return True
        return False

    def get_xy_coords(self):
        """获取XY坐标"""
        if not self.current_trajectory:
            return [], []
        x = [p.x for p in self.current_trajectory]
        y = [p.y for p in self.current_trajectory]
        return x, y

    def get_signal_history(self, n_points=100):
        """获取信号历史"""
        if not self.current_trajectory:
            return [], []

        history = self.current_trajectory[-n_points:]
        times = [p.timestamp for p in history]
        signals = [np.mean(p.total_signal) if p.total_signal is not None else 0 for p in history]
        return times, signals


class SettingsDialog(QDialog):
    """参数设置对话框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.setWindowTitle("系统参数设置")
        self.setGeometry(200, 200, 500, 600)

        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()

        # 创建标签页
        tab_widget = QTabWidget()

        # 1. 系统参数
        system_tab = QWidget()
        system_layout = QFormLayout()

        # LED参数
        system_layout.addRow(QLabel("<b>LED系统参数</b>"))

        self.led_spacing_input = QDoubleSpinBox()
        self.led_spacing_input.setRange(0.5, 5.0)
        self.led_spacing_input.setValue(2.0)
        self.led_spacing_input.setSingleStep(0.1)
        system_layout.addRow("LED间距 (m):", self.led_spacing_input)

        self.led_height_input = QDoubleSpinBox()
        self.led_height_input.setRange(1.0, 5.0)
        self.led_height_input.setValue(2.5)
        self.led_height_input.setSingleStep(0.1)
        system_layout.addRow("LED高度 (m):", self.led_height_input)

        system_layout.addRow(QLabel(""))

        # 接收器参数
        system_layout.addRow(QLabel("<b>接收器参数</b>"))

        self.receiver_height_input = QDoubleSpinBox()
        self.receiver_height_input.setRange(0.1, 3.0)
        self.receiver_height_input.setValue(1.2)
        self.receiver_height_input.setSingleStep(0.1)
        system_layout.addRow("接收器高度 (m):", self.receiver_height_input)

        system_tab.setLayout(system_layout)
        tab_widget.addTab(system_tab, "系统参数")

        # 2. 信号参数
        signal_tab = QWidget()
        signal_layout = QFormLayout()

        self.sample_rate_input = QSpinBox()
        self.sample_rate_input.setRange(1000, 100000)
        self.sample_rate_input.setValue(10000)
        self.sample_rate_input.setSingleStep(1000)
        signal_layout.addRow("采样率 (Hz):", self.sample_rate_input)

        self.duration_input = QDoubleSpinBox()
        self.duration_input.setRange(0.01, 1.0)
        self.duration_input.setValue(0.1)
        self.duration_input.setSingleStep(0.01)
        signal_layout.addRow("信号时长 (s):", self.duration_input)

        self.duty_cycle_input = QDoubleSpinBox()
        self.duty_cycle_input.setRange(0.1, 0.9)
        self.duty_cycle_input.setValue(0.5)
        self.duty_cycle_input.setSingleStep(0.1)
        signal_layout.addRow("占空比:", self.duty_cycle_input)

        signal_tab.setLayout(signal_layout)
        tab_widget.addTab(signal_tab, "信号参数")

        # 3. 轨迹记录参数
        record_tab = QWidget()
        record_layout = QFormLayout()

        self.record_interval_input = QDoubleSpinBox()
        self.record_interval_input.setRange(0.01, 1.0)
        self.record_interval_input.setValue(0.1)
        self.record_interval_input.setSingleStep(0.01)
        record_layout.addRow("记录间隔 (s):", self.record_interval_input)

        self.max_points_input = QSpinBox()
        self.max_points_input.setRange(100, 10000)
        self.max_points_input.setValue(1000)
        self.max_points_input.setSingleStep(100)
        record_layout.addRow("最大记录点数:", self.max_points_input)

        self.auto_clear_check = QCheckBox("记录前自动清除")
        self.auto_clear_check.setChecked(True)
        record_layout.addRow(self.auto_clear_check)

        record_tab.setLayout(record_layout)
        tab_widget.addTab(record_tab, "轨迹记录")

        # 4. 显示参数
        display_tab = QWidget()
        display_layout = QFormLayout()

        self.trajectory_color_combo = QComboBox()
        self.trajectory_color_combo.addItems(['blue', 'red', 'green', 'purple', 'orange', 'cyan'])
        display_layout.addRow("轨迹颜色:", self.trajectory_color_combo)

        self.trajectory_width_input = QSpinBox()
        self.trajectory_width_input.setRange(1, 10)
        self.trajectory_width_input.setValue(2)
        display_layout.addRow("轨迹线宽:", self.trajectory_width_input)

        self.real_time_calc_check = QCheckBox("启用实时计算")
        self.real_time_calc_check.setChecked(True)
        display_layout.addRow(self.real_time_calc_check)

        display_tab.setLayout(display_layout)
        tab_widget.addTab(display_tab, "显示设置")

        layout.addWidget(tab_widget)

        # 按钮
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        self.setLayout(layout)

    def get_settings(self):
        """获取设置"""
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

    def set_settings(self, settings):
        """设置参数"""
        self.led_spacing_input.setValue(settings.get('led_spacing', 2.0))
        self.led_height_input.setValue(settings.get('led_height', 2.5))
        self.receiver_height_input.setValue(settings.get('receiver_height', 0))
        self.sample_rate_input.setValue(settings.get('sample_rate', 10000))
        self.duration_input.setValue(settings.get('duration', 0.1))
        self.duty_cycle_input.setValue(settings.get('duty_cycle', 0.5))
        self.record_interval_input.setValue(settings.get('record_interval', 0.1))
        self.max_points_input.setValue(settings.get('max_points', 1000))
        self.auto_clear_check.setChecked(settings.get('auto_clear', True))
        self.trajectory_color_combo.setCurrentText(settings.get('trajectory_color', 'blue'))
        self.trajectory_width_input.setValue(settings.get('trajectory_width', 2))
        self.real_time_calc_check.setChecked(settings.get('real_time_calc', True))


class SignalCalculatorWorker(QThread):
    """信号计算工作线程"""

    calculation_complete = pyqtSignal(object, object, list, list)

    def __init__(self, calculator, receiver):
        super().__init__()
        self.calculator = calculator
        self.receiver = receiver
        self._is_running = True
        self._needs_calculation = False

    def run(self):
        """运行线程"""
        while self._is_running:
            if self._needs_calculation:
                try:
                    # 计算信号
                    t, total_signal, individual_signals, amplitudes = self.calculator.calculate_total_signal(
                        self.receiver
                    )
                    # 发射计算结果
                    self.calculation_complete.emit(t, total_signal, individual_signals, amplitudes)

                except Exception as e:
                    print(f"信号计算错误: {e}")

                finally:
                    self._needs_calculation = False

            # 短暂休眠避免CPU占用过高
            self.msleep(100)

    def request_calculation(self):
        """请求计算"""
        self._needs_calculation = True

    def stop(self):
        """停止线程"""
        self._is_running = False
        self.wait()


class LEDRoomVisualizer(QMainWindow):
    """LED房间可视化主窗口"""

    def __init__(self):
        super().__init__()

        #加载配置文件
        if os.path.exists('./config.json'):
            with open('./config.json', 'r',encoding='utf-8') as f:
                self.settings=json.load(f)
        else:
            # 初始化设置
            self.settings = {
                'led_spacing': 2.0,
                'led_height': 2.5,
                'receiver_height': 0,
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
            with open("./config.json", 'w', encoding='utf-8') as f:
                json.dump(self.settings, f, ensure_ascii=False, indent=4)

        # 创建计算器
        self.create_calculator()

        # 初始接收器位置
        self.receiver = Receiver(x=8.0, y=8.0, z=self.settings['receiver_height'])

        # 轨迹记录器
        self.trajectory_recorder = TrajectoryRecorder(max_points=self.settings['max_points'])
        self.trajectory_recorder.record_interval = self.settings['record_interval']

        # 拖拽相关
        self.dragging = False
        self.drag_offset_x = 0
        self.drag_offset_y = 0

        # 信号缓存
        self.signal_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

        # 当前信号数据
        self.current_signal_data = None
        self.current_spectrum_data = None

        # 初始化UI
        self.init_ui()

        # 初始化图形
        self.init_plots()

        # 创建计算线程
        self.calculator_worker = SignalCalculatorWorker(self.calculator, self.receiver)
        self.calculator_worker.calculation_complete.connect(self.on_signal_calculated)
        self.calculator_worker.start()

        # 开始实时更新
        self.start_real_time_updates()

        # 初始计算
        QTimer.singleShot(100, self.request_initial_calculation)

    def create_calculator(self):
        """创建PWM信号计算器"""
        # LED频率矩阵
        self.freq_matrix = np.array([
            [831.25, 962.50, 568.75, 362.5, 587.50, 906.25, 681.25],
            [700.00, 343.75, 118.75, 775.0, 137.50, 287.50, 456.25],
            [512.50, 981.25, 550.00, 1000.0, 437.50, 943.75, 606.25],
            [306.25, 756.25, 325.00, 100.0, 718.75, 156.25, 381.25],
            [868.75, 193.75, 531.25, 925.0, 418.75, 887.50, 625.00],
            [662.50, 400.00, 737.50, 175.0, 643.75, 212.50, 793.75],
            [231.25, 493.75, 268.75, 475.0, 850.00, 250.00, 812.50]
        ], dtype=float)

        self.calculator = PWMSignalCalculator(
            freq_matrix=self.freq_matrix,
            led_spacing=self.settings['led_spacing'],
            sample_rate=self.settings['sample_rate'],
            duration=self.settings['duration'],
            led_height=self.settings['led_height'],
        )

    def init_ui(self):
        """初始化用户界面"""
        self.setWindowTitle('LED室内定位系统仿真软件')
        self.setGeometry(50, 50, 1600, 900)

        # 设置样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QGroupBox {
                font-weight: bold;
                border: 1px solid #cccccc;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                background-color: #4CAF50;
                border: none;
                color: white;
                padding: 6px 12px;
                text-align: center;
                border-radius: 3px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
            QPushButton#recordButton:checked {
                background-color: #f44336;
            }
            QPushButton#recordButton:checked:hover {
                background-color: #d32f2f;
            }
            QTextEdit {
                border: 1px solid #cccccc;
                border-radius: 3px;
                padding: 4px;
                background-color: white;
            }
            QLabel {
                padding: 2px;
            }
        """)

        # 创建中心窗口
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(5)

        # 左侧：房间布局
        left_panel = self.create_left_panel()
        main_layout.addWidget(left_panel, 6)  # 60%宽度

        # 右侧：信号显示和控制
        right_panel = self.create_right_panel()
        main_layout.addWidget(right_panel, 4)  # 40%宽度

        # 创建状态栏
        self.setup_status_bar()

        # 创建菜单栏
        self.setup_menu_bar()

    def create_left_panel(self):
        """创建左侧面板（房间布局）"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # 房间图
        self.room_fig = Figure(figsize=(10, 8), dpi=100)
        self.room_canvas = FigureCanvas(self.room_fig)
        self.room_ax = self.room_fig.add_subplot(111)

        # 添加导航工具栏
        room_toolbar = NavigationToolbar(self.room_canvas, self)

        layout.addWidget(QLabel("<h3>LED房间布局</h3>"))
        layout.addWidget(self.room_canvas)
        layout.addWidget(room_toolbar)

        # 连接鼠标事件
        self.room_canvas.mpl_connect('button_press_event', self.on_room_click)
        self.room_canvas.mpl_connect('motion_notify_event', self.on_room_motion)
        self.room_canvas.mpl_connect('button_release_event', self.on_room_release)

        return panel

    def create_right_panel(self):
        """创建右侧面板（信号显示和控制）"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # 创建选项卡
        self.tab_widget = QTabWidget()

        # 标签页1：实时信号
        signal_tab = self.create_signal_tab()
        self.tab_widget.addTab(signal_tab, "实时信号")

        # 标签页2：轨迹控制
        traj_tab = self.create_trajectory_tab()
        self.tab_widget.addTab(traj_tab, "轨迹控制")

        layout.addWidget(self.tab_widget)

        return panel

    def create_signal_tab(self):
        """创建信号显示标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # 信号图容器
        signal_group = QGroupBox("方波信号")
        signal_layout = QVBoxLayout()

        self.signal_fig = Figure(figsize=(6, 4), dpi=100)
        self.signal_canvas = FigureCanvas(self.signal_fig)
        self.signal_ax = self.signal_fig.add_subplot(111)

        signal_toolbar = NavigationToolbar(self.signal_canvas, self)

        signal_layout.addWidget(self.signal_canvas)
        signal_layout.addWidget(signal_toolbar)
        signal_group.setLayout(signal_layout)
        layout.addWidget(signal_group)

        # 频谱图容器
        spectrum_group = QGroupBox("频谱分析")
        spectrum_layout = QVBoxLayout()

        self.spectrum_fig = Figure(figsize=(6, 4), dpi=100)
        self.spectrum_canvas = FigureCanvas(self.spectrum_fig)
        self.spectrum_ax = self.spectrum_fig.add_subplot(111)

        spectrum_toolbar = NavigationToolbar(self.spectrum_canvas, self)

        spectrum_layout.addWidget(self.spectrum_canvas)
        spectrum_layout.addWidget(spectrum_toolbar)
        spectrum_group.setLayout(spectrum_layout)
        layout.addWidget(spectrum_group)

        # 信号信息
        info_group = QGroupBox("信号信息")
        info_layout = QVBoxLayout()

        self.info_text = QTextEdit()
        self.info_text.setMaximumHeight(150)
        self.info_text.setReadOnly(True)
        info_layout.addWidget(self.info_text)

        # 缓存信息
        self.cache_label = QLabel("缓存命中: 0/0 (0%)")
        info_layout.addWidget(self.cache_label)

        info_group.setLayout(info_layout)
        layout.addWidget(info_group)

        return tab

    def create_trajectory_tab(self):
        """创建轨迹控制标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # 轨迹控制
        control_group = QGroupBox("轨迹记录控制")
        control_layout = QVBoxLayout()

        # 记录按钮
        self.record_btn = QPushButton("● 开始记录轨迹")
        self.record_btn.setCheckable(True)
        self.record_btn.setObjectName("recordButton")
        self.record_btn.clicked.connect(self.toggle_recording)
        control_layout.addWidget(self.record_btn)

        # 控制按钮
        btn_layout = QHBoxLayout()

        clear_btn = QPushButton("清除轨迹")
        clear_btn.clicked.connect(self.clear_trajectory)
        btn_layout.addWidget(clear_btn)

        control_layout.addLayout(btn_layout)
        control_group.setLayout(control_layout)
        layout.addWidget(control_group)

        # 轨迹信息
        info_group = QGroupBox("轨迹信息")
        info_layout = QVBoxLayout()

        self.traj_info_label = QLabel("记录点数: 0")
        info_layout.addWidget(self.traj_info_label)

        self.traj_time_label = QLabel("记录时长: 0.00s")
        info_layout.addWidget(self.traj_time_label)

        self.traj_length_label = QLabel("轨迹长度: 0.00m")
        info_layout.addWidget(self.traj_length_label)

        info_group.setLayout(info_layout)
        layout.addWidget(info_group)

        # 导出选项
        export_group = QGroupBox("数据导出")
        export_layout = QVBoxLayout()

        # 导出格式选项
        format_layout = QHBoxLayout()
        format_layout.addWidget(QLabel("导出格式:"))

        self.export_simple_radio = QRadioButton("简单格式")
        self.export_simple_radio.setChecked(True)
        format_layout.addWidget(self.export_simple_radio)

        self.export_detailed_radio = QRadioButton("详细格式")
        format_layout.addWidget(self.export_detailed_radio)

        export_layout.addLayout(format_layout)

        # 导出按钮
        export_btn_layout = QHBoxLayout()

        export_csv_btn = QPushButton("导出为CSV")
        export_csv_btn.clicked.connect(self.export_trajectory)
        export_btn_layout.addWidget(export_csv_btn)

        export_plot_btn = QPushButton("导出轨迹图")
        export_plot_btn.clicked.connect(self.export_trajectory_plot)
        export_btn_layout.addWidget(export_plot_btn)

        export_layout.addLayout(export_btn_layout)
        export_group.setLayout(export_layout)
        layout.addWidget(export_group)

        return tab

    def setup_menu_bar(self):
        """设置菜单栏"""
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件")

        settings_action = file_menu.addAction("参数设置")
        settings_action.triggered.connect(self.open_settings)

        file_menu.addSeparator()

        exit_action = file_menu.addAction("退出")
        exit_action.triggered.connect(self.close)

        # 视图菜单
        view_menu = menubar.addMenu("视图")

        reset_view_action = view_menu.addAction("重置视图")
        reset_view_action.triggered.connect(self.reset_view)

        # 帮助菜单
        help_menu = menubar.addMenu("帮助")

        about_action = help_menu.addAction("关于")
        about_action.triggered.connect(self.show_about)

    def setup_status_bar(self):
        """设置状态栏"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        # 位置信息
        self.position_label = QLabel()
        self.status_bar.addWidget(self.position_label)

        # 记录状态
        self.recording_label = QLabel("记录: 停止")
        self.recording_label.setStyleSheet("color: red; font-weight: bold;")
        self.status_bar.addWidget(self.recording_label)

        # 计算状态
        self.calc_status_label = QLabel("计算: 空闲")
        self.status_bar.addWidget(self.calc_status_label)

        # 时间
        self.time_label = QLabel()
        self.status_bar.addPermanentWidget(self.time_label)

        # 更新状态栏
        self.update_status_bar()

    def init_plots(self):
        """初始化所有图形"""
        # 初始化房间图
        self.init_room_plot()

        # 初始化信号图
        self.signal_ax.clear()
        self.signal_ax.set_xlabel('时间 (毫秒)')
        self.signal_ax.set_ylabel('幅度')
        self.signal_ax.set_title('叠加方波信号')
        self.signal_ax.grid(True, alpha=0.3)

        # 创建信号线
        self.signal_line, = self.signal_ax.plot([], [], 'b-', linewidth=1.5, label='方波信号')
        self.signal_ax.legend(loc='upper right')

        # 设置坐标轴范围
        self.signal_ax.set_xlim(0, 20)  # 0-20ms
        self.signal_ax.set_ylim(-0.1, 0.5)  # 初始范围

        # 初始化频谱图
        self.spectrum_ax.clear()
        self.spectrum_ax.set_xlabel('频率 (Hz)')
        self.spectrum_ax.set_ylabel('幅度')
        self.spectrum_ax.set_title('频谱分析')
        self.spectrum_ax.grid(True, alpha=0.3)

        # 创建频谱线
        self.spectrum_line, = self.spectrum_ax.plot([], [], 'g-', linewidth=1.5, label='频谱')
        self.spectrum_ax.legend(loc='upper right')

        # 设置坐标轴范围
        self.spectrum_ax.set_xlim(0, 5000)  # 0-5000Hz
        self.spectrum_ax.set_ylim(0, 1)  # 初始范围

        # 绘制
        self.signal_canvas.draw()
        self.spectrum_canvas.draw()

    def init_room_plot(self):
        """初始化房间图"""
        self.room_ax.clear()

        # 设置坐标轴
        self.room_ax.set_xlim(0, self.calculator.room_size)
        self.room_ax.set_ylim(0, self.calculator.room_size)
        self.room_ax.set_xlabel('X坐标 (米)')
        self.room_ax.set_ylabel('Y坐标 (米)')
        self.room_ax.set_title('LED阵列布局 (拖拽小球移动接收器)')
        self.room_ax.set_aspect('equal')
        self.room_ax.grid(True, alpha=0.3, linestyle='--')

        # 绘制房间边界
        room_rect = Rectangle((0, 0), self.calculator.room_size, self.calculator.room_size,
                              linewidth=2, edgecolor='black', facecolor='none')
        self.room_ax.add_patch(room_rect)

        # 提取LED坐标和频率
        led_x = [led.x for led in self.calculator.leds]
        led_y = [led.y for led in self.calculator.leds]
        frequencies = [led.pwm_freq for led in self.calculator.leds]

        # 绘制LED点
        led_size = 300
        cmap = 'viridis'
        self.led_scatter = self.room_ax.scatter(led_x, led_y, c=frequencies,
                                                cmap=cmap, s=led_size, alpha=0.8,
                                                edgecolors='black', linewidth=1.5, zorder=2)

        # 添加颜色条
        self.colorbar = self.room_fig.colorbar(self.led_scatter, ax=self.room_ax, pad=0.02)
        self.colorbar.set_label('PWM频率 (Hz)')

        # 创建频率标签
        self.freq_texts = []
        for i, led in enumerate(self.calculator.leds):
            text = self.room_ax.text(led.x, led.y + 0.4, f'{led.pwm_freq:.1f}Hz',
                                     ha='center', va='bottom', fontsize=9, fontweight='bold',
                                     bbox=dict(boxstyle='round,pad=0.2',
                                               facecolor='white', alpha=0.7))
            text.set_visible(True)
            self.freq_texts.append(text)

        # 绘制接收器
        self.receiver_dot, = self.room_ax.plot(
            self.receiver.x, self.receiver.y,
            'ro', markersize=20, zorder=3, label='接收器',
            markerfacecolor='red', markeredgecolor='black',
            markeredgewidth=2, alpha=0.8
        )

        # 轨迹线
        self.trajectory_line, = self.room_ax.plot([], [],
                                                  color=self.settings['trajectory_color'],
                                                  linewidth=self.settings['trajectory_width'],
                                                  alpha=0.6, label='轨迹')

        # 添加图例
        self.room_ax.legend(loc='upper right')

        # 绘制
        self.room_canvas.draw()

    def start_real_time_updates(self):
        """开始实时更新"""
        # 状态栏更新定时器
        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self.update_status_bar)
        self.status_timer.start(100)  # 100ms更新一次

        # 信号计算请求定时器
        self.calc_request_timer = QTimer()
        self.calc_request_timer.timeout.connect(self.request_signal_calculation)
        self.calc_request_timer.start(200)  # 200ms请求一次计算

    def request_initial_calculation(self):
        """请求初始计算"""
        self.calculator_worker.request_calculation()
        self.calc_status_label.setText("计算: 初始计算中...")

    def request_signal_calculation(self):
        """请求信号计算"""
        if not self.settings['real_time_calc']:
            return

        # 生成缓存键
        cache_key = (round(self.receiver.x, 2), round(self.receiver.y, 2),
                     round(self.receiver.z, 2))

        # 检查缓存
        if cache_key in self.signal_cache:
            self.cache_hits += 1
            t, signal, amplitudes = self.signal_cache[cache_key]
            self.update_signal_plots(t, signal)

            # 更新缓存信息
            total = self.cache_hits + self.cache_misses
            hit_rate = (self.cache_hits / total * 100) if total > 0 else 0
            self.cache_label.setText(f"缓存命中: {self.cache_hits}/{total} ({hit_rate:.1f}%)")
        else:
            self.cache_misses += 1
            self.calculator_worker.request_calculation()
            self.calc_status_label.setText("计算: 进行中...")

    @pyqtSlot(object, object, list, list)
    def on_signal_calculated(self, t, total_signal, individual_signals, amplitudes):
        """信号计算完成"""
        # print(f"信号计算完成: t长度={len(t)}, signal长度={len(total_signal)}")

        # 更新缓存
        cache_key = (round(self.receiver.x, 2), round(self.receiver.y, 2),
                     round(self.receiver.z, 2))
        self.signal_cache[cache_key] = (t, total_signal, amplitudes)

        # 限制缓存大小
        if len(self.signal_cache) > 100:
            oldest_key = next(iter(self.signal_cache))
            del self.signal_cache[oldest_key]

        # 存储当前数据
        self.current_signal_data = (t, total_signal)

        # 更新信号图
        self.update_signal_plots(t, total_signal)

        # 更新信号信息
        self.update_signal_info(individual_signals, amplitudes)

        # 记录轨迹点
        if self.trajectory_recorder.is_recording:
            # 创建轨迹点
            point = TrajectoryPoint(
                x=self.receiver.x,
                y=self.receiver.y,
                z=self.receiver.z,
                timestamp=time.time(),
                total_signal=total_signal.copy(),
                t=t.copy(),
                amplitudes=amplitudes.copy(),
                individual_signals=individual_signals.copy() if individual_signals else None
            )
            self.trajectory_recorder.add_point(point)

            # 更新轨迹显示
            traj_x, traj_y = self.trajectory_recorder.get_xy_coords()
            self.trajectory_line.set_data(traj_x, traj_y)
            self.room_canvas.draw_idle()

        # 更新计算状态
        self.calc_status_label.setText("计算: 完成")

        # 更新缓存信息
        total = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total * 100) if total > 0 else 0
        self.cache_label.setText(f"缓存命中: {self.cache_hits}/{total} ({hit_rate:.1f}%)")

    def update_signal_plots(self, t, signal):
        """更新信号图"""
        if len(t) == 0 or len(signal) == 0:
            print("警告: 信号数据为空")
            return

        print(f"更新信号图: t={len(t)}, signal={len(signal)}")

        # 更新方波信号图
        mask = t <= 0.02
        t_display = t[mask] * 1000
        signal_display = signal[mask]

        print(f"显示数据: 时间点={len(t_display)}, 信号点={len(signal_display)}")

        # 更新信号线数据
        self.signal_line.set_data(t_display, signal_display)

        if len(signal_display) > 0:
            # 计算合适的Y轴范围
            signal_max = np.max(signal_display)
            signal_min = np.min(signal_display)
            margin = max(abs(signal_max), abs(signal_min)) * 0.1
            y_min = signal_min - margin
            y_max = signal_max + margin

            # 确保y轴范围合理
            if y_max - y_min < 0.01:
                y_min = -0.1
                y_max = 0.1

            self.signal_ax.set_ylim(y_min, y_max)

            # 设置X轴范围
            if len(t_display) > 0:
                self.signal_ax.set_xlim(t_display[0], t_display[-1])

        # 更新频谱图
        n = len(signal)
        if n > 0:
            # 计算FFT
            freqs = np.fft.rfftfreq(n, 1 / self.calculator.sample_rate)
            fft_values = np.abs(np.fft.rfft(signal))

            max_freq = 5000
            mask = freqs <= max_freq

            if len(freqs[mask]) > 0 and len(fft_values[mask]) > 0:
                # 更新频谱线数据
                self.spectrum_line.set_data(freqs[mask], fft_values[mask])

                # 计算合适的Y轴范围
                fft_max = np.max(fft_values[mask])
                y_max = fft_max * 1.1
                self.spectrum_ax.set_ylim(0, y_max)
                self.spectrum_ax.set_xlim(0, max_freq)

                # 标记LED频率峰值
                self.mark_led_frequencies(freqs[mask], fft_values[mask])

        # 局部重绘
        self.signal_canvas.draw_idle()
        self.spectrum_canvas.draw_idle()

    def mark_led_frequencies(self, freqs, fft_values):
        """标记LED频率在频谱图中的位置"""
        # 清除旧的标记
        for artist in self.spectrum_ax.collections + self.spectrum_ax.texts:
            if artist != self.spectrum_line:
                artist.remove()

        # 获取所有LED频率
        led_frequencies = [led.pwm_freq for led in self.calculator.leds]

        # 标记每个LED频率
        for freq in led_frequencies:
            if freq <= 5000:  # 只标记在显示范围内的频率
                # 找到最接近的频率点
                idx = np.argmin(np.abs(freqs - freq))
                if idx < len(fft_values):
                    amplitude = fft_values[idx]

                    # 在频谱上标记点
                    if amplitude > np.max(fft_values) * 0.1:  # 只标记显著的峰值
                        self.spectrum_ax.plot(freq, amplitude, 'ro', markersize=6, alpha=0.7)
                        self.spectrum_ax.text(freq, amplitude, f'{freq:.0f}Hz',
                                              ha='left', va='bottom', fontsize=8, alpha=0.8)

    def update_signal_info(self, individual_signals, amplitudes):
        """更新信号信息"""
        if not individual_signals or not amplitudes:
            return

        # 计算最近的LED
        min_distance = float('inf')
        nearest_led = None

        for led in self.calculator.leds:
            distance = np.sqrt((led.x - self.receiver.x) ** 2 +
                               (led.y - self.receiver.y) ** 2)
            if distance < min_distance:
                min_distance = distance
                nearest_led = led

        # 计算有效LED数量
        valid_leds = sum(1 for amp in amplitudes if amp > 0.01)

        # 计算信号统计
        if self.current_signal_data:
            t, signal = self.current_signal_data
            mask = t <= 0.02
            if len(signal[mask]) > 0:
                signal_mean = np.mean(signal[mask])
                signal_max = np.max(signal[mask])
                signal_min = np.min(signal[mask])
            else:
                signal_mean = signal_max = signal_min = 0
        else:
            signal_mean = signal_max = signal_min = 0

        # 构建信息文本
        info_text = f"=== 实时信号信息 ===\n\n"
        info_text += f"位置: ({self.receiver.x:.2f}, {self.receiver.y:.2f})m\n"
        info_text += f"高度: {self.receiver.z:.2f}m\n"
        info_text += f"有效LED: {valid_leds}/{len(self.calculator.leds)}\n"
        info_text += f"总LED: {len(self.calculator.leds)}\n\n"

        info_text += f"信号统计:\n"
        info_text += f"  平均值: {signal_mean:.4f}\n"
        info_text += f"  最大值: {signal_max:.4f}\n"
        info_text += f"  最小值: {signal_min:.4f}\n\n"

        info_text += f"最近LED:\n"
        info_text += f"  位置: ({nearest_led.x:.2f}, {nearest_led.y:.2f})m\n"
        info_text += f"  频率: {nearest_led.pwm_freq:.2f}Hz\n"
        info_text += f"  距离: {min_distance:.2f}m\n\n"

        # 信号最强的3个LED
        info_text += f"最强LED(前3):\n"
        led_amplitudes = [(i, sig['amplitude']) for i, sig in enumerate(individual_signals)]
        led_amplitudes.sort(key=lambda x: x[1], reverse=True)

        for idx, (led_idx, amplitude) in enumerate(led_amplitudes[:3]):
            led = self.calculator.leds[led_idx]
            distance = np.sqrt((led.x - self.receiver.x) ** 2 + (led.y - self.receiver.y) ** 2)
            info_text += f"  {idx + 1}. LED{led_idx} - {led.pwm_freq:.1f}Hz - "
            info_text += f"{distance:.2f}m - {amplitude:.4f}\n"

        self.info_text.setText(info_text)

    def update_status_bar(self):
        """更新状态栏"""
        # 更新位置
        self.position_label.setText(f"位置: ({self.receiver.x:.2f}, {self.receiver.y:.2f})m")

        # 更新记录状态
        if self.trajectory_recorder.is_recording:
            self.recording_label.setText("记录: 进行中 ●")
            self.recording_label.setStyleSheet("color: green; font-weight: bold;")
        else:
            self.recording_label.setText("记录: 停止")
            self.recording_label.setStyleSheet("color: red; font-weight: bold;")

        # 更新时间
        current_time = datetime.now().strftime("%H:%M:%S")
        self.time_label.setText(f"时间: {current_time}")

        # 更新轨迹信息
        if self.trajectory_recorder.current_trajectory:
            num_points = len(self.trajectory_recorder.current_trajectory)
            duration = 0
            if num_points > 0:
                duration = self.trajectory_recorder.current_trajectory[-1].timestamp
            self.traj_info_label.setText(f"记录点数: {num_points}")
            self.traj_time_label.setText(f"记录时长: {duration:.2f}s")

            # 计算轨迹长度
            if num_points > 1:
                length = 0
                for i in range(1, num_points):
                    p1 = self.trajectory_recorder.current_trajectory[i - 1]
                    p2 = self.trajectory_recorder.current_trajectory[i]
                    length += np.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2)
                self.traj_length_label.setText(f"轨迹长度: {length:.2f}m")

    def on_room_click(self, event):
        """房间图点击事件"""
        if event.inaxes != self.room_ax:
            return

        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return

        distance = np.sqrt((x - self.receiver.x) ** 2 + (y - self.receiver.y) ** 2)

        if distance < 1.0:  # 点击在接收器附近
            self.dragging = True
            self.drag_offset_x = x - self.receiver.x
            self.drag_offset_y = y - self.receiver.y
            self.status_bar.showMessage("拖拽中...")

    def on_room_motion(self, event):
        """房间图鼠标移动事件"""
        if not self.dragging or event.inaxes != self.room_ax:
            return

        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return

        # 计算新的接收器位置
        new_x = x - self.drag_offset_x
        new_y = y - self.drag_offset_y

        # 限制在房间内
        new_x = max(0.1, min(self.calculator.room_size - 0.1, new_x))
        new_y = max(0.1, min(self.calculator.room_size - 0.1, new_y))

        # 更新接收器位置
        self.receiver.x = new_x
        self.receiver.y = new_y

        # 更新接收器位置显示
        self.receiver_dot.set_data([new_x], [new_y])
        self.room_canvas.draw_idle()

    def on_room_release(self, event):
        """房间图鼠标释放事件"""
        if self.dragging:
            self.dragging = False
            self.status_bar.showMessage("就绪")

    def toggle_recording(self):
        """切换记录状态"""
        if self.record_btn.isChecked():
            if self.settings['auto_clear']:
                self.trajectory_recorder.clear()
            self.trajectory_recorder.start_recording()
            self.record_btn.setText("■ 停止记录")
        else:
            self.trajectory_recorder.stop_recording()
            self.record_btn.setText("● 开始记录")

        self.update_status_bar()

    def clear_trajectory(self):
        """清除轨迹"""
        self.trajectory_recorder.clear()
        self.trajectory_line.set_data([], [])
        self.room_canvas.draw_idle()
        self.update_status_bar()

    def export_trajectory(self):
        """导出轨迹"""
        if not self.trajectory_recorder.current_trajectory:
            QMessageBox.warning(self, "警告", "没有可导出的轨迹数据！")
            return

        # 选择保存位置
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"trajectory_{timestamp}.csv"

        filename, _ = QFileDialog.getSaveFileName(
            self, "保存轨迹数据", default_name, "CSV文件 (*.csv);;所有文件 (*.*)"
        )

        if filename:
            detailed = self.export_detailed_radio.isChecked()
            if self.trajectory_recorder.save_to_csv(filename, detailed):
                QMessageBox.information(self, "成功", f"轨迹数据已保存到: {filename}")
            else:
                QMessageBox.critical(self, "错误", "保存轨迹数据失败！")

    def export_trajectory_plot(self):
        """导出轨迹图"""
        if not self.trajectory_recorder.current_trajectory:
            QMessageBox.warning(self, "警告", "没有轨迹数据可导出！")
            return

        # 选择保存位置
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"trajectory_plot_{timestamp}.png"

        filename, _ = QFileDialog.getSaveFileName(
            self, "保存轨迹图", default_name,
            "PNG图片 (*.png);;JPEG图片 (*.jpg);;PDF文件 (*.pdf)"
        )

        if filename:
            # 创建轨迹图
            fig, ax = plt.subplots(figsize=(10, 8))

            # 绘制房间
            ax.set_xlim(0, self.calculator.room_size)
            ax.set_ylim(0, self.calculator.room_size)
            ax.set_xlabel('X坐标 (米)')
            ax.set_ylabel('Y坐标 (米)')
            ax.set_title('接收器运动轨迹')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

            # 绘制房间边界
            room_rect = Rectangle((0, 0), self.calculator.room_size, self.calculator.room_size,
                                  linewidth=2, edgecolor='black', facecolor='none')
            ax.add_patch(room_rect)

            # 绘制LED
            led_x = [led.x for led in self.calculator.leds]
            led_y = [led.y for led in self.calculator.leds]
            ax.scatter(led_x, led_y, s=50, c='blue', alpha=0.6, edgecolors='black')

            # 绘制轨迹
            traj_x, traj_y = self.trajectory_recorder.get_xy_coords()
            ax.plot(traj_x, traj_y, 'r-', linewidth=2, alpha=0.6, label='轨迹')

            # 添加起点和终点
            if traj_x and traj_y:
                ax.plot(traj_x[0], traj_y[0], 'go', markersize=10, label='起点')
                ax.plot(traj_x[-1], traj_y[-1], 'ro', markersize=10, label='终点')

            ax.legend()

            # 保存图片
            fig.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close(fig)

            QMessageBox.information(self, "成功", f"轨迹图已保存到: {filename}")

    def open_settings(self):
        """打开参数设置对话框"""
        dialog = SettingsDialog(self)
        dialog.set_settings(self.settings)

        if dialog.exec_() == QDialog.Accepted:
            new_settings = dialog.get_settings()

            # 更新设置
            self.settings.update(new_settings)

            # 更新轨迹记录器
            self.trajectory_recorder.max_points = self.settings['max_points']
            self.trajectory_recorder.record_interval = self.settings['record_interval']

            # 更新轨迹显示
            self.trajectory_line.set_color(self.settings['trajectory_color'])
            self.trajectory_line.set_linewidth(self.settings['trajectory_width'])

            # 更新接收器高度
            self.receiver.z = self.settings['receiver_height']

            # 清除缓存
            self.signal_cache.clear()

            #写入配置
            if os.path.exists('./config.json'):
                with open('./config.json', 'w', encoding='utf-8') as f:
                    json.dump(self.settings, f, ensure_ascii=False, indent=4)

            QMessageBox.information(self, "提示", "参数已更新，需要重新启动应用以完全生效")

    def reset_view(self):
        """重置视图"""
        self.set_receiver_position(8.0, 8.0)
        self.clear_trajectory()

        # 重置缓存
        self.signal_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

        # 更新缓存信息
        self.cache_label.setText("缓存命中: 0/0 (0%)")

        # 请求重新计算
        self.calculator_worker.request_calculation()

    def set_receiver_position(self, x, y):
        """设置接收器位置"""
        self.receiver.x = x
        self.receiver.y = y

        # 更新接收器位置显示
        if hasattr(self, 'receiver_dot'):
            self.receiver_dot.set_data([x], [y])
            self.room_canvas.draw_idle()

    def show_about(self):
        """显示关于对话框"""
        about_text = """
        <h2>LED室内定位系统仿真软件</h2>
        <p><b>版本:</b> 1.0.0</p>
        <p><b>功能说明:</b></p>
        <ul>
            <li>实时仿真LED室内定位系统信号</li>
            <li>支持拖拽接收器实时计算信号</li>
            <li>实时显示方波信号和频谱</li>
            <li>轨迹记录和导出功能</li>
            <li>参数可调，支持实时更新</li>
        </ul>
        <p><b>使用方法:</b></p>
        <ol>
            <li>拖拽红色小球移动接收器位置</li>
            <li>在"轨迹控制"标签页启动记录</li>
            <li>移动接收器形成运动轨迹</li>
            <li>导出轨迹数据和轨迹图</li>
        </ol>
        <p>© 2024 LED室内定位系统仿真软件</p>
        """

        QMessageBox.about(self, "关于", about_text)

    def closeEvent(self, event):
        """关闭事件"""
        # 停止所有定时器
        if hasattr(self, 'status_timer'):
            self.status_timer.stop()
        if hasattr(self, 'calc_request_timer'):
            self.calc_request_timer.stop()

        # 停止计算线程
        if hasattr(self, 'calculator_worker'):
            self.calculator_worker.stop()

        event.accept()


# 运行应用
if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # 设置字体
    font = app.font()
    font.setPointSize(9)
    app.setFont(font)

    window = LEDRoomVisualizer()
    window.show()

    sys.exit(app.exec_())