# LED 室内定位系统仿真软件 (LED Indoor Positioning System Simulation)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyQt](https://img.shields.io/badge/PyQt-6.0%2B-green)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.5%2B-orange)
![License](https://img.shields.io/badge/License-Copyright_XiaoYun-red)

**版本**: v1.1.0  
**作者**: 小云 (XiaoYun)  
**GitHub**: [https://github.com/xy200303](https://github.com/xy200303)

## 📖 项目简介

本软件是一个基于 Python 和 PyQt6 开发的高性能可视化仿真平台，专为 **可见光通信 (VLC) 室内定位系统** 设计。

软件模拟了室内 LED 阵列的信号发射、空间传播以及接收器的信号接收过程。通过直观的图形界面，用户可以实时观察时域波形、频谱特性，并记录接收器的运动轨迹。它集成了物理模型计算与交互式数据分析，既适用于教学演示，也适用于科研算法的初步验证。



## ✨ 核心功能

*   **交互式场景仿真**:
    *   提供室内 2D 平面视图，可视化 LED 阵列布局。
    *   支持**鼠标拖拽**接收器，实时模拟接收器在房间内的移动。
    *   热力图风格显示 LED 频率分布。
*   **实时信号分析**:
    *   **时域波形**: 实时显示接收到的叠加 PWM 信号。
    *   **频域分析 (FFT)**: 实时频谱图，清晰展示各 LED 信标的频率分量及其幅度。
    *   **智能缓存**: 采用坐标哈希缓存机制，大幅降低重复计算时的 CPU 占用。
*   **轨迹记录与导出**:
    *   支持手动开启/停止轨迹录制。
    *   自动处理采样间隔与缓冲区管理。
    *   **数据导出**: 支持导出为 CSV 文件（包含坐标、时间戳、甚至原始信号数据）以及轨迹图片。
*   **高度可配置**:
    *   支持动态调整 LED 间距、高度、接收器高度。
    *   可自定义采样率、信号时长、占空比等物理参数。
    *   如果物理计算核心 (`PWMSignalCalculator.py`) 缺失，系统会自动切换至**模拟演示模式**，保证程序不崩溃。
*   **高性能架构**:
    *   采用 **多线程 (QThread)** 将繁重的数学计算与 UI 渲染分离，界面流畅不卡顿。
    *   适配高分屏 (High DPI)。

## 🛠️ 安装与运行

### 1. 环境要求

请确保您的系统已安装 Python 3.8 或更高版本。

### 2. 安装依赖库

在项目根目录下，运行以下命令安装所需的第三方库：

```bash
pip install PyQt6 matplotlib numpy pandas
python AppMian6.py
