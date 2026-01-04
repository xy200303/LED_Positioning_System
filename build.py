# -*- coding: utf-8 -*-
"""
LED室内定位系统仿真软件 Nuitka 打包脚本
--------------------------------------------------
说明:
    使用 Nuitka 将 Python 代码编译为 C++ 并生成可执行文件。
    相比 PyInstaller，Nuitka 生成的程序启动更快，且代码受保护。

依赖:
    pip install nuitka
    系统需安装 C 编译器 (推荐安装 Visual Studio 2022 Community 勾选 C++桌面开发，
    或者安装 MinGW64)

作者: 小云
日期: 2026-01-04
"""

import os
import sys
import shutil
import subprocess
from datetime import datetime

# ================= 配置区域 =================
# 主入口文件
MAIN_SCRIPT = "AppMain6.py"

# 输出程序名称 (不带.exe后缀)
APP_NAME = "LED_Positioning_System_v1.1"

# 图标文件 (若没有则留空)
ICON_FILE = "icon.ico"

# 版本号
VERSION = "1.0.0"

# 需要额外复制到输出目录的资源文件 (如配置文件)
# 注意：导入的 .py 模块 (如 PWMSignalCalculator) 会被自动编译，不需要在此处列出
EXTRA_FILES = [
    "config.json",
]


# ===========================================

def run_nuitka_build():
    start_time = datetime.now()
    print("=" * 60)
    print(f"Nuitka 编译开始: {APP_NAME}")
    print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # 1. 检查环境
    if not os.path.exists(MAIN_SCRIPT):
        print(f"[Error] 找不到主程序文件: {MAIN_SCRIPT}")
        return

    # 清理之前的构建目录 (输出目录通常是 main.dist 或 main.build)
    output_dist = f"{APP_NAME}.dist"
    output_build = f"{APP_NAME}.build"
    for d in [output_dist, output_build]:
        if os.path.exists(d):
            try:
                shutil.rmtree(d)
                print(f"[Clean] 已清理旧目录: {d}")
            except Exception as e:
                print(f"[Warning] 清理失败 {d}: {e}")

    # 2. 构造 Nuitka 命令
    # Nuitka 拥有专门针对 PyQt6 和 Matplotlib 的插件，必须开启
    cmd = [
        sys.executable, "-m", "nuitka",
        # === 核心模式 ===
        "--standalone",  # 独立模式 (包含所有依赖，生成文件夹)
        # "--onefile",               # 单文件模式 (启动稍慢，解压到临时目录，根据需要开启)

        # === 插件配置 (关键) ===
        "--enable-plugin=pyqt6",  # 启用 PyQt6 插件 (自动处理 DLL 和 Qt 插件)
        "--enable-plugin=numpy",  # 启用 Numpy (Matplotlib 依赖)
        "--enable-plugin=matplotlib",  # 启用 Matplotlib (自动处理 mpl-data)

        # === 编译选项 ===
        "--show-progress",  # 显示进度条
        "--show-memory",  # 显示内存占用
        f"--output-filename={APP_NAME}.exe",  # 输出文件名

        # === 界面与隐藏 ===
        "--windows-disable-console",  # 禁用控制台窗口 (GUI 程序专用)

        # === 包含模块 (显式指定后端，防止 Matplotlib 报错) ===
        "--include-module=matplotlib.backends.backend_qtagg",

        # === 版本与版权信息 ===
        f"--file-version={VERSION}",
        f"--product-version={VERSION}",
        f"--company-name=XiaoYun",
        f"--product-name=LED Indoor Positioning System",
        f"--file-description=LED Indoor Positioning Simulation Software",
        f"--copyright=Copyright (C) 2024-2026 XiaoYun. GitHub: https://github.com/xy200303",

        # === 主程序 ===
        MAIN_SCRIPT
    ]

    # 添加图标
    if os.path.exists(ICON_FILE):
        cmd.insert(4, f"--windows-icon-from-ico={ICON_FILE}")
    else:
        print("[Info] 未找到图标文件，使用默认图标。")

    # 3. 执行编译
    print("\n[Build] 正在执行 Nuitka 编译 (首次编译可能需要几分钟，请耐心等待)...\n")
    print("Command: " + " ".join(cmd))
    print("-" * 20)

    try:
        # 调用命令行执行
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        print(f"\n[Error] Nuitka 编译失败，错误码: {e.returncode}")
        return
    except FileNotFoundError:
        print("\n[Error] 未找到 Nuitka。请运行: pip install nuitka")
        return

    # 4. 后处理：拷贝额外资源文件
    print("\n[Post-Build] 处理资源文件...")

    # Nuitka standalone 模式的输出目录通常是 main.dist (根据脚本名变化)
    # 如果指定了 --output-filename，目录名通常是 filename.dist
    dist_dir = f"{APP_NAME}.dist"

    if os.path.exists(dist_dir):
        for filename in EXTRA_FILES:
            if os.path.exists(filename):
                try:
                    shutil.copy2(filename, dist_dir)
                    print(f"  [Copy] {filename} -> {dist_dir}")
                except Exception as e:
                    print(f"  [Warning] 拷贝 {filename} 失败: {e}")
    else:
        print(f"[Warning] 未找到输出目录 {dist_dir}，可能是编译参数差异导致。")

    end_time = datetime.now()
    duration = end_time - start_time

    print("\n" + "=" * 60)
    print(f"编译完成!")
    print(f"输出目录: {os.path.abspath(dist_dir)}")
    print(f"总耗时: {duration}")
    print("=" * 60)


if __name__ == "__main__":
    # 检查是否安装了 Nuitka
    try:
        import nuitka
    except ImportError:
        print("错误: 未检测到 Nuitka。")
        print("请先安装: pip install nuitka")
        print("并确保系统安装了 C 编译器 (如 Visual Studio 或 MinGW64)")
        sys.exit(1)

    run_nuitka_build()
