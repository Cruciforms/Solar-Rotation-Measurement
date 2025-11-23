# 太阳较差自转测量项目

使用 SDO/HMI 连续谱数据测量太阳黑子的较差自转。

## 文件说明

- `measure_rotation.py` - 主程序，执行完整分析流程
- `debug_analysis.py` - Debug模式，详细输出每个步骤信息
- `visualize_steps.py` - 可视化模式，逐步显示处理图像
- `simple_viewer.py` - 快速查看FITS文件内容

## 使用方法

1. 安装依赖：
   ```bash
   pip install -r requirements.txt