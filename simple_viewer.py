import os
import glob
from astropy.io import fits
import matplotlib.pyplot as plt

# 相对路径设置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# 自动寻找第一个 fits 文件
files = glob.glob(os.path.join(DATA_DIR, "*.fits"))
if not files:
    print(f"❌ 错误：在 {DATA_DIR} 下未找到 .fits 文件")
    print("请确保已将数据文件放入 data/ 文件夹")
    exit()

filename = files[0]
print(f"📂 正在读取: {os.path.basename(filename)}")

with fits.open(filename) as hdul:
    data = hdul[1].data 

plt.figure(figsize=(10, 8))
plt.imshow(data, cmap='gray', origin='lower')
plt.colorbar(label='Counts')
plt.title(f'FITS Image: {os.path.basename(filename)}')
plt.xlabel('X pixel')
plt.ylabel('Y pixel')
plt.show()