import os
import numpy as np
import matplotlib.pyplot as plt
import sunpy.map
import astropy.units as u
from skimage import measure, morphology

# === 导入主程序 ===
from measure_rotation import process_all_files

def load_and_detect_with_viz(filepath):
    """带实时可视化的检测函数"""
    
    smap = sunpy.map.Map(filepath)
    data = smap.data
    
    if np.any(np.isnan(data)):
        data = np.nan_to_num(data, nan=np.nanmean(data))
    
    mean_val = np.mean(data)
    std_val = np.std(data)
    threshold = mean_val - 4.5 * std_val
    
    # 二值化与遮罩
    binary_mask = data < threshold
    h, w = data.shape
    y, x = np.ogrid[:h, :w]
    cx, cy = smap.reference_pixel.x.value, smap.reference_pixel.y.value
    radius_pix = smap.rsun_obs.value / smap.scale.axis1.value
    dist_map = np.sqrt((x - cx)**2 + (y - cy)**2)
    binary_mask[dist_map > radius_pix * 0.96] = False
    
    # 形态学处理
    binary_mask = morphology.remove_small_objects(binary_mask, min_size=50)
    binary_mask = morphology.opening(binary_mask, morphology.disk(2))
    
    labels = measure.label(binary_mask)
    n_spots = labels.max()
    
    # ========== 实时可视化 ==========
    if n_spots > 0:
        fig, axes = plt.subplots(1, 3, figsize=(13, 5))
        
        axes[0].imshow(data, cmap='gray', vmin=mean_val-5*std_val, 
                       vmax=mean_val+2*std_val, origin='lower')
        axes[0].set_title(f'原始图像\n{os.path.basename(filepath)}')
        axes[0].axis('off')
        
        axes[1].imshow(binary_mask, cmap='gray', origin='lower')
        axes[1].set_title(f'二值掩膜\n阈值={threshold:.2f}')
        axes[1].axis('off')
        
        axes[2].imshow(labels, cmap='nipy_spectral', origin='lower')
        axes[2].set_title(f'检测到 {n_spots} 个黑子')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # 阻塞等待用户
        input("👉 按 Enter 键继续处理下一个文件...")
    # ===================================
    
    # 返回空列表避免影响主流程（可视化模式只看图不计算）
    return []

if __name__ == "__main__":
    print("📊 启动可视化模式...（将逐个显示处理步骤）")
    print("⚠️  注意：此模式只展示图像，不生成最终结果\n")
    
    process_all_files(detector_func=load_and_detect_with_viz)