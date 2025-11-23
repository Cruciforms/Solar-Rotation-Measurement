import os
import numpy as np
import pandas as pd
import sunpy.map
import astropy.units as u
from skimage import measure, morphology

# === 导入主程序的函数 ===
from measure_rotation import process_all_files, track_and_calculate

def load_and_detect_with_debug(filepath):
    """带详细调试信息的检测函数"""
    
    print(f"\n[DEBUG] {'='*60}")
    print(f"[DEBUG] 正在处理: {os.path.basename(filepath)}")
    
    smap = sunpy.map.Map(filepath)
    data = smap.data
    
    print(f"[DEBUG] 数据维度: {data.shape}, 观测时间: {smap.date.iso}")
    print(f"[DEBUG] 太阳半径: {smap.rsun_obs.value:.2f} arcsec")
    
    if np.any(np.isnan(data)):
        data = np.nan_to_num(data, nan=np.nanmean(data))
    
    mean_val = np.mean(data)
    std_val = np.std(data)
    threshold = mean_val - 3.5 * std_val  # Debug模式使用较宽松阈值
    
    print(f"[DEBUG] 亮度均值={mean_val:.2f}, 阈值={threshold:.2f} (均值 - 3.5σ)")
    
    # 二值化与边缘遮罩
    binary_mask = data < threshold
    h, w = data.shape
    y, x = np.ogrid[:h, :w]
    cx, cy = smap.reference_pixel.x.value, smap.reference_pixel.y.value
    radius_pix = smap.rsun_obs.value / smap.scale.axis1.value
    dist_map = np.sqrt((x - cx)**2 + (y - cy)**2)
    binary_mask[dist_map > radius_pix * 0.96] = False
    
    # 形态学处理
    binary_mask = morphology.remove_small_objects(binary_mask, min_size=15)
    binary_mask = morphology.opening(binary_mask, morphology.disk(2))
    
    labels = measure.label(binary_mask)
    props = measure.regionprops(labels, intensity_image=data)
    
    print(f"[DEBUG] 检测到候选区域: {len(props)} 个")
    
    sunspots = []
    for i, prop in enumerate(props):
        if prop.area < 15:
            continue
        
        y_pix, x_pix = prop.centroid
        coord = smap.pixel_to_world(x_pix * u.pix, y_pix * u.pix)
        coord_stony = coord.transform_to('heliographic_stonyhurst')
        
        lat_deg = coord_stony.lat.value
        lon_deg = coord_stony.lon.value
        
        if np.isnan(lat_deg) or abs(lat_deg) < 1.0:
            continue
        
        # 仅显示前3个黑子详情
        if i < 3:
            print(f"[DEBUG]   黑子#{i:02d}: 面积={prop.area:3.0f}, lat={lat_deg:6.2f}°, lon={lon_deg:6.2f}°")
        
        sunspots.append({
            'file': os.path.basename(filepath),
            'time_obj': smap.date,
            'timestamp': smap.date.to_datetime().timestamp() / 86400.0,
            'label_id': prop.label,
            'area': prop.area,
            'latitude': lat_deg,
            'longitude': lon_deg,
            'intensity': prop.min_intensity
        })
    
    print(f"[DEBUG] ✓ 识别到 {len(sunspots)} 个有效黑子")
    return sunspots

if __name__ == "__main__":
    print("🔧 启动 Debug 分析模式...")
    
    # 使用主程序的 process_all_files，但传入我们的 debug 检测函数
    df_spots = process_all_files(detector_func=load_and_detect_with_debug)
    
    if not df_spots.empty:
        print(f"\n[DEBUG] 总共提取黑子: {len(df_spots)} 个")
        print(f"[DEBUG] 纬度分布: 均值={df_spots['latitude'].mean():.2f}°, "
              f"标准差={df_spots['latitude'].std():.2f}°")
        
        if df_spots['latitude'].std() < 5:
            print("[DEBUG] ⚠️ 警告: 纬度标准差过小，可能识别有问题")
        
        # 复用主程序的追踪逻辑
        df_vel = track_and_calculate(df_spots)
        
        if not df_vel.empty:
            df_clean = df_vel[(df_vel['omega'] > 10) & (df_vel['omega'] < 18)]
            print(f"[DEBUG] 清洗后剩余数据点: {len(df_clean)} 个")
            print("✅ Debug 模式运行完成（不生成图片）")
    else:
        print("❌ 未检测到任何黑子")