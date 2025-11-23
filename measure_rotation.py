import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit
from skimage import measure, morphology

# === 新增库 ===
import sunpy.map
import astropy.units as u
from astropy.coordinates import SkyCoord

# ================= 配置区域（已改为相对路径） =================
# 获取当前脚本所在目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")          # 数据文件夹
RESULTS_DIR = os.path.join(BASE_DIR, "results")    # 结果文件夹

# 自动创建结果文件夹
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

FILE_PATTERN = "hmi.ic_nolimbdark*.fits"
# ==========================================================

def load_and_detect_sunspots_sunpy(filepath):
    """使用 SunPy 读取文件并进行精确的坐标转换"""
    # 1. 使用 SunPy 加载数据
    smap = sunpy.map.Map(filepath)
    data = smap.data
    
    # 2. 图像预处理与黑子识别
    if np.any(np.isnan(data)):
        data = np.nan_to_num(data, nan=np.nanmean(data))
    
    mean_val = np.mean(data)
    std_val = np.std(data)
    threshold = mean_val - 4.0 * std_val
    
    binary_mask = data < threshold
    
    # 移除边缘噪声
    h, w = data.shape
    y, x = np.ogrid[:h, :w]
    cx, cy = smap.reference_pixel.x.value, smap.reference_pixel.y.value
    radius_pix = smap.rsun_obs.value / smap.scale.axis1.value
    dist_map = np.sqrt((x - cx)**2 + (y - cy)**2)
    binary_mask[dist_map > radius_pix * 0.96] = False
    
    # 形态学去噪
    binary_mask = morphology.remove_small_objects(binary_mask, min_size=50)
    binary_mask = morphology.opening(binary_mask, morphology.disk(2))
    
    labels = measure.label(binary_mask)
    props = measure.regionprops(labels, intensity_image=data)
    
    sunspots = []
    for prop in props:
        if prop.area < 15:
            continue
            
        y_pix, x_pix = prop.centroid
        coord = smap.pixel_to_world(x_pix * u.pix, y_pix * u.pix)
        coord_stony = coord.transform_to('heliographic_stonyhurst')
        
        lat_deg = coord_stony.lat.value
        lon_deg = coord_stony.lon.value
        
        if np.isnan(lat_deg) or np.isnan(lon_deg):
            continue
        if abs(lat_deg) < 1.0:
            continue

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
            
    return sunspots

def process_all_files(detector_func=None):
    """
    处理所有文件
    - detector_func: 可选，传入自定义检测函数（用于debug/visualize）
    """
    if detector_func is None:
        detector_func = load_and_detect_sunspots_sunpy
    
    files = sorted(glob.glob(os.path.join(DATA_DIR, FILE_PATTERN)))
    if not files:
        print(f"错误：在 {DATA_DIR} 未找到文件，请检查路径")
        return pd.DataFrame()
        
    all_spots = []
    print(f"开始处理 {len(files)} 个文件...")
    
    for f in files:
        try:
            spots = detector_func(f)
            all_spots.extend(spots)
        except Exception as e:
            print(f"处理文件出错 {f}: {e}")
            
    return pd.DataFrame(all_spots)

def track_and_calculate(df):
    """追踪黑子并计算角速度"""
    if df.empty:
        return pd.DataFrame()
    
    df = df.sort_values('timestamp')
    velocities = []
    timestamps = sorted(df['timestamp'].unique())
    
    print(f"开始追踪黑子，共 {len(timestamps)} 个时刻...")

    for i in range(len(timestamps) - 1):
        t_current = timestamps[i]
        t_next = timestamps[i+1]
        dt = t_next - t_current
        
        if dt > 2.0: continue
        
        current_spots = df[df['timestamp'] == t_current]
        next_spots = df[df['timestamp'] == t_next]
        
        for _, spot1 in current_spots.iterrows():
            best_match = None
            min_dist = 999
            
            for _, spot2 in next_spots.iterrows():
                d_lat = abs(spot1['latitude'] - spot2['latitude'])
                d_lon = spot2['longitude'] - spot1['longitude']
                expected_shift = 13.2 * dt
                
                if d_lat < 2.0 and abs(d_lon - expected_shift) < 4.0:
                    dist = d_lat + abs(d_lon - expected_shift)
                    if dist < min_dist:
                        min_dist = dist
                        best_match = spot2
            
            if best_match is not None:
                d_lon = best_match['longitude'] - spot1['longitude']
                omega_synodic = d_lon / dt
                omega_sidereal = omega_synodic + 0.9856
                
                velocities.append({
                    'lat_avg': (spot1['latitude'] + best_match['latitude']) / 2,
                    'omega': omega_sidereal,
                    'dt': dt
                })
                
    return pd.DataFrame(velocities)

def diff_rot_model(lat, A, B):
    """较差自转模型"""
    return A + B * (np.sin(np.deg2rad(lat))**2)

# ================= 执行主程序 =================
if __name__ == "__main__":
    df_spots = process_all_files()
    
    if not df_spots.empty:
        print("\n=== 黑子纬度分布统计 ===")
        print(df_spots['latitude'].describe())
        
        df_vel = track_and_calculate(df_spots)
        
        if not df_vel.empty:
            df_clean = df_vel[(df_vel['omega'] > 10) & (df_vel['omega'] < 18)]
            
            plt.figure(figsize=(10, 6))
            plt.scatter(df_clean['lat_avg'], df_clean['omega'], alpha=0.5, s=10, label='Measurements')
            
            df_fit = df_clean[abs(df_clean['lat_avg']) < 40]
            
            if len(df_fit) > 10:
                try:
                    popt, pcov = curve_fit(diff_rot_model, df_fit['lat_avg'], df_fit['omega'], p0=[14.5, -2.8])
                    print(f"\n=== 拟合结果 ===")
                    print(f"赤道角速度 A = {popt[0]:.4f} deg/day")
                    print(f"较差系数 B   = {popt[1]:.4f} deg/day")
                    
                    lat_range = np.linspace(-45, 45, 100)
                    plt.plot(lat_range, diff_rot_model(lat_range, *popt), 'r-', lw=2,
                            label=rf'Fit: $\omega = {popt[0]:.2f} {popt[1]:.2f} \sin^2\phi$')
                except:
                    print("拟合失败")
            
            plt.xlabel('Heliographic Latitude (deg)')
            plt.ylabel('Sidereal Angular Velocity (deg/day)')
            plt.title('Solar Differential Rotation')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.ylim(11, 17)
            
            # 保存结果到 results 文件夹
            output_img = os.path.join(RESULTS_DIR, 'solar_rotation_final.png')
            plt.savefig(output_img)
            print(f"图片已保存: {output_img}")
            
            output_csv = os.path.join(RESULTS_DIR, "rotation_data.csv")
            df_clean.to_csv(output_csv, index=False)
        else:
            print("追踪后没有得到有效的速度数据。")
    else:
        print("未检测到任何黑子。")