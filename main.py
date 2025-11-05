import os
import glob
import pydicom
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from scipy import stats

def load_dicom_volume(directory_path):
    dicom_files = glob.glob(os.path.join(directory_path, '*.dcm'))
    if not dicom_files:
        dicom_files = [os.path.join(directory_path, f) for f in os.listdir(directory_path) if os.path.isfile(os.path.join(directory_path, f))]

    slices = []
    for f in dicom_files:
        try:
            dcm = pydicom.dcmread(f)
            if hasattr(dcm, 'pixel_array'):
                slices.append(dcm)
        except pydicom.errors.InvalidDicomError:
            print(f"  警告: {f} は有効な DICOM ファイルではないため，スキップします．")
            continue

    if not slices:
        print(f"  エラー: {directory_path} 内に有効な DICOM ファイルが見つかりませんでした．")
        return np.array([])

    slices.sort(key=lambda x: int(x.InstanceNumber))
    volume = np.stack([s.pixel_array for s in slices])
    return volume.astype(np.int16)

def perform_statistical_analysis(filename):
    print("=" * 50)
    print("統計検定を実行します．")
    print("=" * 50)

    alpha = 0.05
    print(f"有意水準 (α): {alpha*100}%")

    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print(f"エラー: {filename} が見つかりません．")
        return

    # --- 1. スライスごとの結果に対する検定 (フリードマン検定) ---
    print("\n--- 1. スライスごとの評価値の比較 (10 手法間) ---")
    df_slice = df[df['Type'] == 'Slice']
    if len(df_slice['Target'].unique()) < 2:
        print("比較対象が 2 群未満のため，スライスごとの検定はスキップします．")
    else:
        psnr_groups = [group['PSNR'].values for name, group in df_slice.groupby('Target')]
        friedman_stat_psnr, friedman_p_psnr = stats.friedmanchisquare(*psnr_groups)
        print("\n[PSNR]")
        print(f"  p-value: {friedman_p_psnr:.4f}")
        if friedman_p_psnr < alpha:
            print("  結論: 統計的に有意な差があります．")
        else:
            print("  結論: 統計的に有意な差があるとは言えません．")

        # SSIM の検定
        ssim_groups = [group['SSIM'].values for name, group in df_slice.groupby('Target')]
        friedman_stat_ssim, friedman_p_ssim = stats.friedmanchisquare(*ssim_groups)
        print("\n[SSIM]")
        print(f"  p-value: {friedman_p_ssim:.4f}")
        if friedman_p_ssim < alpha:
            print("  結論: 統計的に有意な差があります．")
        else:
            print("  結論: 統計的に有意な差があるとは言えません．")

    # --- 2. ボリューム全体の結果に対する検定 (クラスカル・ウォリス検定) ---
    print("\n--- 2. ボリューム全体の評価値の比較 (10手法間) ---")
    df_volume = df[df['Type'] == 'Volume (Direct)']
    if len(df_volume['Target'].unique()) < 2:
        print("比較対象が 2 群未満のため，ボリュームごとの検定はスキップします．")
    else:
        psnr_groups_vol = [group['PSNR'].values for name, group in sorted(df_volume.groupby('Target'))]
        kw_stat_psnr, kw_p_psnr = stats.kruskal(*psnr_groups_vol)
        print("\n[PSNR]")
        print(f"  p-value: {kw_p_psnr:.4f}")
        if kw_p_psnr < alpha:
            print("  結論: 統計的に有意な差があります．")
        else:
            print("  結論: 統計的に有意な差があるとは言えません．")

        # SSIM の検定
        ssim_groups_vol = [group['SSIM'].values for name, group in sorted(df_volume.groupby('Target'))]
        kw_stat_ssim, kw_p_ssim = stats.kruskal(*ssim_groups_vol)
        print("\n[SSIM]")
        print(f"  p-value: {kw_p_ssim:.4f}")
        if kw_p_ssim < alpha:
            print("  結論: 統計的に有意な差があります．")
        else:
            print("  結論: 統計的に有意な差があるとは言えません．")
            
    print("\n" + "=" * 50)


def main():
    ref_dir = './reference'
    
    all_paths = glob.glob('./[0-9]*')
    target_dirs = [d for d in all_paths if os.path.isdir(d)]
    target_dirs.sort(key=lambda x: int(os.path.basename(x)))

    if not os.path.exists(ref_dir):
        print(f"エラー: 参照ディレクトリ '{ref_dir}' が見つかりません．")
        return
    if not target_dirs:
        print("エラー: 評価対象ディレクトリ (./1, ./2, ...) が見つかりません．")
        return

    print(f"参照ボリュームを読み込んでいます: {ref_dir}")
    ref_volume = load_dicom_volume(ref_dir)
    
    if ref_volume.size == 0:
        return

    data_range = ref_volume.max() - ref_volume.min()
    print("-" * 50)

    results_list = []
    for target_dir in target_dirs:
        print(f"評価対象ボリュームを処理中: {target_dir}")
        target_volume = load_dicom_volume(target_dir)

        if target_volume.size == 0:
            print(f"  警告: {target_dir} から有効な DICOM を読み込めなかったため，スキップします．")
            continue

        if ref_volume.shape != target_volume.shape:
            print(f"  警告: {target_dir} の形状が参照と異なります．スキップします．")
            continue

        for i in range(ref_volume.shape[0]):
            ref_slice = ref_volume[i, :, :]
            target_slice = target_volume[i, :, :]
            psnr_val = psnr(ref_slice, target_slice, data_range=data_range)
            ssim_val = ssim(ref_slice, target_slice, data_range=data_range)
            results_list.append({'Target': int(os.path.basename(target_dir)), 'Type': 'Slice', 'Index': i, 'PSNR': psnr_val, 'SSIM': ssim_val})

        try:
            vol_psnr = psnr(ref_volume, target_volume, data_range=data_range)
            vol_ssim = ssim(ref_volume, target_volume, data_range=data_range)
            print(f"  - 全体 PSNR: {vol_psnr:.4f}, 全体 SSIM: {vol_ssim:.4f}")
            results_list.append({'Target': int(os.path.basename(target_dir)), 'Type': 'Volume (Direct)', 'Index': '-', 'PSNR': vol_psnr, 'SSIM': vol_ssim})
        except ValueError as e:
            print(f"  エラー: ボリューム全体の評価中にエラー: {e}")
        print("-" * 50)

    output_filename = 'evaluation_results.csv'
    if results_list:
        df = pd.DataFrame(results_list)
        df.to_csv(output_filename, index=False)
        print(f"すべての評価結果を '{output_filename}' に保存しました．")

        perform_statistical_analysis(output_filename)

if __name__ == '__main__':
    main()