import os
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import warnings
import argparse
warnings.filterwarnings('ignore')

import librosa
import torchaudio
from torchaudio import transforms as T
import scipy.signal as signal
from scipy.ndimage import median_filter
from scipy.signal import medfilt

# 旋律提取模組
def smooth_pitch_sequence(pitch_sequence, kernel_size=5):
    if len(pitch_sequence) == 0:
        return pitch_sequence
    
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    smoothed = medfilt(pitch_sequence.astype(float), kernel_size=kernel_size)
    return smoothed.astype(int)

# 提取音符起始點 (onset) 用於節奏分析
def extract_onset_times(audio_path, sr=44100, hop_length=256):
    try:
        y, _ = librosa.load(audio_path, sr=sr, mono=True)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
        
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_length,
            backtrack=True
        )
        return onset_frames, onset_env
    except:
        return np.array([]), np.array([])

# 提取全面的旋律特徵
def extract_melody_features(audio_path,
                           sr=44100,
                           cutoff=261.2, 
                           win_length=2048,
                           hop_length=256,
                           use_cqt=True):
    
    audio, in_sr = torchaudio.load(audio_path)
    audio_mono = audio.mean(dim=0)

    if in_sr != sr:
        resample_tf = T.Resample(orig_freq=in_sr, new_freq=sr)
        audio_mono = resample_tf(audio_mono)

    y = audio_mono.numpy()

    nyquist = 0.5 * sr
    norm_cutoff = cutoff / nyquist
    b, a = signal.butter(N=2, Wn=norm_cutoff, btype='high', analog=False)
    y_hp = signal.filtfilt(b, a, y)

    if use_cqt:
        chroma = librosa.feature.chroma_cqt(
            y=y_hp,
            sr=sr,
            hop_length=hop_length
        )
    else:
        chroma = librosa.feature.chroma_stft(
            y=y_hp,
            sr=sr,
            n_fft=win_length,
            win_length=win_length,
            hop_length=hop_length
        )
    
    chroma_cens = librosa.feature.chroma_cens(
        y=y_hp,
        sr=sr,
        hop_length=hop_length
    )

    pitch_class_idx_raw = np.argmax(chroma, axis=0)
    pitch_class_idx = smooth_pitch_sequence(pitch_class_idx_raw, kernel_size=5)
    
    one_hot_chroma = np.zeros_like(chroma)
    one_hot_chroma[pitch_class_idx, np.arange(chroma.shape[1])] = 1.0
    
    pitch_weights = np.arange(12)
    pitch_contour = np.sum(chroma * pitch_weights[:, np.newaxis], axis=0)
    pitch_delta = np.diff(pitch_contour, prepend=pitch_contour[0])
    
    onset_frames, onset_env = extract_onset_times(audio_path, sr=sr, hop_length=hop_length)
    
    return {
        'chroma': chroma,
        'chroma_cens': chroma_cens,
        'one_hot': one_hot_chroma,
        'pitch_sequence': pitch_class_idx,
        'pitch_sequence_raw': pitch_class_idx_raw,
        'pitch_contour': pitch_contour,
        'pitch_delta': pitch_delta,
        'onset_frames': onset_frames,
        'onset_env': onset_env
    }

# 計算調性不變的色度圖相似度 (解決轉調問題)
def calculate_transposition_invariant_similarity(chroma1, chroma2):
    from scipy.spatial.distance import cosine
    
    min_len = min(chroma1.shape[1], chroma2.shape[1])
    chroma1_aligned = chroma1[:, :min_len]
    chroma2_aligned = chroma2[:, :min_len]
    
    if min_len == 0:
        return 0.0, 0
    
    best_similarity = 0.0
    best_shift = 0
    
    for shift in range(12):
        chroma2_shifted = np.roll(chroma2_aligned, shift, axis=0)
        
        similarities = []
        for i in range(min_len):
            vec1 = chroma1_aligned[:, i]
            vec2 = chroma2_shifted[:, i]
            
            if np.sum(vec1) > 0 and np.sum(vec2) > 0:
                sim = 1 - cosine(vec1, vec2)
                similarities.append(max(0, sim))
        
        avg_sim = np.mean(similarities) if similarities else 0.0
        
        if avg_sim > best_similarity:
            best_similarity = avg_sim
            best_shift = shift
    
    return best_similarity, best_shift

# 計算兩個色度圖之間的相關性
def calculate_chroma_correlation(chroma1, chroma2, transposition_invariant=True):
    if transposition_invariant:
        similarity, _ = calculate_transposition_invariant_similarity(chroma1, chroma2)
        return similarity
    else:
        from scipy.spatial.distance import cosine
        
        min_len = min(chroma1.shape[1], chroma2.shape[1])
        chroma1 = chroma1[:, :min_len]
        chroma2 = chroma2[:, :min_len]
        
        if min_len == 0:
            return 0.0
        
        similarities = []
        for i in range(min_len):
            vec1 = chroma1[:, i]
            vec2 = chroma2[:, i]
            
            if np.sum(vec1) > 0 and np.sum(vec2) > 0:
                sim = 1 - cosine(vec1, vec2)
                similarities.append(max(0, sim))
        
        return np.mean(similarities) if similarities else 0.0

# 計算兩個音高輪廓的相似度
def calculate_pitch_contour_similarity(contour1, contour2, delta1=None, delta2=None, alpha=0.7, beta=0.3):
    if len(contour1) == 0 or len(contour2) == 0:
        return 0.0
    
    contour1_norm = (contour1 - np.mean(contour1)) / (np.std(contour1) + 1e-8)
    contour2_norm = (contour2 - np.mean(contour2)) / (np.std(contour2) + 1e-8)
    
    max_len = 1000
    if len(contour1_norm) > max_len:
        indices = np.linspace(0, len(contour1_norm)-1, max_len, dtype=int)
        contour1_norm = contour1_norm[indices]
        if delta1 is not None:
            delta1 = delta1[indices]
    if len(contour2_norm) > max_len:
        indices = np.linspace(0, len(contour2_norm)-1, max_len, dtype=int)
        contour2_norm = contour2_norm[indices]
        if delta2 is not None:
            delta2 = delta2[indices]
    
    try:
        from scipy.spatial.distance import cdist
        
        if delta1 is not None and delta2 is not None:
            delta1_norm = delta1 / (np.std(delta1) + 1e-8)
            delta2_norm = delta2 / (np.std(delta2) + 1e-8)
            
            C_pitch = cdist(contour1_norm.reshape(-1, 1), contour2_norm.reshape(-1, 1), metric='euclidean')
            C_delta = cdist(delta1_norm.reshape(-1, 1), delta2_norm.reshape(-1, 1), metric='euclidean')
            C = alpha * C_pitch + beta * C_delta
        else:
            C = cdist(contour1_norm.reshape(-1, 1), contour2_norm.reshape(-1, 1), metric='euclidean')
        
        # 動態規劃求解 DTW
        D = np.zeros_like(C)
        D[0, 0] = C[0, 0]
        
        for i in range(1, D.shape[0]):
            D[i, 0] = D[i-1, 0] + C[i, 0]
        for j in range(1, D.shape[1]):
            D[0, j] = D[0, j-1] + C[0, j]
        
        for i in range(1, D.shape[0]):
            for j in range(1, D.shape[1]):
                D[i, j] = C[i, j] + min(D[i-1, j], D[i, j-1], D[i-1, j-1])
        
        # DTW 距離（正規化）
        dtw_distance = D[-1, -1] / (D.shape[0] + D.shape[1])
        
        lambda_param = 1.0
        similarity = np.exp(-lambda_param * dtw_distance)
        
        return float(similarity)
    except:
        min_len = min(len(contour1_norm), len(contour2_norm))
        if min_len == 0:
            return 0.0
        corr = np.corrcoef(contour1_norm[:min_len], contour2_norm[:min_len])[0, 1]
        return float(max(0, corr))

# 計算節奏相似度 (基於 onset 和 IOI)
def calculate_rhythm_similarity(onset_frames1, onset_frames2, onset_env1, onset_env2, max_frames=None):
    if len(onset_frames1) == 0 or len(onset_frames2) == 0:
        return 0.0
    
    ioi1 = np.diff(onset_frames1) if len(onset_frames1) > 1 else np.array([1])
    ioi2 = np.diff(onset_frames2) if len(onset_frames2) > 1 else np.array([1])
    
    ioi1_norm = ioi1 / (np.mean(ioi1) + 1e-8)
    ioi2_norm = ioi2 / (np.mean(ioi2) + 1e-8)
    
    min_len = min(len(ioi1_norm), len(ioi2_norm))
    if min_len > 1:
        ioi_corr = np.corrcoef(ioi1_norm[:min_len], ioi2_norm[:min_len])[0, 1]
        ioi_corr = max(0, ioi_corr)
    else:
        ioi_corr = 0.0
    
    onset_density1 = len(onset_frames1) / (max_frames if max_frames else len(onset_env1) + 1)
    onset_density2 = len(onset_frames2) / (max_frames if max_frames else len(onset_env2) + 1)
    density_sim = 1.0 - abs(onset_density1 - onset_density2)
    
    rhythm_sim = 0.6 * ioi_corr + 0.4 * density_sim
    
    return float(rhythm_sim)

# 計算音符序列的重疊率
def calculate_note_overlap(pitch_seq1, pitch_seq2, transposition_invariant=True):
    min_len = min(len(pitch_seq1), len(pitch_seq2))
    
    if min_len == 0:
        return 0.0, 0
    
    seq1 = pitch_seq1[:min_len]
    seq2 = pitch_seq2[:min_len]
    
    if transposition_invariant:
        best_overlap = 0.0
        best_shift = 0
        
        for shift in range(12):
            seq2_shifted = (seq2 + shift) % 12
            matches = np.sum(seq1 == seq2_shifted)
            overlap = matches / min_len
            
            if overlap > best_overlap:
                best_overlap = overlap
                best_shift = shift
        
        return float(best_overlap), best_shift
    else:
        matches = np.sum(seq1 == seq2)
        overlap = matches / min_len
        return float(overlap), 0



# 美學評估模組
class SimpleAestheticsPredictor:
    def __init__(self):
        pass
    
    def predict(self, audio_path):
        try:
            y, sr = librosa.load(audio_path, sr=22050, mono=True)
            
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            rms = librosa.feature.rms(y=y)[0]
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            
            tempo_score = min(tempo / 120.0, 1.0)
            spectral_richness = np.mean(spectral_bandwidth) / (sr / 2)
            CE = (tempo_score * 0.5 + spectral_richness * 0.5)
            
            dynamic_range = np.std(rms)
            clarity = 1.0 - np.mean(zcr)
            CU = (dynamic_range * 0.5 + clarity * 0.5)
            
            spectral_complexity = np.std(spectral_centroid) / (sr / 2)
            harmonic_diversity = np.std(chroma)
            PC = (spectral_complexity * 0.5 + harmonic_diversity * 0.5)
            
            balance = 1.0 - abs(np.mean(rms) - 0.5)
            freq_balance = 1.0 - abs(np.mean(spectral_centroid) / (sr / 2) - 0.5)
            PQ = (balance * 0.5 + freq_balance * 0.5)
            
            CE = np.clip(CE, 0, 1)
            CU = np.clip(CU, 0, 1)
            PC = np.clip(PC, 0, 1)
            PQ = np.clip(PQ, 0, 1)
            
            return {
                'content_enjoyment': float(CE),
                'content_usefulness': float(CU),
                'production_complexity': float(PC),
                'production_quality': float(PQ)
            }
            
        except Exception as e:
            print(f"  警告: 計算美學特徵時發生錯誤: {e}")
            return {
                'content_enjoyment': 0.0,
                'content_usefulness': 0.0,
                'production_complexity': 0.0,
                'production_quality': 0.0
            }

# 獲取美學評估器 (優先使用 Audiobox，否則使用簡化版本)
def get_aesthetics_predictor():
    try:
        from audiobox_aesthetics.infer import initialize_predictor
        print("✓ 成功載入 Audiobox Aesthetics 模型")
        return initialize_predictor()
    except ImportError:
        print("⚠ Audiobox Aesthetics 未安裝，使用簡化版本（基於音訊特徵）")
        return SimpleAestheticsPredictor()
    except Exception as e:
        print(f"⚠ 載入 Audiobox Aesthetics 時發生錯誤: {e}")
        print("  使用簡化版本（基於音訊特徵）")
        return SimpleAestheticsPredictor()

# 音樂檢索與評估系統
class MusicRetrievalEvaluator:
    def __init__(self, 
                 target_dir="target_music_list_60s",
                 reference_dir="referecne_music_list_60s",
                 output_dir="results_task1",
                 use_aesthetics=True):
        
        self.target_dir = Path(target_dir)
        self.reference_dir = Path(reference_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.use_aesthetics = use_aesthetics
        
        print("\n載入 CLAP 模型...")
        try:
            import laion_clap
            self.clap_model = laion_clap.CLAP_Module(enable_fusion=False)
            self.clap_model.load_ckpt()
            print("✓ CLAP 模型載入成功")
        except Exception as e:
            print(f"✗ 載入 CLAP 模型失敗: {e}")
            print("  請安裝: pip install laion-clap")
            self.clap_model = None
        
        self.aesthetics_predictor = None
        if use_aesthetics:
            try:
                print("\n載入美學評估器...")
                self.aesthetics_predictor = get_aesthetics_predictor()
            except Exception as e:
                print(f"✗ 載入美學評估器失敗: {e}")
        
        self.target_files = self._get_audio_files(self.target_dir)
        self.reference_files = self._get_audio_files(self.reference_dir)
        
        print(f"\n找到 {len(self.target_files)} 個目標音樂檔案")
        print(f"找到 {len(self.reference_files)} 個參考音樂檔案")

    # 獲取資料夾中的所有音樂檔案
    def _get_audio_files(self, directory):
        audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
        files = []
        for ext in audio_extensions:
            files.extend(list(directory.glob(f'*{ext}')))
        return sorted(files)
    
    # 使用 CLAP 提取音訊嵌入向量
    def extract_clap_embedding(self, audio_path):
        if self.clap_model is None:
            return None
        
        try:
            audio_data, sr = librosa.load(str(audio_path), sr=48000, mono=True)
            
            max_length = 48000 * 10

            if len(audio_data) > max_length:
                audio_data = audio_data[:max_length]
            
            audio_data = audio_data.reshape(1, -1)

            with torch.no_grad():
                embed = self.clap_model.get_audio_embedding_from_data(
                    x=audio_data, 
                    use_tensor=False
                )
            
            return embed[0]
        except Exception as e:
            print(f"  警告: 提取 {audio_path.name} 的 CLAP 嵌入向量時發生錯誤: {e}")
            return None
    
    # 計算兩個嵌入向量之間的餘弦相似度
    def calculate_cosine_similarity(self, embed1, embed2):
        if embed1 is None or embed2 is None:
            return 0.0
        
        embed1_norm = embed1 / (np.linalg.norm(embed1) + 1e-8)
        embed2_norm = embed2 / (np.linalg.norm(embed2) + 1e-8)
        
        similarity = np.dot(embed1_norm, embed2_norm)
        
        return float(similarity)
    
    # 檢索最相似的音樂
    def retrieve_similar_music(self, target_embed, reference_embeds, top_k=5):
        if target_embed is None or len(reference_embeds) == 0:
            return [], []
        
        similarities = []
        for ref_name, ref_embed in reference_embeds.items():
            if ref_embed is not None:
                sim = self.calculate_cosine_similarity(target_embed, ref_embed)
                similarities.append((ref_name, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        top_files = [item[0] for item in similarities[:top_k]]
        top_sims = [item[1] for item in similarities[:top_k]]
        
        return top_files, top_sims
    
    # 計算旋律相似度 (多維度評估)
    def calculate_melody_accuracy(self, target_path, generated_path, return_details=False):
        try:
            target_features = extract_melody_features(str(target_path))
            generated_features = extract_melody_features(str(generated_path))
            
            # 1. 音符重疊率 (調性不變)
            note_overlap, shift = calculate_note_overlap(
                target_features['pitch_sequence'],
                generated_features['pitch_sequence'],
                transposition_invariant=True  # 支援轉調
            )
            
            # 2. 色度圖相似度 (調性不變)
            chroma_sim = calculate_chroma_correlation(
                target_features['chroma'],
                generated_features['chroma'],
                transposition_invariant=True
            )
            
            chroma_cens_sim = calculate_chroma_correlation(
                target_features['chroma_cens'],
                generated_features['chroma_cens'],
                transposition_invariant=True
            )
            
            chroma_corr = 0.5 * chroma_sim + 0.5 * chroma_cens_sim
            
            # 3. 音高輪廓相似度 (複合 DTW)
            contour_sim = calculate_pitch_contour_similarity(
                target_features['pitch_contour'],
                generated_features['pitch_contour'],
                delta1=target_features['pitch_delta'],
                delta2=generated_features['pitch_delta'],
                alpha=0.7,
                beta=0.3
            )
            
            #4. 節奏相似度
            max_frames = max(
                len(target_features['onset_env']),
                len(generated_features['onset_env'])
            )
            
            rhythm_sim = calculate_rhythm_similarity(
                target_features['onset_frames'],
                generated_features['onset_frames'],
                target_features['onset_env'],
                generated_features['onset_env'],
                max_frames=max_frames
            )
            
            # 加權總合計算最終旋律準確度
            weights = {
                'note_overlap': 0.35,
                'chroma_corr': 0.30,
                'contour_sim': 0.25,
                'rhythm_sim': 0.10
            }
            
            accuracy = (
                weights['note_overlap'] * note_overlap +
                weights['chroma_corr'] * chroma_corr +
                weights['contour_sim'] * contour_sim +
                weights['rhythm_sim'] * rhythm_sim
            )
            
            accuracy = np.clip(accuracy, 0.0, 1.0)
            
            if return_details:
                return {
                    'overall_accuracy': float(accuracy),
                    'note_overlap': float(note_overlap),
                    'chroma_similarity': float(chroma_corr),
                    'chroma_sim_raw': float(chroma_sim),
                    'chroma_cens_sim': float(chroma_cens_sim),
                    'contour_similarity': float(contour_sim),
                    'rhythm_similarity': float(rhythm_sim),
                    'detected_transposition': int(shift),
                    'weights': weights
                }
            else:
                return float(accuracy)
            
        except Exception as e:
            print(f"  警告: 計算旋律準確度時發生錯誤: {e}")
            import traceback
            traceback.print_exc()
            
            if return_details:
                return {
                    'overall_accuracy': 0.0,
                    'note_overlap': 0.0,
                    'chroma_similarity': 0.0,
                    'contour_similarity': 0.0,
                    'rhythm_similarity': 0.0,
                    'error': str(e)
                }
            else:
                return 0.0

    # 計算 Audiobox Aesthetics 指標
    def calculate_aesthetics(self, audio_path):
        if self.aesthetics_predictor is None:
            return None
        
        try:
            if hasattr(self.aesthetics_predictor, 'forward'):
                results = self.aesthetics_predictor.forward([{"path": str(audio_path)}])
                if results and len(results) > 0:
                    result = results[0]
                    return {
                        'CE': float(result.get('CE', 0)),
                        'CU': float(result.get('CU', 0)),
                        'PC': float(result.get('PC', 0)),
                        'PQ': float(result.get('PQ', 0))
                    }
            else:
                results = self.aesthetics_predictor.predict(str(audio_path))
                return {
                    'CE': float(results.get('content_enjoyment', 0)),
                    'CU': float(results.get('content_usefulness', 0)),
                    'PC': float(results.get('production_complexity', 0)),
                    'PQ': float(results.get('production_quality', 0))
                }
        except Exception as e:
            print(f"  警告: 計算 Aesthetics 指標時發生錯誤: {e}")
            return None
    
    # 執行完整的評估流程
    def evaluate(self):
        
        print("\n" + "="*80)
        print("開始音樂檢索與評估")
        print("="*80)
        
        # 步驟 1: 提取所有參考音樂的 CLAP 嵌入向量
        print("\n步驟 1/3: 提取參考音樂的 CLAP 嵌入向量...")
        reference_embeds = {}
        
        for ref_file in tqdm(self.reference_files, desc="處理參考音樂"):
            embed = self.extract_clap_embedding(ref_file)
            if embed is not None:
                reference_embeds[ref_file.name] = embed
        
        print(f"成功提取 {len(reference_embeds)} 個參考音樂的嵌入向量")
        
        if len(reference_embeds) == 0:
            print("錯誤: 沒有成功提取任何參考音樂的嵌入向量")
            return []
        
        # 步驟 2: 對每個目標音樂進行檢索和評估
        print("\n步驟 2/3: 檢索並評估目標音樂...")
        results = []
        
        for idx, target_file in enumerate(tqdm(self.target_files, desc="處理目標音樂"), 1):
            print(f"\n[{idx}/{len(self.target_files)}] 處理: {target_file.name}")
            
            target_embed = self.extract_clap_embedding(target_file)
            
            if target_embed is None:
                print(f"  跳過 {target_file.name} (無法提取嵌入向量)")
                continue
            
            top_files, top_sims = self.retrieve_similar_music(
                target_embed, 
                reference_embeds, 
                top_k=1
            )
            
            if len(top_files) > 0:
                retrieved_file = self.reference_dir / top_files[0]
                clap_similarity = top_sims[0]
                
                melody_details = self.calculate_melody_accuracy(
                    target_file, 
                    retrieved_file,
                    return_details=True
                )
                
                aesthetics = None
                if self.use_aesthetics:
                    aesthetics = self.calculate_aesthetics(retrieved_file)
                
                result = {
                    'target_music': target_file.name,
                    'retrieved_music': top_files[0],
                    'CLAP_similarity': clap_similarity,
                    'melody_accuracy': melody_details['overall_accuracy'],
                    'melody_note_overlap': melody_details['note_overlap'],
                    'melody_chroma_similarity': melody_details['chroma_similarity'],
                    'melody_contour_similarity': melody_details['contour_similarity'],
                    'melody_rhythm_similarity': melody_details['rhythm_similarity'],
                    'detected_transposition': melody_details.get('detected_transposition', 0),
                }
                
                if aesthetics is not None:
                    result.update({
                        'CE': aesthetics['CE'],
                        'CU': aesthetics['CU'],
                        'PC': aesthetics['PC'],
                        'PQ': aesthetics['PQ']
                    })
                
                results.append(result)
                
                print(f"  ✓ 檢索結果: {top_files[0]}")
                print(f"    - CLAP 相似度: {clap_similarity:.4f}")
                print(f"    - 旋律準確度: {melody_details['overall_accuracy']:.4f}")
                print(f"      └ 音符重疊: {melody_details['note_overlap']:.4f}")
                print(f"      └ 色度相似: {melody_details['chroma_similarity']:.4f}")
                print(f"      └ 輪廓相似: {melody_details['contour_similarity']:.4f}")
                print(f"      └ 節奏相似: {melody_details['rhythm_similarity']:.4f}")
                if melody_details.get('detected_transposition', 0) != 0:
                    print(f"      └ 偵測轉調: +{melody_details['detected_transposition']} 半音")
                
                if aesthetics is not None:
                    print(f"    - CE: {aesthetics['CE']:.4f}, CU: {aesthetics['CU']:.4f}")
                    print(f"    - PC: {aesthetics['PC']:.4f}, PQ: {aesthetics['PQ']:.4f}")
        
        # 步驟 3: 保存結果
        print("\n步驟 3/3: 保存評估結果...")
        self.save_results(results)
        
        self.print_summary(results)
        
        return results
    
    # 保存評估結果到檔案 
    def save_results(self, results):
        if not results:
            print("沒有結果可保存")
            return
        
        # 保存為 CSV
        df = pd.DataFrame(results)
        csv_path = self.output_dir / "evaluation_results.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"✓ CSV 結果已保存至: {csv_path}")
        
        # 保存為 JSON
        json_path = self.output_dir / "evaluation_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"✓ JSON 結果已保存至: {json_path}")
    
    # 輸出評估結果摘要
    def print_summary(self, results):
        if not results:
            print("\n沒有評估結果")
            return
        
        print("\n" + "="*80)
        print("評估結果摘要")
        print("="*80)
        
        df = pd.DataFrame(results)
        
        print(f"\n✓ 總共成功評估了 {len(results)} 首目標音樂")
        
        print("\n【核心評估指標】")
        print(f"  1. CLAP 相似度:")
        print(f"     平均值: {df['CLAP_similarity'].mean():.4f} ± {df['CLAP_similarity'].std():.4f}")
        print(f"     範圍: [{df['CLAP_similarity'].min():.4f}, {df['CLAP_similarity'].max():.4f}]")
        
        print(f"\n  2. 旋律準確度（總體）:")
        print(f"     平均值: {df['melody_accuracy'].mean():.4f} ± {df['melody_accuracy'].std():.4f}")
        print(f"     範圍: [{df['melody_accuracy'].min():.4f}, {df['melody_accuracy'].max():.4f}]")
        
        if 'melody_note_overlap' in df.columns:
            print(f"\n     【旋律子指標】")
            print(f"     2a. 音符重疊率:")
            print(f"         平均值: {df['melody_note_overlap'].mean():.4f} ± {df['melody_note_overlap'].std():.4f}")
            
            print(f"     2b. 色度圖相似度:")
            print(f"         平均值: {df['melody_chroma_similarity'].mean():.4f} ± {df['melody_chroma_similarity'].std():.4f}")
            
            print(f"     2c. 音高輪廓相似度:")
            print(f"         平均值: {df['melody_contour_similarity'].mean():.4f} ± {df['melody_contour_similarity'].std():.4f}")
            
            print(f"     2d. 節奏相似度:")
            print(f"         平均值: {df['melody_rhythm_similarity'].mean():.4f} ± {df['melody_rhythm_similarity'].std():.4f}")
            
            if 'detected_transposition' in df.columns:
                transposed = df[df['detected_transposition'] != 0]
                if len(transposed) > 0:
                    print(f"\n     ⚠ 偵測到轉調: {len(transposed)}/{len(df)} 首音樂")
                    print(f"        平均轉調: {transposed['detected_transposition'].mean():.1f} 半音")
        
        if 'CE' in df.columns:
            print(f"\n【Audiobox Aesthetics 指標】")
            print(f"  3. CE (Content Enjoyment):")
            print(f"     平均值: {df['CE'].mean():.4f} ± {df['CE'].std():.4f}")
            
            print(f"\n  4. CU (Content Usefulness):")
            print(f"     平均值: {df['CU'].mean():.4f} ± {df['CU'].std():.4f}")
            
            print(f"\n  5. PC (Production Complexity):")
            print(f"     平均值: {df['PC'].mean():.4f} ± {df['PC'].std():.4f}")
            
            print(f"\n  6. PQ (Production Quality):")
            print(f"     平均值: {df['PQ'].mean():.4f} ± {df['PQ'].std():.4f}")
        
        print("\n" + "="*80)

# 主程式
def main():
    
    parser = argparse.ArgumentParser(
        description='音樂檢索與評估系統 - 整合 CLAP、旋律準確度和美學評估',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用範例:
  python run_evaluation.py
  python run_evaluation.py --target-dir my_targets --reference-dir my_refs
  python run_evaluation.py --no-aesthetics
        """
    )
    
    parser.add_argument('--target-dir', type=str, default='target_music_list_60s',
                        help='目標音樂資料夾路徑 (預設: target_music_list_60s)')
    parser.add_argument('--reference-dir', type=str, default='referecne_music_list_60s',
                        help='參考音樂資料夾路徑 (預設: referecne_music_list_60s)')
    parser.add_argument('--output-dir', type=str, default='results_task1',
                        help='結果輸出資料夾路徑 (預設: results_task1)')
    parser.add_argument('--no-aesthetics', action='store_true',
                        help='不使用美學評估（只進行 CLAP 檢索和旋律評估）')
    
    args = parser.parse_args()
    
    print("="*80)
    print("音樂檢索與評估系統")
    print("="*80)
    print(f"\n設定:")
    print(f"  目標音樂資料夾: {args.target_dir}")
    print(f"  參考音樂資料夾: {args.reference_dir}")
    print(f"  結果輸出資料夾: {args.output_dir}")
    print(f"  使用美學評估: {'否' if args.no_aesthetics else '是'}")
    
    # 創建評估器
    evaluator = MusicRetrievalEvaluator(
        target_dir=args.target_dir,
        reference_dir=args.reference_dir,
        output_dir=args.output_dir,
        use_aesthetics=not args.no_aesthetics
    )
    
    # 執行評估
    results = evaluator.evaluate()
    
    print(f"\n{'='*80}")
    print(f"✓ 評估完成！共評估 {len(results)} 首音樂")
    print(f"✓ 結果已保存至 {args.output_dir}/ 資料夾")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
