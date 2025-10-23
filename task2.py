import os
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import warnings
import argparse
import soundfile as sf
warnings.filterwarnings('ignore')

import librosa
import torchaudio
from torchaudio import transforms as T

import sys
sys.path.append('./MuseControlLite')
from MuseControlLite.MuseControlLite_setup import (
    setup_MuseControlLite,
    initialize_condition_extractors,
    load_audio_file
)
from MuseControlLite.utils.extract_conditions import compute_melody, compute_dynamics

# Qwen2-Audio 音樂描述模組
class Qwen2AudioCaptioner:
    
    def __init__(self, model_name="Qwen/Qwen2-Audio-7B-Instruct", device="cuda"):
        self.device = device
        print(f"\n載入 Qwen2-Audio 模型: {model_name}...")
        
        try:
            from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
            
            self.processor = AutoProcessor.from_pretrained(model_name)
            self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map="auto" if device == "cuda" else None
            )
            
            if device == "cpu":
                self.model = self.model.to(device)
            
            print("✓ Qwen2-Audio 模型載入成功")
            
        except Exception as e:
            print(f"✗ 載入 Qwen2-Audio 失敗: {e}")
            print("  請安裝: pip install transformers accelerate")
            raise
    
    def generate_caption(self, audio_path, prompt=None):
        if prompt is None:
            prompt = """Please provide a detailed description of this music. Include:
1. The genre and style
2. The instruments used
3. The mood and atmosphere
4. The tempo and rhythm characteristics
5. The melody and harmony characteristics
6. Any other notable features

Be specific and descriptive to help recreate similar music."""
        
        try:
            audio, sr = librosa.load(audio_path, sr=None, mono=True)
            
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio_url": audio_path},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            
            text = self.processor.apply_chat_template(
                conversation, 
                add_generation_prompt=True, 
                tokenize=False
            )
            
            target_sr = self.processor.feature_extractor.sampling_rate
            if sr != target_sr:
                audio_resampled = librosa.resample(y=audio, orig_sr=sr, target_sr=target_sr)
            else:
                audio_resampled = audio
            
            audios = [audio_resampled]
            
            inputs = self.processor(
                text=text,
                audios=audios,
                return_tensors="pt",
                padding=True
            )
            
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                generate_ids = self.model.generate(
                    **inputs,
                    max_length=512,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9
                )
            
            generate_ids = generate_ids[:, inputs.input_ids.size(1):]
            response = self.processor.batch_decode(
                generate_ids, 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )[0]
            
            return response.strip()
            
        except Exception as e:
            print(f"  警告: 生成音樂描述時發生錯誤: {e}")
            import traceback
            traceback.print_exc()
            return "A musical piece with various instruments and melodies."

# 旋律條件提取模組 (使用 MIR 工具)
def extract_melody_condition(audio_path, output_dir=None, save_npy=True):
    try:
        # 使用 MuseControlLite 的旋律提取函數
        melody_curve = compute_melody(audio_path)
        
        if save_npy and output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            filename = Path(audio_path).stem + "_melody.npy"
            melody_path = os.path.join(output_dir, filename)
            np.save(melody_path, melody_curve)
            return melody_path, melody_curve
        else:
            return None, melody_curve
            
    except Exception as e:
        print(f"  警告: 提取旋律條件時發生錯誤: {e}")
        import traceback
        traceback.print_exc()
        return None, None

# 從音樂中提取旋律條件
def extract_rhythm_condition(audio_path, output_dir=None, save_npy=True):
    try:
        from madmom.features.downbeats import RNNDownBeatProcessor
        
        rnn_processor = RNNDownBeatProcessor()
        rhythm_curve = rnn_processor(audio_path)
        
        if save_npy and output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            filename = Path(audio_path).stem + "_rhythm.npy"
            rhythm_path = os.path.join(output_dir, filename)
            np.save(rhythm_path, rhythm_curve)
            return rhythm_path, rhythm_curve
        else:
            return None, rhythm_curve
            
    except Exception as e:
        print(f"  警告: 提取節奏條件時發生錯誤: {e}")
        return None, None

# 從音樂中提取動態條件 
def extract_dynamics_condition(audio_path, output_dir=None, save_npy=True):
    try:
        dynamics_curve = compute_dynamics(audio_path)
        
        if save_npy and output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            filename = Path(audio_path).stem + "_dynamics.npy"
            dynamics_path = os.path.join(output_dir, filename)
            np.save(dynamics_path, dynamics_curve)
            return dynamics_path, dynamics_curve
        else:
            return None, dynamics_curve
            
    except Exception as e:
        print(f"  警告: 提取動態條件時發生錯誤: {e}")
        return None, None

# MuseControlLite 音樂生成模組
class MuseControlLiteGenerator:
    def __init__(self, 
                 condition_types=["melody_mono"],
                 guidance_scale_text=7.0,
                 guidance_scale_con=1.5,
                 denoise_steps=50,
                 device="cuda"):
        
        self.condition_types = condition_types
        self.guidance_scale_text = guidance_scale_text
        self.guidance_scale_con = guidance_scale_con
        self.denoise_steps = denoise_steps
        self.device = device
        
        # 確保不使用 audio condition
        if "audio" in condition_types:
            print("⚠ 警告: 移除 'audio' 條件以符合規定")
            self.condition_types = [c for c in condition_types if c != "audio"]
        
        print(f"\n初始化 MuseControlLite...")
        print(f"  條件類型: {self.condition_types}")
        print(f"  文字引導: {self.guidance_scale_text}")
        print(f"  條件引導: {self.guidance_scale_con}")
        
        self.config = self._create_config()
        
        # 初始化模型
        try:
            checkpoint_dir = Path("./MuseControlLite/checkpoints")
            if not checkpoint_dir.exists():
                print(f"✗ Checkpoint 目錄不存在: {checkpoint_dir}")
                print("\n請先下載 MuseControlLite checkpoints:")
                print("  cd MuseControlLite")
                print("  gdown 1Q9B333jcq1czA11JKTbM-DHANJ8YqGbP --folder")
                print("  cd ..")
                raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
            
            os.environ['CUDA_VISIBLE_DEVICES'] = "0"
            
            weight_dtype = torch.float16
            
            self.condition_extractors, transformer_ckpt = initialize_condition_extractors(self.config)
            self.model = setup_MuseControlLite(self.config, weight_dtype, transformer_ckpt)
            self.model = self.model.to(device)
            
            print("✓ MuseControlLite 模型載入成功")
            
        except FileNotFoundError as e:
            print(f"✗ 找不到 checkpoint 檔案")
            raise
        except Exception as e:
            print(f"✗ 載入 MuseControlLite 失敗: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    # 創建 MuseControlLite 配置 
    def _create_config(self):
        config = {
            "condition_type": self.condition_types,
            "GPU_id": "0",
            "apadapter": True,
            "ap_scale": 1.0,
            "guidance_scale_text": self.guidance_scale_text,
            "guidance_scale_con": self.guidance_scale_con,
            "guidance_scale_audio": 1.0,
            "denoise_step": self.denoise_steps,
            "sigma_min": 0.3,
            "sigma_max": 500,
            "weight_dtype": "fp16",
            "negative_text_prompt": "",
            "audio_mask_start_seconds": 14,
            "audio_mask_end_seconds": 47,
            "musical_attribute_mask_start_seconds": 0,
            "musical_attribute_mask_end_seconds": 0,
            "no_text": False,
            "show_result_and_plt": False,
            
            # Checkpoint paths
            "transformer_ckpt_musical": "./MuseControlLite/checkpoints/woSDD-all/model_3.safetensors",
            "extractor_ckpt_musical": {
                "dynamics": "./MuseControlLite/checkpoints/woSDD-all/model_1.safetensors",
                "melody": "./MuseControlLite/checkpoints/woSDD-all/model.safetensors",
                "rhythm": "./MuseControlLite/checkpoints/woSDD-all/model_2.safetensors",
            },
            "audio_transformer_ckpt": "./MuseControlLite/checkpoints/70000_Audio/model.safetensors",
            "transformer_ckpt_melody_stero": "./MuseControlLite/checkpoints/70000_Melody_stereo/model_1.safetensors",
            "extractor_ckpt_melody_stero": {
                "melody": "./MuseControlLite/checkpoints/70000_Melody_stereo/model.safetensors",
            },
            "transformer_ckpt_melody_mono": "./MuseControlLite/checkpoints/40000_Melody_mono/model_1.safetensors",
            "extractor_ckpt_melody_mono": {
                "melody": "./MuseControlLite/checkpoints/40000_Melody_mono/model.safetensors",
            },
        }
        
        return config
    
    # 生成音樂
    def generate(self, text_prompt, melody_condition_array=None, output_path=None):
        try:
            if melody_condition_array is not None:
                melody_condition = torch.from_numpy(melody_condition_array).cuda().unsqueeze(0)
                print(f"  載入旋律條件: {melody_condition.shape}")
                
                extracted_melody_condition = self.condition_extractors["melody"](
                    melody_condition.to(torch.float32)
                )
                print(f"  提取後的旋律條件: {extracted_melody_condition.shape}")
                
                masked_extracted_melody_condition = torch.zeros_like(extracted_melody_condition)
                
                import torch.nn.functional as F
                if extracted_melody_condition.shape[-1] != 1024:
                    extracted_melody_condition = F.interpolate(
                        extracted_melody_condition, size=1024, mode='linear', align_corners=False
                    )
                    masked_extracted_melody_condition = F.interpolate(
                        masked_extracted_melody_condition, size=1024, mode='linear', align_corners=False
                    )
                    print(f"  插值後的旋律條件: {extracted_melody_condition.shape}")
                
                # 創建最終條件 (使用 multiple CFG，與原始 MuseControlLite 一致)
                # 1. 拼接 3 個副本用於 CFG
                final_condition = torch.concat((
                    masked_extracted_melody_condition,
                    masked_extracted_melody_condition,
                    extracted_melody_condition
                ), dim=0)  # shape: (3, 768, 1024)
                
                # 2. 轉置為 attention 期望的格式: (batch, seq_len, hidden_dim)
                final_condition = final_condition.transpose(1, 2)  # shape: (3, 1024, 768)
                print(f"  最終條件形狀: {final_condition.shape}")
                
                final_condition_audio = None
            else:
                final_condition = None
                final_condition_audio = None
            
            # 生成音樂
            with torch.no_grad():
                waveform = self.model(
                    extracted_condition=final_condition,
                    extracted_condition_audio=final_condition_audio,
                    prompt=text_prompt,
                    negative_prompt=self.config["negative_text_prompt"],
                    num_inference_steps=self.denoise_steps,
                    guidance_scale_text=self.guidance_scale_text,
                    guidance_scale_con=self.guidance_scale_con,
                    guidance_scale_audio=self.config["guidance_scale_audio"],
                    num_waveforms_per_prompt=1,
                    audio_end_in_s=2097152 / 44100,  # ~47.5 秒
                    generator=torch.Generator().manual_seed(42)
                ).audios
            
            # 保存音訊
            if output_path is not None:
                output = waveform[0].T.float().cpu().numpy()
                sf.write(output_path, output, self.model.vae.sampling_rate)
            
            return waveform, output_path
            
        except Exception as e:
            print(f"  警告: 生成音樂時發生錯誤: {e}")
            import traceback
            traceback.print_exc()
            return None, None

# 使用 CLAP 提取音訊嵌入向量
def extract_clap_embedding(audio_path, clap_model):
    try:
        audio_data, sr = librosa.load(str(audio_path), sr=48000, mono=True)
        
        max_length = 48000 * 10
        if len(audio_data) > max_length:
            audio_data = audio_data[:max_length]
        
        audio_data = audio_data.reshape(1, -1)
        
        with torch.no_grad():
            embed = clap_model.get_audio_embedding_from_data(
                x=audio_data, 
                use_tensor=False
            )
        
        return embed[0]
    except Exception as e:
        print(f"  警告: 提取 CLAP 嵌入向量時發生錯誤: {e}")
        return None

# 使用 CLAP 提取文字嵌入向量 
def extract_clap_text_embedding(text, clap_model):
    try:
        with torch.no_grad():
            embed = clap_model.get_text_embedding([text], use_tensor=False)
        return embed[0]
    except Exception as e:
        print(f"  警告: 提取文字 CLAP 嵌入向量時發生錯誤: {e}")
        return None

# 計算兩個嵌入向量之間的餘弦相似度
def calculate_cosine_similarity(embed1, embed2):
    if embed1 is None or embed2 is None:
        return 0.0
    
    embed1_norm = embed1 / (np.linalg.norm(embed1) + 1e-8)
    embed2_norm = embed2 / (np.linalg.norm(embed2) + 1e-8)
    
    similarity = np.dot(embed1_norm, embed2_norm)
    
    return float(similarity)

# 計算旋律準確度
def calculate_melody_accuracy(target_path, generated_path):
    from task1 import extract_melody_features, calculate_note_overlap, calculate_chroma_correlation
    from task1 import calculate_pitch_contour_similarity, calculate_rhythm_similarity
    
    try:
        target_features = extract_melody_features(str(target_path))
        generated_features = extract_melody_features(str(generated_path))
        
        note_overlap, shift = calculate_note_overlap(
            target_features['pitch_sequence'],
            generated_features['pitch_sequence'],
            transposition_invariant=True
        )
        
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
        
        contour_sim = calculate_pitch_contour_similarity(
            target_features['pitch_contour'],
            generated_features['pitch_contour'],
            delta1=target_features['pitch_delta'],
            delta2=generated_features['pitch_delta'],
            alpha=0.7,
            beta=0.3
        )
        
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
        
        return {
            'overall_accuracy': float(accuracy),
            'note_overlap': float(note_overlap),
            'chroma_similarity': float(chroma_corr),
            'contour_similarity': float(contour_sim),
            'rhythm_similarity': float(rhythm_sim),
            'detected_transposition': int(shift)
        }
        
    except Exception as e:
        print(f"  警告: 計算旋律準確度時發生錯誤: {e}")
        import traceback
        traceback.print_exc()
        return {
            'overall_accuracy': 0.0,
            'note_overlap': 0.0,
            'chroma_similarity': 0.0,
            'contour_similarity': 0.0,
            'rhythm_similarity': 0.0,
            'error': str(e)
        }

# 計算 Audiobox Aesthetics 指標
def calculate_aesthetics(audio_path, aesthetics_predictor):
    if aesthetics_predictor is None:
        return None
    
    try:
        if hasattr(aesthetics_predictor, 'forward'):
            results = aesthetics_predictor.forward([{"path": str(audio_path)}])
            if results and len(results) > 0:
                result = results[0]
                return {
                    'CE': float(result.get('CE', 0)),
                    'CU': float(result.get('CU', 0)),
                    'PC': float(result.get('PC', 0)),
                    'PQ': float(result.get('PQ', 0))
                }
        else:
            results = aesthetics_predictor.predict(str(audio_path))
            return {
                'CE': float(results.get('content_enjoyment', 0)),
                'CU': float(results.get('content_usefulness', 0)),
                'PC': float(results.get('production_complexity', 0)),
                'PQ': float(results.get('production_quality', 0))
            }
    except Exception as e:
        print(f"  警告: 計算 Aesthetics 指標時發生錯誤: {e}")
        return None

# 將音訊裁剪到指定長度
def trim_audio_to_length(audio_path, target_length_seconds=47, output_path=None):
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=False)
        
        target_samples = int(target_length_seconds * sr)
        
        if y.ndim == 1:
            y_trimmed = y[:target_samples]
        else:
            y_trimmed = y[:, :target_samples]
        
        if output_path is None:
            output_path = audio_path
        
        sf.write(output_path, y_trimmed.T if y.ndim > 1 else y_trimmed, sr)
        
        return output_path
        
    except Exception as e:
        print(f"  警告: 裁剪音訊時發生錯誤: {e}")
        return audio_path

# 音樂生成與評估系統
class MusicGenerationEvaluator:
    def __init__(self,
                 target_dir="target_music_list_60s",
                 output_dir="results_task2",
                 condition_types=["melody_mono"],
                 guidance_scale_text=7.0,
                 guidance_scale_con=1.5,
                 use_aesthetics=True):
        
        self.target_dir = Path(target_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.condition_dir = self.output_dir / "conditions"
        self.condition_dir.mkdir(exist_ok=True)
        
        self.generated_dir = self.output_dir / "generated_music"
        self.generated_dir.mkdir(exist_ok=True)
        
        self.trimmed_dir = self.output_dir / "trimmed_target"
        self.trimmed_dir.mkdir(exist_ok=True)
        
        self.target_files = self._get_audio_files(self.target_dir)
        print(f"\n找到 {len(self.target_files)} 個目標音樂檔案")
        
        print("\n" + "="*80)
        print("初始化模型")
        print("="*80)
        
        # 1. Qwen2-Audio
        self.captioner = Qwen2AudioCaptioner()
        
        # 2. MuseControlLite
        self.generator = MuseControlLiteGenerator(
            condition_types=condition_types,
            guidance_scale_text=guidance_scale_text,
            guidance_scale_con=guidance_scale_con
        )
        
        # 3. CLAP
        print("\n載入 CLAP 模型...")
        try:
            import laion_clap
            self.clap_model = laion_clap.CLAP_Module(enable_fusion=False)
            self.clap_model.load_ckpt()
            print("✓ CLAP 模型載入成功")
        except Exception as e:
            print(f"✗ 載入 CLAP 模型失敗: {e}")
            self.clap_model = None
        
        # 4. Aesthetics
        self.use_aesthetics = use_aesthetics
        self.aesthetics_predictor = None
        if use_aesthetics:
            try:
                print("\n載入美學評估器...")
                from task1 import get_aesthetics_predictor
                self.aesthetics_predictor = get_aesthetics_predictor()
            except Exception as e:
                print(f"✗ 載入美學評估器失敗: {e}")
    
    # 獲取資料夾中的所有音樂檔案 
    def _get_audio_files(self, directory):
        audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
        files = []
        for ext in audio_extensions:
            files.extend(list(directory.glob(f'*{ext}')))
        return sorted(files)
    
    # 處理單個音樂檔案的完整流程
    def process_single_music(self, target_file, idx):
        print(f"\n{'='*80}")
        print(f"[{idx}/{len(self.target_files)}] 處理: {target_file.name}")
        print(f"{'='*80}")
        
        result = {
            'target_music': target_file.name,
            'success': False
        }
        
        try:
            # Step 1: 生成文字描述 (使用 Qwen2-Audio)
            print("\n步驟 1/5: 使用 Qwen2-Audio 生成音樂描述...")
            caption = self.captioner.generate_caption(str(target_file))
            print(f"  生成的描述: {caption[:200]}...")
            result['text_description'] = caption
            
            # Step 2: 提取旋律條件 (使用 MIR 工具)
            print("\n步驟 2/5: 提取旋律條件...")
            melody_path, melody_array = extract_melody_condition(
                str(target_file),
                output_dir=str(self.condition_dir),
                save_npy=True
            )
            if melody_path is None or melody_array is None:
                print("  ✗ 提取旋律條件失敗")
                return result
            print(f"  ✓ 旋律條件已保存至: {melody_path}")
            print(f"  ✓ 旋律條件形狀: {melody_array.shape}")
            result['melody_condition_path'] = melody_path
            
            # Step 3: 使用 MuseControlLite 生成音樂
            print("\n步驟 3/5: 使用 MuseControlLite 生成音樂...")
            print("  使用已提取的旋律條件（不直接使用原始音訊，符合規則）")
            generated_filename = f"generated_{target_file.stem}.wav"
            generated_path = self.generated_dir / generated_filename
            
            waveform, output_path = self.generator.generate(
                text_prompt=caption,
                melody_condition_array=melody_array,
                output_path=str(generated_path)
            )
            
            if output_path is None:
                print("  ✗ 生成音樂失敗")
                return result
            print(f"  ✓ 音樂已生成至: {output_path}")
            result['generated_music'] = generated_filename
            
            # Step 4: 裁剪目標音樂到相同長度（MuseControlLite 生成 ~47 秒）
            print("\n步驟 4/5: 裁剪目標音樂到相同長度...")
            trimmed_filename = f"trimmed_{target_file.stem}.wav"
            trimmed_path = self.trimmed_dir / trimmed_filename
            
            trim_audio_to_length(
                str(target_file),
                target_length_seconds=47,
                output_path=str(trimmed_path)
            )
            print(f"  ✓ 目標音樂已裁剪至: {trimmed_path}")
            
            # Step 5: 評估
            print("\n步驟 5/5: 評估生成的音樂...")
            
            # 5.1 CLAP 相似度
            if self.clap_model is not None:
                print("  計算 CLAP 相似度...")
                
                target_embed = extract_clap_embedding(trimmed_path, self.clap_model)
                text_embed = extract_clap_text_embedding(caption, self.clap_model)
                generated_embed = extract_clap_embedding(generated_path, self.clap_model)
                
                clap_target_text = calculate_cosine_similarity(target_embed, text_embed)
                clap_text_generated = calculate_cosine_similarity(text_embed, generated_embed)
                clap_generated_target = calculate_cosine_similarity(generated_embed, target_embed)
                
                result['CLAP_target_text'] = float(clap_target_text)
                result['CLAP_text_generated'] = float(clap_text_generated)
                result['CLAP_generated_target'] = float(clap_generated_target)
                
                print(f"    - 目標音樂 vs 文字描述: {clap_target_text:.4f}")
                print(f"    - 文字描述 vs 生成音樂: {clap_text_generated:.4f}")
                print(f"    - 生成音樂 vs 目標音樂: {clap_generated_target:.4f}")
            
            # 5.2 Melody Accuracy
            print("  計算旋律準確度...")
            melody_metrics = calculate_melody_accuracy(trimmed_path, generated_path)
            
            result['melody_accuracy'] = melody_metrics['overall_accuracy']
            result['melody_note_overlap'] = melody_metrics['note_overlap']
            result['melody_chroma_similarity'] = melody_metrics['chroma_similarity']
            result['melody_contour_similarity'] = melody_metrics['contour_similarity']
            result['melody_rhythm_similarity'] = melody_metrics['rhythm_similarity']
            
            print(f"    - 總體準確度: {melody_metrics['overall_accuracy']:.4f}")
            print(f"    - 音符重疊: {melody_metrics['note_overlap']:.4f}")
            print(f"    - 色度相似: {melody_metrics['chroma_similarity']:.4f}")
            print(f"    - 輪廓相似: {melody_metrics['contour_similarity']:.4f}")
            print(f"    - 節奏相似: {melody_metrics['rhythm_similarity']:.4f}")
            
            # 5.3 Aesthetics
            if self.use_aesthetics and self.aesthetics_predictor is not None:
                print("  計算美學指標...")
                aesthetics = calculate_aesthetics(generated_path, self.aesthetics_predictor)
                
                if aesthetics is not None:
                    result['CE'] = aesthetics['CE']
                    result['CU'] = aesthetics['CU']
                    result['PC'] = aesthetics['PC']
                    result['PQ'] = aesthetics['PQ']
                    
                    print(f"    - CE: {aesthetics['CE']:.4f}")
                    print(f"    - CU: {aesthetics['CU']:.4f}")
                    print(f"    - PC: {aesthetics['PC']:.4f}")
                    print(f"    - PQ: {aesthetics['PQ']:.4f}")
            
            result['success'] = True
            print(f"\n✓ 處理完成: {target_file.name}")
            
        except Exception as e:
            print(f"\n✗ 處理失敗: {e}")
            import traceback
            traceback.print_exc()
            result['error'] = str(e)
        
        return result
    
    # 執行完整的評估流程 
    def run(self):
        print("\n" + "="*80)
        print("開始音樂生成與評估")
        print("="*80)
        
        results = []
        
        for idx, target_file in enumerate(self.target_files, 1):
            result = self.process_single_music(target_file, idx)
            results.append(result)
            
            self.save_results(results, suffix="_partial")
        
        print("\n保存最終結果...")
        self.save_results(results)
        
        self.print_summary(results)
        
        return results
    
    # 保存評估結果到檔案
    def save_results(self, results, suffix=""):
        if not results:
            return
        
        # 保存為 CSV
        df = pd.DataFrame(results)
        csv_path = self.output_dir / f"evaluation_results{suffix}.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        # 保存為 JSON
        json_path = self.output_dir / f"evaluation_results{suffix}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        if not suffix:
            print(f"✓ 結果已保存至:")
            print(f"  - {csv_path}")
            print(f"  - {json_path}")
    
    # 輸出評估結果摘要
    def print_summary(self, results):
        successful_results = [r for r in results if r.get('success', False)]
        
        if not successful_results:
            print("\n沒有成功的評估結果")
            return
        
        df = pd.DataFrame(successful_results)
        
        print("\n" + "="*80)
        print("評估結果摘要")
        print("="*80)
        
        print(f"\n✓ 總共成功評估了 {len(successful_results)}/{len(results)} 首音樂")
        
        if 'CLAP_target_text' in df.columns:
            print("\n【CLAP 相似度】")
            print(f"  1. 目標音樂 vs 文字描述:")
            print(f"     平均值: {df['CLAP_target_text'].mean():.4f} ± {df['CLAP_target_text'].std():.4f}")
            
            print(f"\n  2. 文字描述 vs 生成音樂:")
            print(f"     平均值: {df['CLAP_text_generated'].mean():.4f} ± {df['CLAP_text_generated'].std():.4f}")
            
            print(f"\n  3. 生成音樂 vs 目標音樂:")
            print(f"     平均值: {df['CLAP_generated_target'].mean():.4f} ± {df['CLAP_generated_target'].std():.4f}")
        
        if 'melody_accuracy' in df.columns:
            print(f"\n【旋律準確度】")
            print(f"  總體準確度:")
            print(f"     平均值: {df['melody_accuracy'].mean():.4f} ± {df['melody_accuracy'].std():.4f}")
            
            print(f"\n  子指標:")
            print(f"     音符重疊: {df['melody_note_overlap'].mean():.4f}")
            print(f"     色度相似: {df['melody_chroma_similarity'].mean():.4f}")
            print(f"     輪廓相似: {df['melody_contour_similarity'].mean():.4f}")
            print(f"     節奏相似: {df['melody_rhythm_similarity'].mean():.4f}")
        
        if 'CE' in df.columns:
            print(f"\n【Audiobox Aesthetics】")
            print(f"  CE: {df['CE'].mean():.4f} ± {df['CE'].std():.4f}")
            print(f"  CU: {df['CU'].mean():.4f} ± {df['CU'].std():.4f}")
            print(f"  PC: {df['PC'].mean():.4f} ± {df['PC'].std():.4f}")
            print(f"  PQ: {df['PQ'].mean():.4f} ± {df['PQ'].std():.4f}")
        
        print("\n" + "="*80)

# 主程式
def main():
    parser = argparse.ArgumentParser(
        description='音樂生成與評估系統 (Qwen2-Audio + MuseControlLite)',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--target-dir', type=str, default='target_music_list_60s',
                        help='目標音樂資料夾路徑')
    parser.add_argument('--output-dir', type=str, default='results_task2',
                        help='結果輸出資料夾路徑')
    parser.add_argument('--condition-types', type=str, nargs='+', default=['melody_mono'],
                        help='使用的條件類型（例如: melody_mono, dynamics, rhythm）')
    parser.add_argument('--guidance-text', type=float, default=7.0,
                        help='文字引導強度')
    parser.add_argument('--guidance-con', type=float, default=1.5,
                        help='條件引導強度')
    parser.add_argument('--no-aesthetics', action='store_true',
                        help='不使用美學評估')
    
    args = parser.parse_args()
    
    print("="*80)
    print("Task 2: 音樂生成與評估系統")
    print("="*80)
    print(f"\n設定:")
    print(f"  目標音樂資料夾: {args.target_dir}")
    print(f"  結果輸出資料夾: {args.output_dir}")
    print(f"  條件類型: {args.condition_types}")
    print(f"  文字引導強度: {args.guidance_text}")
    print(f"  條件引導強度: {args.guidance_con}")
    print(f"  使用美學評估: {'否' if args.no_aesthetics else '是'}")
    
    # 創建評估器
    evaluator = MusicGenerationEvaluator(
        target_dir=args.target_dir,
        output_dir=args.output_dir,
        condition_types=args.condition_types,
        guidance_scale_text=args.guidance_text,
        guidance_scale_con=args.guidance_con,
        use_aesthetics=not args.no_aesthetics
    )
    
    # 執行評估
    results = evaluator.run()
    
    print(f"\n{'='*80}")
    print(f"✓ 評估完成！共評估 {len([r for r in results if r.get('success')])} 首音樂")
    print(f"✓ 結果已保存至 {args.output_dir}/ 資料夾")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
