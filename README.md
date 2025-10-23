# 環境安裝與執行說明

以下步驟會用 Conda 建立可執行 `task1.py` 與 `task2.py` 的環境。

## 1 建立 Conda 環境

```bash
conda create -n dlm-hw2 python=3.10 -y
conda activate dlm-hw2
# 安裝 PyTorch / TorchVision / Torchaudio（CUDA 11.8）
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
# 音訊系統相依套件
conda install -c conda-forge ffmpeg libsndfile -y
# 其餘 Python 套件
pip install Cython
pip install -r requirements.txt
```

注意：`requirements.txt` 已排除 PyTorch/Torchaudio，請依上方指令用 Conda 安裝，以避免與 CUDA 版本不相容。

## 2 額外準備（僅 Task 2 需要）

`task2.py` 需使用 MuseControlLite 與其 checkpoint：

```bash
# 於專案根目錄下載 MuseControlLite
git clone https://github.com/fundwotsai2001/MuseControlLite.git

# 下載 checkpoints（需要 gdown，已在 requirements.txt 中）
cd MuseControlLite
gdown 1Q9B333jcq1czA11JKTbM-DHANJ8YqGbP --folder
cd ..
```

模型下載與推論（特別是 Qwen2-Audio 與 MuseControlLite）建議使用 GPU，並確保磁碟空間與網路可下載模型權重。

## 3 準備資料夾

請在專案根目錄下準備以下資料夾與音檔：

- `target_music_list_60s/`：放置目標音樂
- `referecne_music_list_60s/`：放置參考音樂（Task 1 用）

## 4 執行方式

- 執行 Task 1（檢索與評估）：

```bash
python task1.py
```

- 執行 Task 2（生成與評估）：

```bash
python task2.py
```
