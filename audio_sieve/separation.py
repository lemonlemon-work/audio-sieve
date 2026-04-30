"""
音频分离模块
使用传统信号处理方法进行音频源分离
主要实现：
1. HPSS (Harmonic-Percussive Source Separation) - 谐波-打击乐分离
2. 基于频率范围的人声分离
"""

import numpy as np
import librosa
from typing import Dict, Tuple, Optional


class HPSSSeparator:
    """
    HPSS音频分离器
    分离音频为谐波成分（Harmonic）和打击乐成分（Percussive）
    """
    
    def __init__(self, n_fft: int = 2048, hop_length: int = 512, win_length: Optional[int] = None):
        """
        初始化分离器
        
        Args:
            n_fft: FFT窗口大小
            hop_length: 帧移
            win_length: 窗口长度，默认等于n_fft
        """
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length if win_length is not None else n_fft
        
        self.stft_magnitude = None
        self.stft_phase = None
        self.harmonic_mag = None
        self.percussive_mag = None
    
    def separate(self, audio_data: np.ndarray, sr: int, 
                 kernel_size: int = 31, power: float = 2.0,
                 mask: bool = False) -> Dict[str, np.ndarray]:
        """
        分离音频为谐波和打击乐成分
        
        Args:
            audio_data: 输入音频数据
            sr: 采样率
            kernel_size: 中值滤波核大小，建议为奇数
            power: 功率参数，用于增强幅度谱的区分度
            mask: 是否使用软掩码（更平滑）
            
        Returns:
            包含'harmonic'和'percussive'的字典
        """
        if audio_data is None or len(audio_data) == 0:
            raise ValueError("音频数据为空")
        
        D = librosa.stft(
            audio_data,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length
        )
        
        self.stft_magnitude, self.stft_phase = librosa.magphase(D)
        
        if power != 1.0:
            self.stft_magnitude = np.power(self.stft_magnitude, power)
        
        harmonic_kernel = (1, kernel_size)
        percussive_kernel = (kernel_size, 1)
        
        self.harmonic_mag = librosa.decompose.hpss(
            self.stft_magnitude,
            kernel_size=harmonic_kernel,
            mask=mask
        )[0] if mask else librosa.decompose.hpss(
            self.stft_magnitude,
            kernel_size=harmonic_kernel
        )[0]
        
        self.percussive_mag = librosa.decompose.hpss(
            self.stft_magnitude,
            kernel_size=percussive_kernel,
            mask=mask
        )[1] if mask else librosa.decompose.hpss(
            self.stft_magnitude,
            kernel_size=percussive_kernel
        )[1]
        
        self.harmonic_mag, self.percussive_mag = librosa.decompose.hpss(
            self.stft_magnitude,
            kernel_size=kernel_size,
            power=1.0,
            mask=mask
        )
        
        if power != 1.0:
            self.harmonic_mag = np.power(self.harmonic_mag, 1.0 / power)
            self.percussive_mag = np.power(self.percussive_mag, 1.0 / power)
        
        harmonic_stft = self.harmonic_mag * self.stft_phase
        percussive_stft = self.percussive_mag * self.stft_phase
        
        harmonic_audio = librosa.istft(
            harmonic_stft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            length=len(audio_data)
        )
        
        percussive_audio = librosa.istft(
            percussive_stft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            length=len(audio_data)
        )
        
        return {
            'harmonic': harmonic_audio,
            'percussive': percussive_audio
        }
    
    def get_separation_metrics(self) -> Dict[str, float]:
        """
        获取分离质量指标
        
        Returns:
            包含谐波和打击乐能量比率的字典
        """
        if self.harmonic_mag is None or self.percussive_mag is None:
            raise RuntimeError("请先执行分离操作")
        
        harmonic_energy = np.sum(self.harmonic_mag ** 2)
        percussive_energy = np.sum(self.percussive_mag ** 2)
        total_energy = harmonic_energy + percussive_energy
        
        if total_energy > 0:
            harmonic_ratio = harmonic_energy / total_energy
            percussive_ratio = percussive_energy / total_energy
        else:
            harmonic_ratio = percussive_ratio = 0.5
        
        return {
            'harmonic_ratio': harmonic_ratio,
            'percussive_ratio': percussive_ratio,
            'total_energy': total_energy
        }


class VocalSeparator:
    """
    基于频率范围的人声分离器
    人声通常在80Hz - 1100Hz频率范围内
    """
    
    def __init__(self, n_fft: int = 2048, hop_length: int = 512):
        """
        初始化人声分离器
        
        Args:
            n_fft: FFT窗口大小
            hop_length: 帧移
        """
        self.n_fft = n_fft
        self.hop_length = hop_length
        
        self.vocal_freq_min = 80
        self.vocal_freq_max = 1100
        
    def separate(self, audio_data: np.ndarray, sr: int,
                 freq_min: Optional[int] = None,
                 freq_max: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        基于频率范围分离人声和伴奏
        
        Args:
            audio_data: 输入音频数据
            sr: 采样率
            freq_min: 最小人声频率，默认80Hz
            freq_max: 最大人声频率，默认1100Hz
            
        Returns:
            包含'vocals'和'accompaniment'的字典
        """
        if freq_min is None:
            freq_min = self.vocal_freq_min
        if freq_max is None:
            freq_max = self.vocal_freq_max
        
        D = librosa.stft(
            audio_data,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        magnitude, phase = librosa.magphase(D)
        
        freqs = librosa.fft_frequencies(sr=sr, n_fft=self.n_fft)
        
        vocal_mask = np.zeros_like(magnitude, dtype=float)
        vocal_indices = np.where((freqs >= freq_min) & (freqs <= freq_max))[0]
        
        if len(vocal_indices) > 0:
            transition_width = 5
            for i, idx in enumerate(vocal_indices):
                if i < transition_width:
                    weight = i / transition_width
                elif i > len(vocal_indices) - transition_width - 1:
                    weight = (len(vocal_indices) - 1 - i) / transition_width
                else:
                    weight = 1.0
                vocal_mask[idx, :] = weight
        
        vocals_mag = magnitude * vocal_mask
        accompaniment_mag = magnitude * (1 - vocal_mask)
        
        vocals_stft = vocals_mag * phase
        accompaniment_stft = accompaniment_mag * phase
        
        vocals_audio = librosa.istft(
            vocals_stft,
            hop_length=self.hop_length,
            length=len(audio_data)
        )
        
        accompaniment_audio = librosa.istft(
            accompaniment_stft,
            hop_length=self.hop_length,
            length=len(audio_data)
        )
        
        return {
            'vocals': vocals_audio,
            'accompaniment': accompaniment_audio
        }
    
    def separate_with_hpss(self, audio_data: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """
        结合HPSS的改进人声分离
        先分离谐波成分，再从谐波中提取人声频率范围
        
        Args:
            audio_data: 输入音频数据
            sr: 采样率
            
        Returns:
            包含'vocals'和'accompaniment'的字典
        """
        hpss = HPSSSeparator(n_fft=self.n_fft, hop_length=self.hop_length)
        separated = hpss.separate(audio_data, sr)
        
        harmonic = separated['harmonic']
        percussive = separated['percussive']
        
        vocal_separated = self.separate(harmonic, sr)
        
        vocals = vocal_separated['vocals']
        accompaniment = vocal_separated['accompaniment'] + percussive
        
        return {
            'vocals': vocals,
            'accompaniment': accompaniment
        }
