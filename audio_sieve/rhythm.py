"""
节奏检测和标注模块
功能：
1. 节拍检测（Beat Tracking）
2. 速度检测（Tempo Detection）
3. 起始点检测（Onset Detection）
4. 节奏可视化和标注
"""

import numpy as np
import librosa
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class BeatInfo:
    """节拍信息数据类"""
    time: float
    frame: int
    sample: int
    strength: float
    beat_number: int
    bar_number: int


@dataclass
class RhythmInfo:
    """节奏信息数据类"""
    tempo: float
    beats: List[BeatInfo]
    onsets: List[Tuple[float, float]]
    time_signature: Tuple[int, int]
    duration: float


class RhythmDetector:
    """节奏检测器类"""
    
    def __init__(self, hop_length: int = 512):
        """
        初始化节奏检测器
        
        Args:
            hop_length: 帧移大小
        """
        self.hop_length = hop_length
        
        self.beat_times = None
        self.beat_frames = None
        self.onset_times = None
        self.onset_strengths = None
        self.tempo = None
        self.sr = None
        
    def detect(self, audio_data: np.ndarray, sr: int, 
               time_signature: Tuple[int, int] = (4, 4),
               start_bpm: float = 120.0,
               tightness: float = 100.0) -> RhythmInfo:
        """
        检测音频的节奏信息
        
        Args:
            audio_data: 输入音频数据
            sr: 采样率
            time_signature: 拍号，默认为4/4拍
            start_bpm: 初始BPM估计值
            tightness: 节拍跟踪的严格程度
            
        Returns:
            RhythmInfo对象，包含完整的节奏信息
        """
        self.sr = sr
        
        onset_env = librosa.onset.onset_strength(
            y=audio_data,
            sr=sr,
            hop_length=self.hop_length
        )
        
        self.tempo, self.beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=self.hop_length,
            start_bpm=start_bpm,
            tightness=tightness
        )
        
        self.beat_times = librosa.frames_to_time(
            self.beat_frames,
            sr=sr,
            hop_length=self.hop_length
        )
        
        onset_frames = librosa.onset.onset_detect(
            y=audio_data,
            sr=sr,
            hop_length=self.hop_length,
            backtrack=True
        )
        
        self.onset_times = librosa.frames_to_time(
            onset_frames,
            sr=sr,
            hop_length=self.hop_length
        )
        
        self.onset_strengths = onset_env[onset_frames] if len(onset_frames) > 0 else np.array([])
        
        beat_info_list = self._create_beat_info(time_signature)
        
        duration = len(audio_data) / sr
        
        return RhythmInfo(
            tempo=float(self.tempo) if self.tempo is not None else 0.0,
            beats=beat_info_list,
            onsets=list(zip(self.onset_times, self.onset_strengths)) if len(self.onset_times) > 0 else [],
            time_signature=time_signature,
            duration=duration
        )
    
    def _create_beat_info(self, time_signature: Tuple[int, int]) -> List[BeatInfo]:
        """
        创建节拍信息列表
        
        Args:
            time_signature: 拍号（分子，分母）
            
        Returns:
            BeatInfo列表
        """
        beat_info_list = []
        
        if self.beat_times is None or len(self.beat_times) == 0:
            return beat_info_list
        
        beats_per_bar = time_signature[0]
        
        for i, beat_time in enumerate(self.beat_times):
            beat_number = (i % beats_per_bar) + 1
            bar_number = (i // beats_per_bar) + 1
            
            beat_frame = self.beat_frames[i] if self.beat_frames is not None else 0
            beat_sample = int(beat_time * self.sr) if self.sr else 0
            
            strength = self._estimate_beat_strength(i)
            
            beat_info = BeatInfo(
                time=float(beat_time),
                frame=int(beat_frame),
                sample=beat_sample,
                strength=strength,
                beat_number=beat_number,
                bar_number=bar_number
            )
            
            beat_info_list.append(beat_info)
        
        return beat_info_list
    
    def _estimate_beat_strength(self, beat_index: int) -> float:
        """
        估计节拍强度
        
        Args:
            beat_index: 节拍索引
            
        Returns:
            强度值（0-1）
        """
        if self.onset_times is None or self.beat_times is None:
            return 0.5
        
        if beat_index >= len(self.beat_times):
            return 0.5
        
        beat_time = self.beat_times[beat_index]
        
        nearest_onset_idx = np.argmin(np.abs(self.onset_times - beat_time))
        nearest_onset_time = self.onset_times[nearest_onset_idx]
        
        time_diff = abs(nearest_onset_time - beat_time)
        
        if time_diff < 0.1:
            if nearest_onset_idx < len(self.onset_strengths):
                strength = self.onset_strengths[nearest_onset_idx]
                max_strength = np.max(self.onset_strengths) if len(self.onset_strengths) > 0 else 1
                return min(1.0, strength / max_strength if max_strength > 0 else 0.5)
        
        return 0.3
    
    def get_beat_times(self) -> np.ndarray:
        """获取节拍时间点"""
        return self.beat_times
    
    def get_onset_times(self) -> np.ndarray:
        """获取起始点时间点"""
        return self.onset_times
    
    def get_tempo(self) -> float:
        """获取速度（BPM）"""
        return float(self.tempo) if self.tempo is not None else 0.0
    
    def estimate_key(self, audio_data: np.ndarray, sr: int) -> Tuple[str, str]:
        """
        估计调式（大调/小调）和调性
        
        Args:
            audio_data: 音频数据
            sr: 采样率
            
        Returns:
            (调性, 调式) 例如: ('C', 'major')
        """
        chroma = librosa.feature.chroma_cqt(y=audio_data, sr=sr)
        
        chroma_mean = np.mean(chroma, axis=1)
        
        major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 
                                  2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
        minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 
                                  2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
        
        major_profile = major_profile / np.sum(major_profile)
        minor_profile = minor_profile / np.sum(minor_profile)
        
        chroma_norm = chroma_mean / np.sum(chroma_mean) if np.sum(chroma_mean) > 0 else chroma_mean
        
        max_corr_major = -1
        max_corr_minor = -1
        best_shift_major = 0
        best_shift_minor = 0
        
        for shift in range(12):
            rolled_chroma = np.roll(chroma_norm, shift)
            
            corr_major = np.corrcoef(rolled_chroma, major_profile)[0, 1]
            if corr_major > max_corr_major:
                max_corr_major = corr_major
                best_shift_major = shift
            
            corr_minor = np.corrcoef(rolled_chroma, minor_profile)[0, 1]
            if corr_minor > max_corr_minor:
                max_corr_minor = corr_minor
                best_shift_minor = shift
        
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        if max_corr_major > max_corr_minor:
            key_note = note_names[(12 - best_shift_major) % 12]
            mode = 'major'
        else:
            key_note = note_names[(12 - best_shift_minor) % 12]
            mode = 'minor'
        
        return key_note, mode
    
    def get_rhythm_summary(self, rhythm_info: RhythmInfo) -> Dict:
        """
        获取节奏信息摘要
        
        Args:
            rhythm_info: RhythmInfo对象
            
        Returns:
            包含摘要信息的字典
        """
        num_beats = len(rhythm_info.beats)
        num_onsets = len(rhythm_info.onsets)
        
        if num_beats > 0:
            avg_beat_strength = np.mean([b.strength for b in rhythm_info.beats])
            max_beat_strength = np.max([b.strength for b in rhythm_info.beats])
        else:
            avg_beat_strength = 0
            max_beat_strength = 0
        
        return {
            'tempo_bpm': rhythm_info.tempo,
            'total_beats': num_beats,
            'total_onsets': num_onsets,
            'avg_beat_strength': avg_beat_strength,
            'max_beat_strength': max_beat_strength,
            'time_signature': f"{rhythm_info.time_signature[0]}/{rhythm_info.time_signature[1]}",
            'duration_seconds': rhythm_info.duration
        }
