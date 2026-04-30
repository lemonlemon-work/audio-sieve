"""
Audio Sieve GUI 应用
音频处理工具的桌面图形界面
"""

import os
import threading
import numpy as np
import customtkinter as ctk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from typing import Optional, Dict

from audio_sieve.audio_loader import AudioLoader
from audio_sieve.separation import HPSSSeparator, VocalSeparator
from audio_sieve.rhythm import RhythmDetector, RhythmInfo


class AudioSieveApp:
    """Audio Sieve 主应用类"""
    
    def __init__(self):
        """初始化应用"""
        self.root = ctk.CTk()
        self.root.title("Audio Sieve - 音频处理工具")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)
        
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        self.audio_loader = AudioLoader()
        self.hpss_separator = HPSSSeparator()
        self.vocal_separator = VocalSeparator()
        self.rhythm_detector = RhythmDetector()
        
        self.current_audio_path: Optional[str] = None
        self.rhythm_info: Optional[RhythmInfo] = None
        self.separated_audio: Dict[str, np.ndarray] = {}
        
        self._setup_ui()
        
    def _setup_ui(self):
        """设置UI界面"""
        self.main_frame = ctk.CTkFrame(self.root)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        self._create_top_panel()
        self._create_main_content()
        self._create_bottom_panel()
        
    def _create_top_panel(self):
        """创建顶部面板（文件操作和基本信息）"""
        self.top_frame = ctk.CTkFrame(self.main_frame)
        self.top_frame.pack(fill="x", pady=(0, 10))
        
        self.file_frame = ctk.CTkFrame(self.top_frame)
        self.file_frame.pack(side="left", fill="x", expand=True, padx=5)
        
        self.load_button = ctk.CTkButton(
            self.file_frame, 
            text="加载音频文件",
            command=self._load_audio_file,
            width=150,
            height=40
        )
        self.load_button.pack(side="left", padx=5, pady=10)
        
        self.file_label = ctk.CTkLabel(
            self.file_frame,
            text="未加载文件",
            font=ctk.CTkFont(size=12)
        )
        self.file_label.pack(side="left", padx=20, pady=10)
        
        self.info_frame = ctk.CTkFrame(self.top_frame)
        self.info_frame.pack(side="right", fill="x", padx=5)
        
        self.duration_label = ctk.CTkLabel(
            self.info_frame,
            text="时长: --:--",
            font=ctk.CTkFont(size=12)
        )
        self.duration_label.pack(side="left", padx=15, pady=10)
        
        self.sr_label = ctk.CTkLabel(
            self.info_frame,
            text="采样率: -- Hz",
            font=ctk.CTkFont(size=12)
        )
        self.sr_label.pack(side="left", padx=15, pady=10)
        
    def _create_main_content(self):
        """创建主内容区域（波形显示和控制面板）"""
        self.content_paned = ctk.CTkFrame(self.main_frame)
        self.content_paned.pack(fill="both", expand=True)
        
        self.left_panel = ctk.CTkFrame(self.content_paned, width=280)
        self.left_panel.pack(side="left", fill="y", padx=(0, 10))
        self.left_panel.pack_propagate(False)
        
        self._create_control_panel()
        
        self.right_panel = ctk.CTkFrame(self.content_paned)
        self.right_panel.pack(side="right", fill="both", expand=True)
        
        self._create_waveform_panel()
        
    def _create_control_panel(self):
        """创建控制面板"""
        control_title = ctk.CTkLabel(
            self.left_panel,
            text="处理功能",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        control_title.pack(pady=(10, 20))
        
        self.separation_tabview = ctk.CTkTabview(self.left_panel, width=260)
        self.separation_tabview.pack(fill="x", padx=5, pady=5)
        
        self.hpss_tab = self.separation_tabview.add("HPSS分离")
        self.vocal_tab = self.separation_tabview.add("人声分离")
        self.rhythm_tab = self.separation_tabview.add("节奏检测")
        
        self._setup_hpss_tab()
        self._setup_vocal_tab()
        self._setup_rhythm_tab()
        
        self.progress_frame = ctk.CTkFrame(self.left_panel)
        self.progress_frame.pack(fill="x", padx=5, pady=20)
        
        self.progress_label = ctk.CTkLabel(
            self.progress_frame,
            text="就绪",
            font=ctk.CTkFont(size=11)
        )
        self.progress_label.pack(pady=(5, 0))
        
        self.progress_bar = ctk.CTkProgressBar(self.progress_frame, width=240)
        self.progress_bar.pack(pady=10)
        self.progress_bar.set(0)
        
    def _setup_hpss_tab(self):
        """设置HPSS分离标签页"""
        params_frame = ctk.CTkFrame(self.hpss_tab)
        params_frame.pack(fill="x", padx=5, pady=10)
        
        ctk.CTkLabel(params_frame, text="FFT窗口大小:").pack(anchor="w", pady=(5, 0))
        self.hpss_nfft_var = ctk.StringVar(value="2048")
        ctk.CTkEntry(
            params_frame,
            textvariable=self.hpss_nfft_var,
            width=100
        ).pack(anchor="w", pady=(0, 5))
        
        ctk.CTkLabel(params_frame, text="中值滤波核大小:").pack(anchor="w", pady=(5, 0))
        self.hpss_kernel_var = ctk.StringVar(value="31")
        ctk.CTkEntry(
            params_frame,
            textvariable=self.hpss_kernel_var,
            width=100
        ).pack(anchor="w", pady=(0, 5))
        
        self.hpss_separate_button = ctk.CTkButton(
            self.hpss_tab,
            text="执行HPSS分离",
            command=self._run_hpss_separation,
            height=40
        )
        self.hpss_separate_button.pack(fill="x", padx=10, pady=20)
        
        self.hpss_play_frame = ctk.CTkFrame(self.hpss_tab)
        self.hpss_play_frame.pack(fill="x", padx=5, pady=5)
        
        self.play_harmonic_button = ctk.CTkButton(
            self.hpss_play_frame,
            text="播放谐波",
            command=lambda: self._play_separated('harmonic'),
            state="disabled"
        )
        self.play_harmonic_button.pack(side="left", padx=5, pady=5)
        
        self.play_percussive_button = ctk.CTkButton(
            self.hpss_play_frame,
            text="播放打击乐",
            command=lambda: self._play_separated('percussive'),
            state="disabled"
        )
        self.play_percussive_button.pack(side="left", padx=5, pady=5)
        
    def _setup_vocal_tab(self):
        """设置人声分离标签页"""
        params_frame = ctk.CTkFrame(self.vocal_tab)
        params_frame.pack(fill="x", padx=5, pady=10)
        
        ctk.CTkLabel(params_frame, text="人声频率范围:").pack(anchor="w", pady=(5, 0))
        
        freq_frame = ctk.CTkFrame(params_frame)
        freq_frame.pack(fill="x", pady=5)
        
        self.vocal_min_var = ctk.StringVar(value="80")
        ctk.CTkEntry(
            freq_frame,
            textvariable=self.vocal_min_var,
            width=60
        ).pack(side="left", padx=5)
        
        ctk.CTkLabel(freq_frame, text="Hz - ").pack(side="left")
        
        self.vocal_max_var = ctk.StringVar(value="1100")
        ctk.CTkEntry(
            freq_frame,
            textvariable=self.vocal_max_var,
            width=60
        ).pack(side="left", padx=5)
        
        ctk.CTkLabel(freq_frame, text="Hz").pack(side="left")
        
        self.use_hpss_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            params_frame,
            text="结合HPSS分离（推荐）",
            variable=self.use_hpss_var
        ).pack(anchor="w", pady=10)
        
        self.vocal_separate_button = ctk.CTkButton(
            self.vocal_tab,
            text="执行人声分离",
            command=self._run_vocal_separation,
            height=40
        )
        self.vocal_separate_button.pack(fill="x", padx=10, pady=20)
        
        self.vocal_play_frame = ctk.CTkFrame(self.vocal_tab)
        self.vocal_play_frame.pack(fill="x", padx=5, pady=5)
        
        self.play_vocals_button = ctk.CTkButton(
            self.vocal_play_frame,
            text="播放人声",
            command=lambda: self._play_separated('vocals'),
            state="disabled"
        )
        self.play_vocals_button.pack(side="left", padx=5, pady=5)
        
        self.play_accompaniment_button = ctk.CTkButton(
            self.vocal_play_frame,
            text="播放伴奏",
            command=lambda: self._play_separated('accompaniment'),
            state="disabled"
        )
        self.play_accompaniment_button.pack(side="left", padx=5, pady=5)
        
    def _setup_rhythm_tab(self):
        """设置节奏检测标签页"""
        params_frame = ctk.CTkFrame(self.rhythm_tab)
        params_frame.pack(fill="x", padx=5, pady=10)
        
        ctk.CTkLabel(params_frame, text="初始BPM估计:").pack(anchor="w", pady=(5, 0))
        self.initial_bpm_var = ctk.StringVar(value="120")
        ctk.CTkEntry(
            params_frame,
            textvariable=self.initial_bpm_var,
            width=100
        ).pack(anchor="w", pady=(0, 5))
        
        ctk.CTkLabel(params_frame, text="拍号:").pack(anchor="w", pady=(5, 0))
        time_sig_frame = ctk.CTkFrame(params_frame)
        time_sig_frame.pack(fill="x", pady=5)
        
        self.beats_per_bar_var = ctk.StringVar(value="4")
        ctk.CTkEntry(
            time_sig_frame,
            textvariable=self.beats_per_bar_var,
            width=40
        ).pack(side="left", padx=5)
        
        ctk.CTkLabel(time_sig_frame, text="/ 4").pack(side="left")
        
        self.rhythm_detect_button = ctk.CTkButton(
            self.rhythm_tab,
            text="检测节奏",
            command=self._run_rhythm_detection,
            height=40
        )
        self.rhythm_detect_button.pack(fill="x", padx=10, pady=20)
        
        self.rhythm_info_frame = ctk.CTkFrame(self.rhythm_tab)
        self.rhythm_info_frame.pack(fill="x", padx=5, pady=5)
        
        self.tempo_label = ctk.CTkLabel(
            self.rhythm_info_frame,
            text="速度: -- BPM",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.tempo_label.pack(anchor="w", pady=5)
        
        self.beats_label = ctk.CTkLabel(
            self.rhythm_info_frame,
            text="节拍数: --",
            font=ctk.CTkFont(size=11)
        )
        self.beats_label.pack(anchor="w", pady=5)
        
        self.onsets_label = ctk.CTkLabel(
            self.rhythm_info_frame,
            text="起始点: --",
            font=ctk.CTkFont(size=11)
        )
        self.onsets_label.pack(anchor="w", pady=5)
        
    def _create_waveform_panel(self):
        """创建波形显示面板"""
        self.waveform_tabview = ctk.CTkTabview(self.right_panel)
        self.waveform_tabview.pack(fill="both", expand=True)
        
        self.original_tab = self.waveform_tabview.add("原始波形")
        self.hpss_result_tab = self.waveform_tabview.add("HPSS结果")
        self.vocal_result_tab = self.waveform_tabview.add("人声分离结果")
        self.rhythm_tab = self.waveform_tabview.add("节奏标注")
        
        self._setup_waveform_axes()
        
    def _setup_waveform_axes(self):
        """设置波形图坐标轴"""
        self.original_fig = Figure(figsize=(8, 4), dpi=100, facecolor='#2b2b2b')
        self.original_ax = self.original_fig.add_subplot(111)
        self.original_ax.set_facecolor('#1e1e1e')
        self.original_ax.tick_params(colors='white')
        self.original_ax.spines['bottom'].set_color('white')
        self.original_ax.spines['top'].set_color('white')
        self.original_ax.spines['left'].set_color('white')
        self.original_ax.spines['right'].set_color('white')
        self.original_fig.tight_layout()
        
        self.original_canvas = FigureCanvasTkAgg(self.original_fig, master=self.original_tab)
        self.original_canvas.draw()
        self.original_canvas.get_tk_widget().pack(fill="both", expand=True)
        
        self.hpss_fig = Figure(figsize=(8, 5), dpi=100, facecolor='#2b2b2b')
        self.hpss_ax1 = self.hpss_fig.add_subplot(211)
        self.hpss_ax2 = self.hpss_fig.add_subplot(212)
        
        for ax in [self.hpss_ax1, self.hpss_ax2]:
            ax.set_facecolor('#1e1e1e')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('white')
        
        self.hpss_ax1.set_title('谐波成分 (Harmonic)', color='white', fontsize=10)
        self.hpss_ax2.set_title('打击乐成分 (Percussive)', color='white', fontsize=10)
        self.hpss_fig.tight_layout()
        
        self.hpss_canvas = FigureCanvasTkAgg(self.hpss_fig, master=self.hpss_result_tab)
        self.hpss_canvas.draw()
        self.hpss_canvas.get_tk_widget().pack(fill="both", expand=True)
        
        self.vocal_fig = Figure(figsize=(8, 5), dpi=100, facecolor='#2b2b2b')
        self.vocal_ax1 = self.vocal_fig.add_subplot(211)
        self.vocal_ax2 = self.vocal_fig.add_subplot(212)
        
        for ax in [self.vocal_ax1, self.vocal_ax2]:
            ax.set_facecolor('#1e1e1e')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('white')
        
        self.vocal_ax1.set_title('人声 (Vocals)', color='white', fontsize=10)
        self.vocal_ax2.set_title('伴奏 (Accompaniment)', color='white', fontsize=10)
        self.vocal_fig.tight_layout()
        
        self.vocal_canvas = FigureCanvasTkAgg(self.vocal_fig, master=self.vocal_result_tab)
        self.vocal_canvas.draw()
        self.vocal_canvas.get_tk_widget().pack(fill="both", expand=True)
        
        self.rhythm_fig = Figure(figsize=(8, 4), dpi=100, facecolor='#2b2b2b')
        self.rhythm_ax = self.rhythm_fig.add_subplot(111)
        self.rhythm_ax.set_facecolor('#1e1e1e')
        self.rhythm_ax.tick_params(colors='white')
        for spine in self.rhythm_ax.spines.values():
            spine.set_color('white')
        self.rhythm_fig.tight_layout()
        
        self.rhythm_canvas = FigureCanvasTkAgg(self.rhythm_fig, master=self.rhythm_tab)
        self.rhythm_canvas.draw()
        self.rhythm_canvas.get_tk_widget().pack(fill="both", expand=True)
        
    def _create_bottom_panel(self):
        """创建底部面板（保存按钮等）"""
        self.bottom_frame = ctk.CTkFrame(self.main_frame)
        self.bottom_frame.pack(fill="x", pady=(10, 0))
        
        self.save_frame = ctk.CTkFrame(self.bottom_frame)
        self.save_frame.pack(side="left")
        
        self.save_hpss_button = ctk.CTkButton(
            self.save_frame,
            text="保存HPSS分离结果",
            command=lambda: self._save_results('hpss'),
            state="disabled",
            width=180
        )
        self.save_hpss_button.pack(side="left", padx=5, pady=10)
        
        self.save_vocal_button = ctk.CTkButton(
            self.save_frame,
            text="保存人声分离结果",
            command=lambda: self._save_results('vocal'),
            state="disabled",
            width=180
        )
        self.save_vocal_button.pack(side="left", padx=5, pady=10)
        
        self.save_rhythm_button = ctk.CTkButton(
            self.save_frame,
            text="保存节奏标注",
            command=self._save_rhythm_annotation,
            state="disabled",
            width=150
        )
        self.save_rhythm_button.pack(side="left", padx=5, pady=10)
        
        self.status_frame = ctk.CTkFrame(self.bottom_frame)
        self.status_frame.pack(side="right")
        
        self.status_label = ctk.CTkLabel(
            self.status_frame,
            text="就绪",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.status_label.pack(padx=20, pady=10)
        
    def _load_audio_file(self):
        """加载音频文件"""
        file_path = filedialog.askopenfilename(
            title="选择音频文件",
            filetypes=[
                ("音频文件", "*.wav *.mp3 *.flac *.ogg *.m4a"),
                ("所有文件", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        self._update_status("正在加载音频...", "processing")
        self.progress_bar.set(0)
        
        def load_thread():
            try:
                if self.audio_loader.load(file_path):
                    self.current_audio_path = file_path
                    self.root.after(0, self._on_audio_loaded)
                else:
                    self.root.after(0, lambda: self._update_status("加载失败", "error"))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("错误", f"加载失败: {str(e)}"))
                self.root.after(0, lambda: self._update_status("加载失败", "error"))
        
        threading.Thread(target=load_thread, daemon=True).start()
        
    def _on_audio_loaded(self):
        """音频加载完成后的处理"""
        file_info = self.audio_loader.get_file_info()
        
        self.file_label.configure(text=file_info['file_name'])
        
        minutes = int(file_info['duration'] // 60)
        seconds = int(file_info['duration'] % 60)
        self.duration_label.configure(text=f"时长: {minutes:02d}:{seconds:02d}")
        self.sr_label.configure(text=f"采样率: {file_info['sample_rate']} Hz")
        
        self._plot_original_waveform()
        
        self._reset_separated_data()
        
        self._update_status("音频加载完成", "success")
        self.progress_bar.set(1.0)
        
    def _plot_original_waveform(self):
        """绘制原始波形"""
        audio_data = self.audio_loader.get_audio_data()
        sr = self.audio_loader.get_sample_rate()
        
        if audio_data is None:
            return
        
        self.original_ax.clear()
        
        times = np.linspace(0, len(audio_data) / sr, len(audio_data))
        
        display_step = max(1, len(audio_data) // 100000)
        display_times = times[::display_step]
        display_data = audio_data[::display_step]
        
        self.original_ax.plot(display_times, display_data, color='#4a9eff', linewidth=0.5)
        self.original_ax.set_xlabel('时间 (秒)', color='white')
        self.original_ax.set_ylabel('振幅', color='white')
        self.original_ax.set_title('原始音频波形', color='white')
        self.original_ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        
        self.original_fig.tight_layout()
        self.original_canvas.draw()
        
    def _reset_separated_data(self):
        """重置分离数据"""
        self.separated_audio = {}
        self.rhythm_info = None
        
        self.play_harmonic_button.configure(state="disabled")
        self.play_percussive_button.configure(state="disabled")
        self.play_vocals_button.configure(state="disabled")
        self.play_accompaniment_button.configure(state="disabled")
        
        self.save_hpss_button.configure(state="disabled")
        self.save_vocal_button.configure(state="disabled")
        self.save_rhythm_button.configure(state="disabled")
        
        self.tempo_label.configure(text="速度: -- BPM")
        self.beats_label.configure(text="节拍数: --")
        self.onsets_label.configure(text="起始点: --")
        
    def _run_hpss_separation(self):
        """运行HPSS分离"""
        if self.audio_loader.get_audio_data() is None:
            messagebox.showwarning("警告", "请先加载音频文件")
            return
        
        self._update_status("正在执行HPSS分离...", "processing")
        self.progress_bar.set(0.2)
        
        def separation_thread():
            try:
                n_fft = int(self.hpss_nfft_var.get())
                kernel_size = int(self.hpss_kernel_var.get())
                
                separator = HPSSSeparator(n_fft=n_fft)
                result = separator.separate(
                    self.audio_loader.get_audio_data(),
                    self.audio_loader.get_sample_rate(),
                    kernel_size=kernel_size
                )
                
                self.separated_audio['harmonic'] = result['harmonic']
                self.separated_audio['percussive'] = result['percussive']
                
                metrics = separator.get_separation_metrics()
                
                self.root.after(0, lambda: self._on_hpss_complete(metrics))
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("错误", f"分离失败: {str(e)}"))
                self.root.after(0, lambda: self._update_status("分离失败", "error"))
        
        threading.Thread(target=separation_thread, daemon=True).start()
        
    def _on_hpss_complete(self, metrics: dict):
        """HPSS分离完成"""
        self._plot_hpss_results()
        
        self.play_harmonic_button.configure(state="normal")
        self.play_percussive_button.configure(state="normal")
        self.save_hpss_button.configure(state="normal")
        
        self.progress_bar.set(1.0)
        self._update_status(f"HPSS分离完成 - 谐波占比: {metrics['harmonic_ratio']:.1%}", "success")
        
    def _plot_hpss_results(self):
        """绘制HPSS分离结果"""
        harmonic = self.separated_audio.get('harmonic')
        percussive = self.separated_audio.get('percussive')
        
        if harmonic is None or percussive is None:
            return
        
        sr = self.audio_loader.get_sample_rate()
        
        self.hpss_ax1.clear()
        self.hpss_ax2.clear()
        
        times_h = np.linspace(0, len(harmonic) / sr, len(harmonic))
        times_p = np.linspace(0, len(percussive) / sr, len(percussive))
        
        display_step = max(1, len(harmonic) // 50000)
        
        self.hpss_ax1.plot(times_h[::display_step], harmonic[::display_step], 
                           color='#00ff88', linewidth=0.5)
        self.hpss_ax1.set_title('谐波成分 (Harmonic) - 人声、弦乐等持续性声音', color='white', fontsize=10)
        self.hpss_ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        
        self.hpss_ax2.plot(times_p[::display_step], percussive[::display_step], 
                           color='#ff6b6b', linewidth=0.5)
        self.hpss_ax2.set_title('打击乐成分 (Percussive) - 鼓、打击乐器等瞬时声音', color='white', fontsize=10)
        self.hpss_ax2.set_xlabel('时间 (秒)', color='white')
        self.hpss_ax2.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        
        self.hpss_fig.tight_layout()
        self.hpss_canvas.draw()
        
    def _run_vocal_separation(self):
        """运行人声分离"""
        if self.audio_loader.get_audio_data() is None:
            messagebox.showwarning("警告", "请先加载音频文件")
            return
        
        self._update_status("正在执行人声分离...", "processing")
        self.progress_bar.set(0.2)
        
        def separation_thread():
            try:
                freq_min = int(self.vocal_min_var.get())
                freq_max = int(self.vocal_max_var.get())
                use_hpss = self.use_hpss_var.get()
                
                separator = VocalSeparator()
                
                if use_hpss:
                    result = separator.separate_with_hpss(
                        self.audio_loader.get_audio_data(),
                        self.audio_loader.get_sample_rate()
                    )
                else:
                    result = separator.separate(
                        self.audio_loader.get_audio_data(),
                        self.audio_loader.get_sample_rate(),
                        freq_min=freq_min,
                        freq_max=freq_max
                    )
                
                self.separated_audio['vocals'] = result['vocals']
                self.separated_audio['accompaniment'] = result['accompaniment']
                
                self.root.after(0, self._on_vocal_complete)
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("错误", f"分离失败: {str(e)}"))
                self.root.after(0, lambda: self._update_status("分离失败", "error"))
        
        threading.Thread(target=separation_thread, daemon=True).start()
        
    def _on_vocal_complete(self):
        """人声分离完成"""
        self._plot_vocal_results()
        
        self.play_vocals_button.configure(state="normal")
        self.play_accompaniment_button.configure(state="normal")
        self.save_vocal_button.configure(state="normal")
        
        self.progress_bar.set(1.0)
        self._update_status("人声分离完成", "success")
        
    def _plot_vocal_results(self):
        """绘制人声分离结果"""
        vocals = self.separated_audio.get('vocals')
        accompaniment = self.separated_audio.get('accompaniment')
        
        if vocals is None or accompaniment is None:
            return
        
        sr = self.audio_loader.get_sample_rate()
        
        self.vocal_ax1.clear()
        self.vocal_ax2.clear()
        
        times_v = np.linspace(0, len(vocals) / sr, len(vocals))
        times_a = np.linspace(0, len(accompaniment) / sr, len(accompaniment))
        
        display_step = max(1, len(vocals) // 50000)
        
        self.vocal_ax1.plot(times_v[::display_step], vocals[::display_step], 
                            color='#ff9f43', linewidth=0.5)
        self.vocal_ax1.set_title('人声 (Vocals)', color='white', fontsize=10)
        self.vocal_ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        
        self.vocal_ax2.plot(times_a[::display_step], accompaniment[::display_step], 
                            color='#a55eea', linewidth=0.5)
        self.vocal_ax2.set_title('伴奏 (Accompaniment)', color='white', fontsize=10)
        self.vocal_ax2.set_xlabel('时间 (秒)', color='white')
        self.vocal_ax2.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        
        self.vocal_fig.tight_layout()
        self.vocal_canvas.draw()
        
    def _run_rhythm_detection(self):
        """运行节奏检测"""
        if self.audio_loader.get_audio_data() is None:
            messagebox.showwarning("警告", "请先加载音频文件")
            return
        
        self._update_status("正在检测节奏...", "processing")
        self.progress_bar.set(0.2)
        
        def detection_thread():
            try:
                initial_bpm = float(self.initial_bpm_var.get())
                beats_per_bar = int(self.beats_per_bar_var.get())
                
                detector = RhythmDetector()
                self.rhythm_info = detector.detect(
                    self.audio_loader.get_audio_data(),
                    self.audio_loader.get_sample_rate(),
                    time_signature=(beats_per_bar, 4),
                    start_bpm=initial_bpm
                )
                
                self.root.after(0, self._on_rhythm_complete)
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("错误", f"检测失败: {str(e)}"))
                self.root.after(0, lambda: self._update_status("检测失败", "error"))
        
        threading.Thread(target=detection_thread, daemon=True).start()
        
    def _on_rhythm_complete(self):
        """节奏检测完成"""
        if self.rhythm_info is None:
            return
        
        self.tempo_label.configure(text=f"速度: {self.rhythm_info.tempo:.1f} BPM")
        self.beats_label.configure(text=f"节拍数: {len(self.rhythm_info.beats)}")
        self.onsets_label.configure(text=f"起始点: {len(self.rhythm_info.onsets)}")
        
        self._plot_rhythm_annotation()
        
        self.save_rhythm_button.configure(state="normal")
        
        self.progress_bar.set(1.0)
        self._update_status(f"节奏检测完成 - 速度: {self.rhythm_info.tempo:.1f} BPM", "success")
        
    def _plot_rhythm_annotation(self):
        """绘制节奏标注"""
        audio_data = self.audio_loader.get_audio_data()
        sr = self.audio_loader.get_sample_rate()
        
        if audio_data is None or self.rhythm_info is None:
            return
        
        self.rhythm_ax.clear()
        
        times = np.linspace(0, len(audio_data) / sr, len(audio_data))
        display_step = max(1, len(audio_data) // 50000)
        
        self.rhythm_ax.plot(times[::display_step], audio_data[::display_step], 
                            color='#4a9eff', linewidth=0.5, alpha=0.7)
        
        beat_times = [b.time for b in self.rhythm_info.beats]
        beat_strengths = [b.strength for b in self.rhythm_info.beats]
        
        for i, beat_time in enumerate(beat_times):
            beat_number = self.rhythm_info.beats[i].beat_number
            strength = beat_strengths[i]
            
            if beat_number == 1:
                color = '#ff6b6b'
                linewidth = 2
            else:
                color = '#ffd93d'
                linewidth = 1
            
            alpha = 0.4 + 0.5 * strength
            self.rhythm_ax.axvline(x=beat_time, color=color, linewidth=linewidth, alpha=alpha)
            
            if i % 4 == 0:
                self.rhythm_ax.text(beat_time, 0.95, f"{beat_number}", 
                                    color='white', fontsize=8, ha='center', va='top')
        
        for onset_time, onset_strength in self.rhythm_info.onsets:
            self.rhythm_ax.axvline(x=onset_time, color='#00ff88', linewidth=0.5, alpha=0.3)
        
        self.rhythm_ax.set_xlabel('时间 (秒)', color='white')
        self.rhythm_ax.set_ylabel('振幅', color='white')
        self.rhythm_ax.set_title(f'节奏标注 - 速度: {self.rhythm_info.tempo:.1f} BPM', color='white')
        self.rhythm_ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        
        self.rhythm_fig.tight_layout()
        self.rhythm_canvas.draw()
        
    def _play_separated(self, key: str):
        """播放分离后的音频（简单的提示，实际播放需要额外库）"""
        if key not in self.separated_audio:
            messagebox.showinfo("提示", f"没有找到{key}音频数据")
            return
        
        messagebox.showinfo("播放功能", 
            f"准备播放: {key}\n\n"
            f"提示：本版本使用简单的音频处理。\n"
            f"如需完整播放功能，可安装 sounddevice 库:\n"
            f"pip install sounddevice")
        
    def _save_results(self, result_type: str):
        """保存分离结果"""
        if result_type == 'hpss':
            keys = ['harmonic', 'percussive']
            names = ['harmonic', 'percussive']
        elif result_type == 'vocal':
            keys = ['vocals', 'accompaniment']
            names = ['vocals', 'accompaniment']
        else:
            return
        
        for key in keys:
            if key not in self.separated_audio:
                messagebox.showwarning("警告", f"没有找到{key}音频数据")
                return
        
        output_dir = filedialog.askdirectory(title="选择输出目录")
        if not output_dir:
            return
        
        try:
            base_name = os.path.splitext(os.path.basename(self.current_audio_path))[0]
            sr = self.audio_loader.get_sample_rate()
            
            for key, name in zip(keys, names):
                output_path = os.path.join(output_dir, f"{base_name}_{name}.wav")
                self.audio_loader.save_audio(
                    self.separated_audio[key],
                    output_path,
                    sr
                )
            
            self._update_status(f"保存成功: {output_dir}", "success")
            messagebox.showinfo("成功", f"文件已保存到:\n{output_dir}")
            
        except Exception as e:
            messagebox.showerror("错误", f"保存失败: {str(e)}")
            
    def _save_rhythm_annotation(self):
        """保存节奏标注"""
        if self.rhythm_info is None:
            messagebox.showwarning("警告", "没有节奏数据")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存节奏标注",
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write("Audio Sieve - 节奏标注报告\n")
                f.write("=" * 60 + "\n\n")
                
                f.write(f"文件: {os.path.basename(self.current_audio_path)}\n")
                f.write(f"时长: {self.rhythm_info.duration:.2f} 秒\n")
                f.write(f"速度: {self.rhythm_info.tempo:.1f} BPM\n")
                f.write(f"拍号: {self.rhythm_info.time_signature[0]}/{self.rhythm_info.time_signature[1]}\n")
                f.write(f"总节拍数: {len(self.rhythm_info.beats)}\n")
                f.write(f"起始点数: {len(self.rhythm_info.onsets)}\n\n")
                
                f.write("-" * 60 + "\n")
                f.write("节拍详情\n")
                f.write("-" * 60 + "\n")
                f.write(f"{'序号':<6} {'时间(秒)':<12} {'小节':<8} {'节拍':<8} {'强度':<10}\n")
                f.write("-" * 60 + "\n")
                
                for i, beat in enumerate(self.rhythm_info.beats):
                    f.write(f"{i+1:<6} {beat.time:<12.3f} {beat.bar_number:<8} "
                           f"{beat.beat_number:<8} {beat.strength:<10.3f}\n")
                
                f.write("\n" + "-" * 60 + "\n")
                f.write("起始点详情\n")
                f.write("-" * 60 + "\n")
                
                for i, (onset_time, onset_strength) in enumerate(self.rhythm_info.onsets):
                    f.write(f"{i+1:<6} {onset_time:<12.3f} {onset_strength:<10.3f}\n")
                
                f.write("\n" + "=" * 60 + "\n")
            
            self._update_status(f"节奏标注已保存: {file_path}", "success")
            messagebox.showinfo("成功", f"节奏标注已保存到:\n{file_path}")
            
        except Exception as e:
            messagebox.showerror("错误", f"保存失败: {str(e)}")
            
    def _update_status(self, message: str, status_type: str = "info"):
        """更新状态显示"""
        colors = {
            "info": "gray",
            "processing": "#4a9eff",
            "success": "#00ff88",
            "error": "#ff6b6b"
        }
        
        self.status_label.configure(text=message, text_color=colors.get(status_type, "gray"))
        self.progress_label.configure(text=message)
        
    def run(self):
        """运行应用"""
        self.root.mainloop()


def main():
    """主函数"""
    app = AudioSieveApp()
    app.run()


if __name__ == "__main__":
    main()
