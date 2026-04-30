import customtkinter as ctk  # Нова бібліотека для красивого UI
from tkinter import filedialog, messagebox
import tkinter as tk
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
from collections import deque, Counter
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import threading
import os
import seaborn as sns 
import random

# ================= ЛОГІКА ПРОГРАМИ (BACKEND - БЕЗ ЗМІН) =================

class FootballAnalysisLogic:
    def __init__(self, update_log_callback):
        self.update_log = update_log_callback
        self.stop_event = False
        # Шлях до моделі (переконайтеся, що файл існує)
        self.MODEL_PATH = 'runs/detect/football_pro_2k_fixed/weights/best.pt'
        
        # Дистанція (твої налаштування)
        self.POSSESSION_DISTANCE = 60 
        
        # КОЛЬОРИ
        self.COLOR_UKR = (0, 255, 255)    # Жовтий
        self.COLOR_ISL = (235, 206, 135)  # Блакитний
        self.COLOR_REF = (0, 0, 0)        # Чорний
        
        self.PLOT_UKR = '#FFD700'
        self.PLOT_ISL = '#00FFFF'
        self.COLOR_TEXT_DIM = (160, 160, 160)

        # Статуси
        self.STATUS_ATTACK = (0, 255, 0)      
        self.STATUS_DEFEND = (0, 0, 255)      
        self.STATUS_DANGER = (0, 0, 180)      
        self.STATUS_GOAL   = (0, 255, 150)    
        self.STATUS_BUILD  = (255, 215, 0)    # Золотий (РОЗІГРАШ)
        self.STATUS_PRESS  = (255, 140, 0)    # Помаранчевий (ПРЕСИНГ)
        self.STATUS_NEUTRAL= (180, 180, 180)  
        
        self.role_history = {} 

    def get_dominant_color(self, img_crop):
        hsv = cv2.cvtColor(img_crop, cv2.COLOR_BGR2HSV)
        h_shape, w_shape, _ = img_crop.shape
        shirt_crop = hsv[int(h_shape*0.1):int(h_shape*0.5), int(w_shape*0.25):int(w_shape*0.75)]
        
        if shirt_crop.size == 0: return 'referee'

        # Україна
        lower_yellow = np.array([18, 130, 150])
        upper_yellow = np.array([35, 255, 255])
        mask_ukr = cv2.inRange(shirt_crop, lower_yellow, upper_yellow)
        ukr_pixels = np.count_nonzero(mask_ukr)
        
        # Ісландія
        lower_blue = np.array([100, 60, 40])
        upper_blue = np.array([130, 255, 255])
        mask_isl = cv2.inRange(shirt_crop, lower_blue, upper_blue)
        isl_pixels = np.count_nonzero(mask_isl)

        total_pixels = shirt_crop.shape[0] * shirt_crop.shape[1]
        
        if ukr_pixels > total_pixels * 0.03: return 'team1'
        if isl_pixels > total_pixels * 0.03: return 'team2'
        return 'referee'

    def resolve_role_smoothly(self, tracker_id, current_role):
        if tracker_id == -1: return current_role 
        if tracker_id not in self.role_history:
            self.role_history[tracker_id] = deque(maxlen=20) 
        
        self.role_history[tracker_id].append(current_role)
        most_common = Counter(self.role_history[tracker_id]).most_common(1)[0][0]
        return most_common
    
    def get_status_color(self, text):
        if "АТАКА" in text: return self.STATUS_ATTACK
        if "ОБОРОНА" in text: return self.STATUS_DEFEND
        if "РОЗІГРАШ" in text: return self.STATUS_BUILD 
        if "ПРЕСИНГ" in text: return self.STATUS_PRESS
        if "БОРОТЬБА" in text: return self.STATUS_NEUTRAL
        return self.STATUS_NEUTRAL

    def run_analysis(self, video_path, is_second_half, attack_direction, need_heatmap):
        self.update_log(f"🚀 Запуск аналізу: {os.path.basename(video_path)}")
        self.update_log(f"⚔️ Атака України: {'ВПРАВО 🡆' if attack_direction == 'right' else 'ВЛІВО 🡄'}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.update_log("❌ Помилка: Не вдалося відкрити відео!")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        output_filename = f"result_{os.path.basename(video_path)}"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
        
        model = YOLO(self.MODEL_PATH)
        tracker = sv.ByteTrack()
        
        stats = {'ukr_poss': 0, 'isl_poss': 0, 'ukr_passes': 0, 'isl_passes': 0, 'pressure_history': [], 'pressure_text': "РІВНОВАГА"}
        heatmap_data = {'team1': [], 'team2': []}
        
        phase_history = deque(["БОРОТЬБА"] * 12, maxlen=12)
        ukr_status_history = deque(["НЕЙТРАЛЬНО"] * 12, maxlen=12)
        isl_status_history = deque(["НЕЙТРАЛЬНО"] * 12, maxlen=12)
        
        last_holder_id = None
        last_holder_team = None 
        pass_cooldown = 0
        frame_count = 0
        
        LIMIT_TOP = height * 0.33      
        LIMIT_BOTTOM = height * 0.95   
        
        try:
            font_bold = ImageFont.truetype("arialbd.ttf", 36)
            font_main = ImageFont.truetype("arial.ttf", 32)
            font_small = ImageFont.truetype("arial.ttf", 18)
        except:
            font_bold = ImageFont.load_default(); font_main = font_bold; font_small = font_bold

        while True:
            if self.stop_event: break
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1

            results = model(frame, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)
            detections = tracker.update_with_detections(detections)

            ball_pos = None
            players = [] 

            for i, class_id in enumerate(detections.class_id):
                x1, y1, x2, y2 = map(int, detections.xyxy[i])
                cx, cy = int((x1+x2)/2), int((y1+y2)/2)
                t_id = detections.tracker_id[i] if detections.tracker_id is not None else -1
                
                box_w = x2 - x1
                box_h = y2 - y1

                if class_id == 1: 
                    if y2 < LIMIT_TOP: continue      
                    if y2 > LIMIT_BOTTOM: continue   
                    if box_h < height * 0.03: continue 
                    if box_h > height * 0.45: continue 
                    if box_w > box_h * 0.9: continue   

                if class_id == 0:
                    ball_pos = (cx, cy)
                elif class_id == 1:
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        raw_role = self.get_dominant_color(crop)
                        final_role = self.resolve_role_smoothly(t_id, raw_role)
                        
                        if final_role == 'team1': col, lbl = self.COLOR_UKR, "UKR"
                        elif final_role == 'team2': col, lbl = self.COLOR_ISL, "ISL"
                        else: col, lbl = self.COLOR_REF, "REF"
                        
                        if final_role == 'referee':
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,0,0), 1)
                        else:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                            (w_text, h_text), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                            cv2.rectangle(frame, (x1, y1 - 20), (x1 + w_text + 4, y1), col, -1)
                            cv2.putText(frame, lbl, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

                        if final_role in ['team1', 'team2']:
                            players.append({'id': t_id, 'pos': (cx, y2), 'role': final_role})
                            if need_heatmap and frame_count % 2 == 0:
                                heatmap_data[final_role].append((cx, height - cy))

            # Володіння
            active_p = None
            min_d = float('inf')
            if ball_pos:
                for p in players:
                    d = np.linalg.norm(np.array(ball_pos) - np.array(p['pos']))
                    if d < min_d: min_d = d; active_p = p
                
                if active_p and min_d < self.POSSESSION_DISTANCE:
                    cur_team = active_p['role']
                    last_holder_team = cur_team
                    if pass_cooldown == 0 and last_holder_id is not None and active_p['id'] != last_holder_id:
                         if cur_team == 'team1': stats['ukr_passes'] += 1
                         else: stats['isl_passes'] += 1
                         pass_cooldown = 20
                    last_holder_id = active_p['id']
                cv2.circle(frame, ball_pos, 7, (0,0,255), -1)

            if last_holder_team == 'team1': stats['ukr_poss'] += 1
            elif last_holder_team == 'team2': stats['isl_poss'] += 1
            if pass_cooldown > 0: pass_cooldown -= 1

            # Статус тиску
            ukr_c = len([p for p in players if p['role'] == 'team1'])
            isl_c = len([p for p in players if p['role'] == 'team2'])
            
            p_val = 0
            if ukr_c > isl_c + 1: stats['pressure_text'] = "ЧИСЕЛЬНА ПЕРЕВАГА (UKR)"; p_val = 1
            elif isl_c > ukr_c + 1: stats['pressure_text'] = "ЧИСЕЛЬНА ПЕРЕВАГА (ISL)"; p_val = -1
            else: stats['pressure_text'] = "РІВНОВАГА"
            stats['pressure_history'].append(p_val + random.uniform(-0.1, 0.1))

            # === СИМЕТРИЧНА ЛОГІКА (АТАКА/ОБОРОНА/РОЗІГРАШ/ПРЕСИНГ) ===
            if ball_pos:
                bx = ball_pos[0]
                z1, z2, z3, z4 = width*0.18, width*0.45, width*0.55, width*0.82
                
                raw_phase = "БОРОТЬБА"
                st_ukr = "БОРОТЬБА"
                st_isl = "БОРОТЬБА"

                current_logic = 'left' if attack_direction == 'right' else 'right'

                if current_logic == "right": 
                    # Атака ВПРАВО (->)
                    if bx > z4: 
                        if last_holder_team == 'team2': raw_phase="ІСЛАНДІЯ: РОЗІГРАШ"; st_isl="РОЗІГРАШ"; st_ukr="ПРЕСИНГ"
                        else: raw_phase="УКРАЇНА: АТАКА"; st_ukr="АТАКА"; st_isl="ОБОРОНА"
                    elif bx < z1: 
                        if last_holder_team == 'team1': raw_phase="УКРАЇНА: РОЗІГРАШ"; st_ukr="РОЗІГРАШ"; st_isl="ПРЕСИНГ"
                        else: raw_phase="УКРАЇНА: ОБОРОНА"; st_ukr="ОБОРОНА"; st_isl="АТАКА"
                    elif bx < z2: 
                        if last_holder_team == 'team1': raw_phase="УКРАЇНА: РОЗІГРАШ"; st_ukr="РОЗІГРАШ"; st_isl="ПРЕСИНГ"
                        else: raw_phase="УКРАЇНА: ОБОРОНА"; st_ukr="ОБОРОНА"; st_isl="АТАКА"
                    elif bx > z3: 
                        if last_holder_team == 'team2': raw_phase="ІСЛАНДІЯ: РОЗІГРАШ"; st_isl="РОЗІГРАШ"; st_ukr="ПРЕСИНГ"
                        else: raw_phase="УКРАЇНА: АТАКА"; st_ukr="АТАКА"; st_isl="ОБОРОНА"
                    else: 
                        raw_phase="БОРОТЬБА"; st_ukr="БОРОТЬБА"; st_isl="БОРОТЬБА"
                
                else: 
                    # Атака ВЛІВО (<-)
                    if bx < z1: 
                        if last_holder_team == 'team2': raw_phase="ІСЛАНДІЯ: РОЗІГРАШ"; st_isl="РОЗІГРАШ"; st_ukr="ПРЕСИНГ"
                        else: raw_phase="УКРАЇНА: АТАКА"; st_ukr="АТАКА"; st_isl="ОБОРОНА"
                    elif bx > z4: 
                        if last_holder_team == 'team1': raw_phase="УКРАЇНА: РОЗІГРАШ"; st_ukr="РОЗІГРАШ"; st_isl="ПРЕСИНГ"
                        else: raw_phase="УКРАЇНА: ОБОРОНА"; st_ukr="ОБОРОНА"; st_isl="АТАКА"
                    elif bx > z3: 
                        if last_holder_team == 'team1': raw_phase="УКРАЇНА: РОЗІГРАШ"; st_ukr="РОЗІГРАШ"; st_isl="ПРЕСИНГ"
                        else: raw_phase="УКРАЇНА: ОБОРОНА"; st_ukr="ОБОРОНА"; st_isl="АТАКА"
                    elif bx < z2: 
                        if last_holder_team == 'team2': raw_phase="ІСЛАНДІЯ: РОЗІГРАШ"; st_isl="РОЗІГРАШ"; st_ukr="ПРЕСИНГ"
                        else: raw_phase="УКРАЇНА: АТАКА"; st_ukr="АТАКА"; st_isl="ОБОРОНА"
                    else: 
                        raw_phase="БОРОТЬБА"; st_ukr="БОРОТЬБА"; st_isl="БОРОТЬБА"

                phase_history.append(raw_phase)
                ukr_status_history.append(st_ukr)
                isl_status_history.append(st_isl)
            
            final_phase = Counter(phase_history).most_common(1)[0][0]
            final_st_ukr = Counter(ukr_status_history).most_common(1)[0][0]
            final_st_isl = Counter(isl_status_history).most_common(1)[0][0]

            # --- МАЛЮВАННЯ ІНТЕРФЕЙСУ ---
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, 140), (15, 15, 15), -1) 
            cv2.addWeighted(overlay, 0.95, frame, 0.05, 0, frame)
            cv2.line(frame, (0, 140), (width, 140), (70, 70, 70), 2)

            tot = stats['ukr_poss'] + stats['isl_poss']
            if tot == 0: tot = 1
            u_pct = int((stats['ukr_poss']/tot)*100)
            i_pct = 100 - u_pct

            img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            
            if not is_second_half:
                left_name, left_col = "UKRAINE", self.COLOR_UKR
                left_st, left_info = final_st_ukr, f"Poss: {u_pct}% | Pass: {stats['ukr_passes']}"
                right_name, right_col = "ICELAND", self.COLOR_ISL
                right_st, right_info = final_st_isl, f"Poss: {i_pct}% | Pass: {stats['isl_passes']}"
            else:
                left_name, left_col = "ICELAND", self.COLOR_ISL
                left_st, left_info = final_st_isl, f"Poss: {i_pct}% | Pass: {stats['isl_passes']}"
                right_name, right_col = "UKRAINE", self.COLOR_UKR
                right_st, right_info = final_st_ukr, f"Poss: {u_pct}% | Pass: {stats['ukr_passes']}"

            draw.text((40, 40), left_name, font=font_bold, fill=left_col)
            draw.text((40, 80), left_st, font=font_main, fill=self.get_status_color(left_st))
            draw.text((40, 115), left_info, font=font_small, fill=self.COLOR_TEXT_DIM)
            
            draw.text((width-250, 40), right_name, font=font_bold, fill=right_col)
            draw.text((width-250, 80), right_st, font=font_main, fill=self.get_status_color(right_st))
            draw.text((width-350, 115), right_info, font=font_small, fill=self.COLOR_TEXT_DIM)

            col_cen = (200, 200, 200)
            if "АТАКА" in final_phase: col_cen = self.STATUS_ATTACK
            elif "ОБОРОНА" in final_phase: col_cen = self.STATUS_DEFEND
            elif "РОЗІГРАШ" in final_phase: col_cen = self.STATUS_BUILD
            elif "БОРОТЬБА" in final_phase: col_cen = self.STATUS_NEUTRAL
            
            w_txt = font_bold.getlength(final_phase)
            draw.text(((width-w_txt)/2, 50), final_phase, font=font_bold, fill=col_cen)
            
            press_txt = f"[{stats['pressure_text']}]"
            w_p = font_small.getlength(press_txt)
            draw.text(((width-w_p)/2, 90), press_txt, font=font_small, fill=(150,150,150))

            frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            out.write(frame)

            cv2.imshow('Diploma System', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.stop_event = True
                break
        
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        self.save_graphs(stats, is_second_half, need_heatmap, heatmap_data, width, height)

    def save_graphs(self, stats, is_second, need_heatmap, heatmap_data, w, h):
        self.update_log("📊 Генерація графіків...")
        suffix = "_2nd_half" if is_second else "_1st_half"
        
        plt.figure(figsize=(10, 4))
        hist = stats['pressure_history']
        if len(hist) > 30:
            sm = np.convolve(hist, np.ones(30)/30, mode='valid')
            plt.plot(sm, color='gray', alpha=0.5)
            plt.fill_between(range(len(sm)), sm, 0, where=(sm>0), color=self.PLOT_UKR, alpha=0.6, label='Ukraine')
            plt.fill_between(range(len(sm)), sm, 0, where=(sm<0), color=self.PLOT_ISL, alpha=0.6, label='Iceland')
        plt.title(f"Game Momentum {suffix}")
        plt.savefig(f'result_graph_pressure{suffix}.png')
        plt.close()

        plt.figure(figsize=(5, 5))
        plt.pie([stats['ukr_poss'], stats['isl_poss']], labels=['UKR', 'ISL'], colors=[self.PLOT_UKR, '#87CEEB'], autopct='%1.1f%%')
        plt.title(f"Possession {suffix}")
        plt.savefig(f'result_graph_possession{suffix}.png')
        plt.close()
        
        plt.figure(figsize=(6, 4))
        plt.bar(['UKR', 'ISL'], [stats['ukr_passes'], stats['isl_passes']], color=[self.PLOT_UKR, self.PLOT_ISL])
        plt.title(f"Passes {suffix}")
        plt.savefig(f'result_graph_passes{suffix}.png')
        plt.close()

        if need_heatmap:
            self.update_log("🔥 Малюю PRO теплову карту...")
            fig, ax = plt.subplots(1, 2, figsize=(16, 6))
            pitch_color = '#38761d'
            
            ax[0].set_facecolor(pitch_color)
            ax[0].set_title(f"HEATMAP: UKRAINE {suffix}", fontsize=14, fontweight='bold')
            ax[0].set_xlim(0, w); ax[0].set_ylim(0, h); ax[0].set_aspect('equal')
            if len(heatmap_data['team1']) > 10:
                ukr_x, ukr_y = zip(*heatmap_data['team1'])
                sns.kdeplot(x=ukr_x, y=ukr_y, cmap="YlOrRd", fill=True, ax=ax[0], alpha=0.6, levels=15, thresh=0.1, bw_adjust=0.5)
                ax[0].scatter(ukr_x, ukr_y, s=2, c='yellow', alpha=0.4)
            
            ax[1].set_facecolor(pitch_color)
            ax[1].set_title(f"HEATMAP: ICELAND {suffix}", fontsize=14, fontweight='bold')
            ax[1].set_xlim(0, w); ax[1].set_ylim(0, h); ax[1].set_aspect('equal')
            if len(heatmap_data['team2']) > 10:
                isl_x, isl_y = zip(*heatmap_data['team2'])
                sns.kdeplot(x=isl_x, y=isl_y, cmap="Blues", fill=True, ax=ax[1], alpha=0.6, levels=15, thresh=0.1, bw_adjust=0.5)
                ax[1].scatter(isl_x, isl_y, s=2, c='cyan', alpha=0.4)

            plt.savefig(f'result_heatmap{suffix}.png', bbox_inches='tight')
            plt.close()

        self.update_log(f"✅ Готово! Графіки збережено.")
        # Використовуємо tkinter messagebox через root, бо в ctk він іноді конфліктує
        messagebox.showinfo("Успіх", "Аналіз завершено! Графіки готові.")

# ================= НОВИЙ СУЧАСНИЙ ІНТЕРФЕЙС =================

# Налаштування теми
ctk.set_appearance_mode("Dark")  # Тема: "System", "Dark", "Light"
ctk.set_default_color_theme("blue")  # Колірна схема: "blue", "green", "dark-blue"

class DiplomaApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Налаштування головного вікна
        self.title("Football AI Analyst Pro")
        self.geometry("900x600")
        self.resizable(False, False)
        
        # Ініціалізація логіки
        self.logic = FootballAnalysisLogic(self.log_message)
        self.video_path = ""

        # Сітка: 2 колонки (Меню зліва, Лог справа)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        # === ЛІВА ПАНЕЛЬ (Керування) ===
        self.sidebar_frame = ctk.CTkFrame(self, corner_radius=0, width=300)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(8, weight=1)

        # Заголовок
        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="⚽ AI Football Analyst", font=ctk.CTkFont(size=24, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))
        
        self.subtitle_label = ctk.CTkLabel(self.sidebar_frame, text="Diploma Project 2026", font=ctk.CTkFont(size=12))
        self.subtitle_label.grid(row=1, column=0, padx=20, pady=(0, 20))

        # Вибір файлу
        self.file_label = ctk.CTkLabel(self.sidebar_frame, text="Відео не обрано", text_color="gray")
        self.file_label.grid(row=2, column=0, padx=20, pady=(10, 0))
        
        self.btn_browse = ctk.CTkButton(self.sidebar_frame, text="📂 Обрати відеофайл", command=self.browse_file)
        self.btn_browse.grid(row=3, column=0, padx=20, pady=10)

        # Розділювач
        ctk.CTkLabel(self.sidebar_frame, text="————————————————", text_color="gray").grid(row=4, column=0, pady=5)

        # Налаштування тайму
        self.switch_half = ctk.CTkSwitch(self.sidebar_frame, text="Другий тайм (2nd Half)")
        self.switch_half.grid(row=5, column=0, padx=20, pady=10, sticky="w")

        # Напрямок атаки
        ctk.CTkLabel(self.sidebar_frame, text="Напрямок атаки (Україна):", anchor="w").grid(row=6, column=0, padx=20, pady=(10, 0), sticky="w")
        self.seg_direction = ctk.CTkSegmentedButton(self.sidebar_frame, values=["Вправо 🡆", "Вліво 🡄"])
        self.seg_direction.set("Вправо 🡆")  # Значення за замовчуванням
        self.seg_direction.grid(row=7, column=0, padx=20, pady=10)

        # Теплова карта
        self.switch_heatmap = ctk.CTkSwitch(self.sidebar_frame, text="Генерувати Heatmap")
        self.switch_heatmap.grid(row=8, column=0, padx=20, pady=10, sticky="nw")

        # Кнопка СТАРТ
        self.btn_start = ctk.CTkButton(self.sidebar_frame, text="▶ ЗАПУСТИТИ АНАЛІЗ", command=self.start_thread, 
                                       fg_color="#2ecc71", hover_color="#27ae60", height=50, font=ctk.CTkFont(size=16, weight="bold"))
        self.btn_start.grid(row=9, column=0, padx=20, pady=30, sticky="ew")

        # === ПРАВА ПАНЕЛЬ (Логи) ===
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        
        ctk.CTkLabel(self.main_frame, text="Системний журнал (Log)", font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", pady=(0, 10))
        
        # Текстове поле для логів (схоже на термінал)
        self.log_box = ctk.CTkTextbox(self.main_frame, width=500, height=500, font=("Consolas", 12))
        self.log_box.pack(fill="both", expand=True)
        self.log_message("Система готова до роботи...")
        self.log_message("Оберіть відеофайл для початку.")

    def log_message(self, message):
        """Метод для запису логів у вікно"""
        self.log_box.insert("end", f"> {message}\n")
        self.log_box.see("end")

    def browse_file(self):
        filename = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4;*.avi;*.mov")])
        if filename:
            self.video_path = filename
            self.file_label.configure(text=f"Файл: {os.path.basename(filename)}", text_color="#3498db")
            self.log_message(f"Завантажено відео: {filename}")

    def start_thread(self):
        if not self.video_path:
            messagebox.showwarning("Увага", "Спочатку оберіть відеофайл!")
            return
        
        self.btn_start.configure(state="disabled", text="⏳ ОБРОБКА...", fg_color="#e67e22")
        self.log_message("Ініціалізація нейромережі...")
        
        threading.Thread(target=self.run_process).start()

    def run_process(self):
        try:
            # Отримуємо значення з нових віджетів
            is_second = self.switch_half.get() == 1
            
            # Конвертуємо текст кнопки у логічний ключ для бекенду
            dir_val = "right" if self.seg_direction.get() == "Вправо 🡆" else "left"
            
            need_hm = self.switch_heatmap.get() == 1
            
            # Запуск оригінальної логіки
            self.logic.run_analysis(self.video_path, is_second, dir_val, need_hm)
            
        except Exception as e:
            self.log_message(f"КРИТИЧНА ПОМИЛКА: {str(e)}")
            print(e)
        finally:
            # Повертаємо кнопку в активний стан (через after, бо це інший потік)
            self.after(0, lambda: self.btn_start.configure(state="normal", text="▶ ЗАПУСТИТИ АНАЛІЗ", fg_color="#2ecc71"))

if __name__ == "__main__":
    app = DiplomaApp()
    app.mainloop()