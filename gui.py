# gui.py – UNIQUE GLASSMORPHISM + 3D + ANIMATED UI
import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox, filedialog
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy.special import erfc
import os
import time
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
import matplotlib.patheffects as path_effects

# Core modules
from modulation import modulate, demodulate, get_bits_per_symbol
from coding import ConvolutionalEncoder, ViterbiDecoder, RSCoder, bits_to_voltages
from channel import add_awgn, add_rayleigh_fading, calculate_ber

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class QbitronApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("QBITRON – Quantum Comm Simulator")
        self.geometry("1500x900")
        self.minsize(1300, 750)

        # Data
        self.live_ber_data = {"snr": [], "ber": []}
        self.theoretical_ber = []
        self.rotation_angle = 0

        # Layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.build_glass_sidebar()
        self.build_main_area()
        self.load_logo()
        self.start_animations()
        self.start_live_update()

    def build_glass_sidebar(self):
        # Glassmorphism Frame
        self.sidebar = ctk.CTkFrame(self, width=360, corner_radius=25, fg_color=("#1a1a2e", "#16213e"), border_width=2, border_color=("#4a4a6a", "#3a3a5a"))
        self.sidebar.grid(row=0, column=0, padx=20, pady=20, sticky="nswe")
        self.sidebar.grid_propagate(False)

        # Animated Title
        self.title_label = ctk.CTkLabel(self.sidebar, text="", font=ctk.CTkFont(size=32, weight="bold"))
        self.title_label.grid(row=0, column=0, padx=20, pady=(30, 10))
        self.animate_title()

        subtitle = ctk.CTkLabel(self.sidebar, text="AI-Powered Quantum Communication", font=ctk.CTkFont(size=12, slant="italic"), text_color="#00d4ff")
        subtitle.grid(row=1, column=0, padx=20, pady=(0, 25))

        # Controls
        self.add_neon_control(self.sidebar, "Modulation", 2, ["BPSK", "QPSK", "16-QAM"], "QPSK")
        self.add_neon_control(self.sidebar, "Coding", 4, ["None", "Convolutional", "Reed-Solomon"], "Convolutional")

        # Channel
        ctk.CTkLabel(self.sidebar, text="Channel Model", font=ctk.CTkFont(weight="bold")).grid(row=6, column=0, padx=20, pady=(25, 5), sticky="w")
        self.channel_var = ctk.StringVar(value="Rayleigh Fading")
        combo = ctk.CTkComboBox(self.sidebar, values=["AWGN", "Rayleigh Fading"], variable=self.channel_var, button_color="#00ff88", button_hover_color="#00cc66")
        combo.grid(row=7, column=0, padx=20, pady=(0, 15), sticky="ew")

        # SNR Slider with Glow
        ctk.CTkLabel(self.sidebar, text="SNR (dB)", font=ctk.CTkFont(weight="bold")).grid(row=8, column=0, padx=20, pady=(15, 5), sticky="w")
        self.snr_slider = ctk.CTkSlider(self.sidebar, from_=0, to=25, number_of_steps=250, command=self.on_snr_change, button_color="#ff00ff", button_hover_color="#cc00cc")
        self.snr_slider.set(12)
        self.snr_slider.grid(row=9, column=0, padx=20, pady=5, sticky="ew")
        self.snr_value = ctk.CTkLabel(self.sidebar, text="12.0 dB", font=ctk.CTkFont(size=16, weight="bold"), text_color="#ff00ff")
        self.snr_value.grid(row=10, column=0, padx=20)

        self.add_entry(self.sidebar, "Bits", 11, "200000")

        # AI Predict Button
        self.predict_btn = ctk.CTkButton(self.sidebar, text="AI PREDICT", command=self.predict_ber_ai, fg_color="#8a2be2", hover_color="#9d4edd", height=50, font=ctk.CTkFont(weight="bold"))
        self.predict_btn.grid(row=15, column=0, padx=20, pady=15, sticky="ew")

        # Action Buttons
        btns = [
            ("SIMULATE", self.simulate, "#00ff88"),
            ("BER CURVE", self.generate_ber_curve, "#00d4ff"),
            ("DEMO", self.demo_conditions, "#ff00ff"),
            ("EXPORT", self.export_plots, "#ffaa00"),
            ("THEME", self.toggle_theme, "#888888")
        ]
        for i, (txt, cmd, col) in enumerate(btns, 16):
            btn = ctk.CTkButton(self.sidebar, text=txt, command=cmd, fg_color=col, hover_color=self.lighten(col), height=45, font=ctk.CTkFont(weight="bold"))
            btn.grid(row=i, column=0, padx=20, pady=8, sticky="ew")

        # BER Gauge
        self.gauge_canvas = tk.Canvas(self.sidebar, width=180, height=180, bg="#1a1a2e", highlightthickness=0)
        self.gauge_canvas.grid(row=23, column=0, padx=20, pady=20)
        self.draw_ber_gauge(0.0)

        self.status = ctk.CTkLabel(self.sidebar, text="Quantum Link Active", text_color="#00ff88", font=ctk.CTkFont(size=12))
        self.status.grid(row=24, column=0, padx=20, pady=(0, 20))

    def lighten(self, hex_color):
        r, g, b = [int(hex_color[i:i+2], 16) for i in (1, 3, 5)]
        return f"#{min(255, r+50):02x}{min(255, g+50):02x}{min(255, b+50):02x}"

    def add_neon_control(self, parent, label, row, values, default):
        ctk.CTkLabel(parent, text=label, font=ctk.CTkFont(weight="bold")).grid(row=row, column=0, padx=20, pady=(20, 5), sticky="w")
        var = ctk.StringVar(value=default)
        combo = ctk.CTkComboBox(parent, values=values, variable=var, button_color="#00ffaa", button_hover_color="#00cc88")
        combo.grid(row=row+1, column=0, padx=20, pady=(0, 15), sticky="ew")
        setattr(self, f"{label.lower()}_var", var)

    def add_entry(self, parent, label, row, default):
        ctk.CTkLabel(parent, text=label).grid(row=row, column=0, padx=20, pady=(15, 5), sticky="w")
        entry = ctk.CTkEntry(parent, placeholder_text=default, fg_color=("#2a2a3a", "#1f1f2f"), border_color="#00ffff")
        entry.insert(0, default)
        entry.grid(row=row+1, column=0, padx=20, pady=(0, 15), sticky="ew")
        setattr(self, f"{label.lower()}_entry", entry)

    def draw_ber_gauge(self, ber):
        self.gauge_canvas.delete("all")
        cx, cy, r = 90, 90, 70
        # Background ring
        self.gauge_canvas.create_arc(cx-r, cy-r, cx+r, cy+r, start=0, extent=359, style="arc", outline="#333355", width=15)
        # BER arc
        angle = min(180, -np.log10(max(ber, 1e-8)) * 30)
        self.gauge_canvas.create_arc(cx-r, cy-r, cx+r, cy+r, start=90, extent=angle, style="arc", outline="#00ff00" if ber < 1e-3 else "#ffaa00" if ber < 1e-2 else "#ff0000", width=18)
        # Text
        txt = f"{ber:.1e}" if ber > 0 else "0.0"
        self.gauge_canvas.create_text(cx, cy, text=txt, fill="white", font=("Arial", 16, "bold"))

    def animate_title(self):
        colors = ["#ff00ff", "#00ffff", "#00ff00", "#ffff00", "#ff00ff"]
        text = "QBITRON"
        self.title_label.configure(text=text)
        def animate(i=0):
            self.title_label.configure(text_color=colors[i % len(colors)])
            self.after(300, animate, (i+1) % len(colors))
        animate()

    def build_main_area(self):
        main = ctk.CTkFrame(self, fg_color=("#0f0f1e", "#0a0a14"))
        main.grid(row=0, column=1, padx=20, pady=20, sticky="nswe")
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1)

        tabview = ctk.CTkTabview(main, fg_color=("#1a1a2e", "#12121a"), segmented_button_selected_color="#00d4ff")
        tabview.grid(row=0, column=0, sticky="nswe", padx=15, pady=15)
        tabview.add("3D Constellation")
        tabview.add("BER Analysis")

        # 3D Constellation
        self.fig_3d = Figure(figsize=(8, 6), facecolor="#0f0f1e")
        self.ax_3d = self.fig_3d.add_subplot(111, projection='3d')
        self.ax_3d.set_facecolor("#0f0f1e")
        self.canvas_3d = FigureCanvasTkAgg(self.fig_3d, tabview.tab("3D Constellation"))
        self.canvas_3d.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # BER Plot
        self.fig_ber = Figure(figsize=(8, 6), facecolor="#0f0f1e")
        self.ax_ber = self.fig_ber.add_subplot(111)
        self.canvas_ber = FigureCanvasTkAgg(self.fig_ber, tabview.tab("BER Analysis"))
        self.canvas_ber.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def load_logo(self):
        try:
            if not os.path.exists("assets"): os.makedirs("assets")
            # Create quantum logo
            fig, ax = plt.subplots(figsize=(1,1), facecolor='none')
            ax.plot([0,1],[0,1], color='#00ffff', lw=3)
            ax.plot([0,1],[1,0], color='#ff00ff', lw=3)
            ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
            fig.savefig("assets/logo.png", dpi=100, transparent=True)
            plt.close(fig)
            img = ctk.CTkImage(light_image=None, dark_image=None, size=(60,60))
            from PIL import Image
            pil_img = Image.open("assets/logo.png")
            ctk_img = ctk.CTkImage(pil_img, size=(60,60))
            self.logo_label = ctk.CTkLabel(self.sidebar, text="", image=ctk_img)
            self.logo_label.grid(row=0, column=0, padx=20, pady=20)
        except: pass

    def on_snr_change(self, val):
        self.snr_value.configure(text=f"{float(val):.1f} dB")
        self.simulate(live=True)

    def start_animations(self):
        def rotate_3d():
            self.rotation_angle = (self.rotation_angle + 1) % 360
            if hasattr(self, 'scatter_3d'):
                self.scatter_3d._offsets3d = (self.rx.real, self.rx.imag, np.zeros_like(self.rx.real))
                self.ax_3d.view_init(elev=20, azim=self.rotation_angle)
                self.canvas_3d.draw()
            self.after(50, rotate_3d)
        rotate_3d()

    def start_live_update(self):
        self.after(800, self.update_live_ber)

    def update_live_ber(self):
        if len(self.live_ber_data["ber"]) > 0:
            ber = self.live_ber_data["ber"][-1]
            self.draw_ber_gauge(ber)
            self.ax_ber.clear()
            self.ax_ber.semilogy(self.live_ber_data["snr"], self.live_ber_data["ber"], 'o-', color='#00ffff', linewidth=2, markersize=6, label="Live BER")
            if self.theoretical_ber:
                self.ax_ber.semilogy(self.live_ber_data["snr"], self.theoretical_ber, '--', color='#ff00ff', linewidth=2, label="AI Theory")
            self.ax_ber.set_xlabel("SNR (dB)", color='white')
            self.ax_ber.set_ylabel("BER", color='white')
            self.ax_ber.grid(True, alpha=0.3, color='#333355')
            self.ax_ber.legend(facecolor='#1a1a2e', labelcolor='white')
            self.ax_ber.tick_params(colors='white')
            self.fig_ber.patch.set_facecolor('#0f0f1e')
            self.canvas_ber.draw()
        self.after(1000, self.update_live_ber)

    def simulate(self, live=False):
        if not live: self.status.configure(text="Quantum Encoding...", text_color="#00ffff")
        mod = self.modulation_var.get()
        code = self.coding_var.get()
        channel = self.channel_var.get()
        snr = self.snr_slider.get()
        try: nbits = int(self.bits_entry.get())
        except: nbits = 150000
        nbits = max(1000, nbits // get_bits_per_symbol(mod) * get_bits_per_symbol(mod))

        bps = get_bits_per_symbol(mod)
        bits = np.random.randint(0, 2, nbits)

        # Encode
        if code == "Convolutional":
            enc = ConvolutionalEncoder()
            encoded = enc.encode(bits)
        elif code == "Reed-Solomon":
            pad = (8 - nbits % 8) % 8
            padded = np.pad(bits, (0, pad))
            coder = RSCoder(nsym=32)
            enc_bytes = coder.encode(np.packbits(padded).tobytes())
            encoded = np.unpackbits(np.frombuffer(enc_bytes, np.uint8))
        else:
            encoded = bits

        # Modulate
        symbols = modulate(encoded, mod)

        # Channel
        self.rx = add_awgn(symbols, snr, bps) if channel == "AWGN" else add_rayleigh_fading(symbols, snr)

        # Demodulate
        demod_bits = demodulate(self.rx, mod)

        # Decode
        if code == "Convolutional":
            voltages = bits_to_voltages(demod_bits)
            dec = ViterbiDecoder()
            decoded = dec.decode(voltages)
        elif code == "Reed-Solomon":
            try:
                total_bytes = (len(demod_bits) + 7) // 8
                padded = np.pad(demod_bits, (0, total_bytes * 8 - len(demod_bits)))
                rx_bytes = np.packbits(padded).tobytes()
                rx_bytes = rx_bytes[:255 * (len(rx_bytes) // 255)]
                decoded_blocks = []
                coder = RSCoder(nsym=32)
                for i in range(0, len(rx_bytes), 255):
                    blk = rx_bytes[i:i+255]
                    if len(blk) == 255:
                        try: decoded_blocks.append(coder.decode(blk))
                        except: decoded_blocks.append(blk[:223])
                decoded_bytes = b''.join(decoded_blocks)
                decoded = np.unpackbits(np.frombuffer(decoded_bytes, np.uint8))[:nbits]
            except: decoded = np.zeros(nbits, dtype=int)
        else:
            decoded = demod_bits

        ber = calculate_ber(bits, decoded[:nbits])

        # Update Live Data
        if not live or len(self.live_ber_data["snr"]) == 0 or abs(self.live_ber_data["snr"][-1] - snr) > 0.5:
            self.live_ber_data["snr"].append(snr)
            self.live_ber_data["ber"].append(ber)
            theory = 0.5 * erfc(np.sqrt(10**(snr/10))) if mod in ["BPSK", "QPSK"] else 3/8 * erfc(np.sqrt(0.1 * 10**((snr + 10*np.log10(4))/10)))
            if code == "Convolutional": theory *= 0.5
            elif code == "Reed-Solomon": theory = max(theory * 0.1, 1e-8)
            self.theoretical_ber.append(theory)

        # 3D Constellation
        self.ax_3d.clear()
        scatter = self.ax_3d.scatter(self.rx.real, self.rx.imag, np.zeros_like(self.rx.real), c=np.angle(self.rx), cmap='hsv', s=30, alpha=0.8)
        self.ax_3d.set_title(f"{mod} @ {snr:.1f}dB | BER = {ber:.2e}", color='white', fontsize=14)
        self.ax_3d.grid(True, alpha=0.3)
        self.ax_3d.axis('off')
        self.ax_3d.view_init(elev=20, azim=self.rotation_angle)
        self.fig_3d.patch.set_facecolor('#0f0f1e')
        self.canvas_3d.draw()
        self.scatter_3d = scatter

        if not live:
            self.status.configure(text=f"BER: {ber:.2e} | Link Stable", text_color="#00ff00")

    def generate_ber_curve(self):
        self.status.configure(text="Scanning SNR...", text_color="#ffaa00")
        snr_range = np.arange(0, 26, 2)
        for snr in snr_range:
            self.snr_slider.set(snr)
            self.simulate(live=False)
            self.update()
        self.status.configure(text="BER Curve Complete!", text_color="#00ffff")

    def demo_conditions(self):
        for snr, txt in [(0, "Noisy"), (10, "Medium"), (20, "Clear")]:
            self.snr_slider.set(snr)
            self.status.configure(text=f"Demo: {txt} Channel", text_color="#ff00ff")
            self.simulate()
            self.update()
            time.sleep(2)

    def export_plots(self):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            self.fig_3d.savefig(path, dpi=300, bbox_inches='tight', facecolor='#0f0f1e')
            messagebox.showinfo("Exported", f"3D Plot saved:\n{path}")

    def toggle_theme(self):
        mode = "light" if ctk.get_appearance_mode() == "Dark" else "dark"
        ctk.set_appearance_mode(mode)
        self.status.configure(text=f"Theme: {mode.title()}", text_color="#00d4ff")

    def predict_ber_ai(self):
        mod = self.modulation_var.get()
        code = self.coding_var.get()
        snr = self.snr_slider.get()
        ber = 0.5 * erfc(np.sqrt(10**(snr/10))) if mod in ["BPSK", "QPSK"] else 3/8 * erfc(np.sqrt(0.1 * 10**((snr + 10*np.log10(4))/10)))
        if code == "Convolutional": ber *= 0.5
        elif code == "Reed-Solomon": ber = max(ber * 0.1, 1e-8)
        self.status.configure(text=f"AI Predict: {ber:.2e}", text_color="#8a2be2")
        self.draw_ber_gauge(ber)