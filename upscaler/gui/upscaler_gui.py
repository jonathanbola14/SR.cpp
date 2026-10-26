#!/usr/bin/env python3
"""
Tkinter GUI for upscaler library.
Run with: python3 -m upscaler.gui.upscaler_gui
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import sys
from pathlib import Path
import numpy as np

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    import py_upscaler as upscaler
    HAS_UPSCALER = True
except ImportError as e:
    HAS_UPSCALER = False
    IMPORT_ERROR = str(e)

# Try to import PIL for image preview
try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


class UpscalerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Upscaler GUI")
        self.root.geometry("900x700")
        self.root.minsize(800, 600)
        
        self.ctx = None
        self.model_path = None
        self.input_image = None
        self.output_image = None
        self.input_photo = None
        self.output_photo = None
        
        self.setup_ui()
        
        if not HAS_UPSCALER:
            messagebox.showerror("Error", f"Failed to import upscaler:\n{IMPORT_ERROR}\n\nInstall with: pip install -e .")
            self.load_model_btn.config(state=tk.DISABLED)
    
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # === Model Section ===
        model_frame = ttk.LabelFrame(main_frame, text="1. Load Model", padding="10")
        model_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        model_frame.columnconfigure(1, weight=1)
        
        ttk.Label(model_frame, text="Model File:").grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        self.model_path_var = tk.StringVar()
        self.model_entry = ttk.Entry(model_frame, textvariable=self.model_path_var, state="readonly")
        self.model_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10))
        self.load_model_btn = ttk.Button(model_frame, text="Browse...", command=self.browse_model)
        self.load_model_btn.grid(row=0, column=2, padx=(0, 10))
        self.load_model_btn2 = ttk.Button(model_frame, text="Load", command=self.load_model)
        self.load_model_btn2.grid(row=0, column=3)
        
        # Model info
        self.model_info_frame = ttk.Frame(model_frame)
        self.model_info_frame.grid(row=1, column=0, columnspan=4, sticky=(tk.W, tk.E), pady=(10, 0))
        self.model_info_frame.columnconfigure(1, weight=1)
        self.model_info_frame.columnconfigure(3, weight=1)
        self.model_info_frame.columnconfigure(5, weight=1)
        self.model_info_frame.columnconfigure(7, weight=1)
        
        ttk.Label(self.model_info_frame, text="Type:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.info_type = ttk.Label(self.model_info_frame, text="-", font=("TkDefaultFont", 9, "bold"))
        self.info_type.grid(row=0, column=1, sticky=tk.W, padx=(0, 20))
        
        ttk.Label(self.model_info_frame, text="Scale:").grid(row=0, column=2, sticky=tk.W, padx=(0, 5))
        self.info_scale = ttk.Label(self.model_info_frame, text="-", font=("TkDefaultFont", 9, "bold"))
        self.info_scale.grid(row=0, column=3, sticky=tk.W, padx=(0, 20))
        
        ttk.Label(self.model_info_frame, text="In Ch:").grid(row=0, column=4, sticky=tk.W, padx=(0, 5))
        self.info_inch = ttk.Label(self.model_info_frame, text="-", font=("TkDefaultFont", 9, "bold"))
        self.info_inch.grid(row=0, column=5, sticky=tk.W, padx=(0, 20))
        
        ttk.Label(self.model_info_frame, text="Out Ch:").grid(row=0, column=6, sticky=tk.W, padx=(0, 5))
        self.info_outch = ttk.Label(self.model_info_frame, text="-", font=("TkDefaultFont", 9, "bold"))
        self.info_outch.grid(row=0, column=7, sticky=tk.W)
        
        # === Input Image Section ===
        input_frame = ttk.LabelFrame(main_frame, text="2. Input Image", padding="10")
        input_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5), pady=(0, 10))
        input_frame.columnconfigure(0, weight=1)
        input_frame.rowconfigure(1, weight=1)
        
        input_btn_frame = ttk.Frame(input_frame)
        input_btn_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 5))
        ttk.Button(input_btn_frame, text="Load Image", command=self.load_input_image).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(input_btn_frame, text="Clear", command=self.clear_input).pack(side=tk.LEFT)
        
        # Input preview
        self.input_canvas = tk.Canvas(input_frame, bg="#f0f0f0", highlightthickness=1, highlightbackground="#ccc")
        self.input_canvas.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.input_canvas.bind("<Configure>", self.on_input_resize)
        
        self.input_info = ttk.Label(input_frame, text="No image loaded", foreground="gray")
        self.input_info.grid(row=2, column=0, sticky=tk.W, pady=(5, 0))
        
        # === Options Section ===
        options_frame = ttk.LabelFrame(main_frame, text="3. Options", padding="10")
        options_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N), padx=(5, 0), pady=(0, 10))
        
        ttk.Label(options_frame, text="Scale Mode:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.scale_mode = tk.StringVar(value="bicubic")
        scale_combo = ttk.Combobox(options_frame, textvariable=self.scale_mode, 
                                    values=["bicubic", "bilinear", "nearest"], 
                                    state="readonly", width=15)
        scale_combo.grid(row=0, column=1, sticky=tk.W, pady=5, padx=(10, 0))
        
        ttk.Label(options_frame, text="Output Size:").grid(row=1, column=0, sticky=tk.W, pady=5)
        size_frame = ttk.Frame(options_frame)
        size_frame.grid(row=1, column=1, sticky=tk.W, pady=5, padx=(10, 0))
        ttk.Label(size_frame, text="W:").pack(side=tk.LEFT)
        self.out_width = tk.StringVar()
        ttk.Entry(size_frame, textvariable=self.out_width, width=8).pack(side=tk.LEFT, padx=(5, 10))
        ttk.Label(size_frame, text="H:").pack(side=tk.LEFT)
        self.out_height = tk.StringVar()
        ttk.Entry(size_frame, textvariable=self.out_height, width=8).pack(side=tk.LEFT, padx=(5, 0))
        ttk.Label(options_frame, text="(empty = auto from model scale)").grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(0, 10))
        
        # Upscale button
        self.upscale_btn = ttk.Button(options_frame, text="🔍 Upscale", command=self.start_upscale, style="Accent.TButton")
        self.upscale_btn.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        self.upscale_btn.config(state=tk.DISABLED)
        
        # Progress
        self.progress_var = tk.DoubleVar()
        self.progress = ttk.Progressbar(options_frame, variable=self.progress_var, mode="indeterminate")
        self.progress.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(options_frame, textvariable=self.status_var, foreground="gray").grid(row=5, column=0, columnspan=2, sticky=tk.W, pady=(5, 0))
        
        # === Output Image Section ===
        output_frame = ttk.LabelFrame(main_frame, text="4. Output Image", padding="10")
        output_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        output_frame.columnconfigure(0, weight=1)
        output_frame.rowconfigure(1, weight=1)
        
        output_btn_frame = ttk.Frame(output_frame)
        output_btn_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 5))
        ttk.Button(output_btn_frame, text="Save As...", command=self.save_output).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(output_btn_frame, text="Copy to Clipboard", command=self.copy_to_clipboard).pack(side=tk.LEFT)
        
        # Output preview
        self.output_canvas = tk.Canvas(output_frame, bg="#f0f0f0", highlightthickness=1, highlightbackground="#ccc")
        self.output_canvas.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.output_canvas.bind("<Configure>", self.on_output_resize)
        
        self.output_info = ttk.Label(output_frame, text="No output generated", foreground="gray")
        self.output_info.grid(row=2, column=0, sticky=tk.W, pady=(5, 0))
        
        # Configure grid weights
        main_frame.rowconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
    
    def browse_model(self):
        path = filedialog.askopenfilename(
            title="Select GGUF Model",
            filetypes=[("GGUF Models", "*.gguf"), ("All Files", "*.*")]
        )
        if path:
            self.model_path_var.set(path)
    
    def load_model(self):
        path = self.model_path_var.get()
        if not path:
            messagebox.showwarning("Warning", "Please select a model file first")
            return
        
        self.load_model_btn.config(state=tk.DISABLED)
        self.load_model_btn2.config(state=tk.DISABLED)
        self.status_var.set("Loading model...")
        
        def _load():
            try:
                self.ctx = upscaler.Context()
                self.ctx.load_model(path)
                self.model_path = path
                self.root.after(0, self.on_model_loaded)
            except Exception as e:
                self.root.after(0, lambda: self.on_model_error(str(e)))
        
        threading.Thread(target=_load, daemon=True).start()
    
    def on_model_loaded(self):
        if hasattr(self.ctx, 'model_type_name'):
            mtype = self.ctx.model_type_name
            scale = self.ctx.scale_factor
            inch = self.ctx.input_channels
            outch = self.ctx.output_channels
        else:
            mtype = str(self.ctx.get_model_type())
            scale = self.ctx.get_scale_factor()
            inch = self.ctx.get_input_channels()
            outch = self.ctx.get_output_channels()
        
        self.info_type.config(text=mtype)
        self.info_scale.config(text=f"{scale}x")
        self.info_inch.config(text=str(inch))
        self.info_outch.config(text=str(outch))
        
        self.status_var.set(f"Model loaded: {mtype} ({scale}x)")
        self.load_model_btn.config(state=tk.NORMAL)
        self.load_model_btn2.config(state=tk.NORMAL)
        self.upscale_btn.config(state=tk.NORMAL if self.input_image is not None else tk.DISABLED)
    
    def on_model_error(self, error):
        messagebox.showerror("Error", f"Failed to load model:\n{error}")
        self.load_model_btn.config(state=tk.NORMAL)
        self.load_model_btn2.config(state=tk.NORMAL)
        self.status_var.set("Error loading model")
    
    def load_input_image(self):
        path = filedialog.askopenfilename(
            title="Select Input Image",
            filetypes=[("PPM Images", "*.ppm"), ("All Files", "*.*")]
        )
        if not path:
            return
        
        try:
            self.input_image = self.load_ppm(path)
            self.display_image(self.input_image, self.input_canvas, self.input_photo, 'input')
            h, w, c = self.input_image.shape
            self.input_info.config(text=f"{w}×{h}×{c} (PPM)")
            self.upscale_btn.config(state=tk.NORMAL if self.ctx is not None else tk.DISABLED)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image:\n{e}")
    
    def clear_input(self):
        self.input_image = None
        self.input_canvas.delete("all")
        self.input_info.config(text="No image loaded")
        self.upscale_btn.config(state=tk.DISABLED)
    
    def load_ppm(self, path):
        with open(path, "rb") as f:
            magic = f.readline().strip()
            if magic != b"P6":
                raise ValueError("Not a PPM file (P6)")
            line = f.readline()
            while line.startswith(b"#"):
                line = f.readline()
            w, h = map(int, line.split())
            maxval = int(f.readline().strip())
            data = np.frombuffer(f.read(), dtype=np.uint8)
            return data.reshape(h, w, 3).astype(np.float32) / 255.0
    
    def save_ppm(self, path, img):
        h, w, c = img.shape
        with open(path, "wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode())
            data = (np.clip(img, 0, 1) * 255).astype(np.uint8)
            f.write(data.tobytes())
    
    def display_image(self, img, canvas, photo_attr, attr_name):
        """Display numpy image on canvas."""
        if not HAS_PIL:
            canvas.delete("all")
            canvas.create_text(canvas.winfo_width()//2, canvas.winfo_height()//2, 
                             text="Install Pillow for preview\n(pip install pillow)", fill="gray")
            return
        
        h, w = img.shape[:2]
        canvas_w = canvas.winfo_width()
        canvas_h = canvas.winfo_height()
        
        if canvas_w <= 1 or canvas_h <= 1:
            return
        
        # Calculate scale to fit
        scale = min(canvas_w / w, canvas_h / h, 1.0)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Convert to PIL
        pil_img = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
        
        photo = ImageTk.PhotoImage(pil_img)
        setattr(self, attr_name, photo)
        
        canvas.delete("all")
        canvas.create_image(canvas_w // 2, canvas_h // 2, image=photo, anchor=tk.CENTER)
    
    def on_input_resize(self, event):
        if self.input_image is not None:
            self.display_image(self.input_image, self.input_canvas, self.input_photo, 'input_photo')
    
    def on_output_resize(self, event):
        if self.output_image is not None:
            self.display_image(self.output_image, self.output_canvas, self.output_photo, 'output_photo')
    
    def start_upscale(self):
        if self.ctx is None:
            messagebox.showwarning("Warning", "Please load a model first")
            return
        if self.input_image is None:
            messagebox.showwarning("Warning", "Please load an input image first")
            return
        
        self.upscale_btn.config(state=tk.DISABLED)
        self.progress.start(10)
        self.status_var.set("Upscaling...")
        
        def _upscale():
            try:
                mode_map = {"nearest": upscaler.ScaleMode.NEAREST,
                           "bilinear": upscaler.ScaleMode.BILINEAR,
                           "bicubic": upscaler.ScaleMode.BICUBIC}
                mode = mode_map.get(self.scale_mode.get(), upscaler.ScaleMode.BICUBIC)
                
                out_w = int(self.out_width.get()) if self.out_width.get() else None
                out_h = int(self.out_height.get()) if self.out_height.get() else None
                
                if out_w and out_h:
                    out = self.ctx.upscale(self.input_image, scale_mode=mode, out_shape=(out_h, out_w))
                else:
                    out = self.ctx.upscale(self.input_image, scale_mode=mode)
                
                self.root.after(0, lambda: self.on_upscale_done(out))
            except Exception as e:
                self.root.after(0, lambda: self.on_upscale_error(str(e)))
        
        threading.Thread(target=_upscale, daemon=True).start()
    
    def on_upscale_done(self, out):
        self.output_image = out
        self.display_image(out, self.output_canvas, self.output_photo, 'output_photo')
        h, w, c = out.shape
        self.output_info.config(text=f"{w}×{h}×{c}")
        self.progress.stop()
        self.upscale_btn.config(state=tk.NORMAL)
        self.status_var.set("Upscaling complete")
    
    def on_upscale_error(self, error):
        self.progress.stop()
        self.upscale_btn.config(state=tk.NORMAL)
        self.status_var.set("Error")
        messagebox.showerror("Error", f"Upscaling failed:\n{error}")
    
    def save_output(self):
        if self.output_image is None:
            messagebox.showwarning("Warning", "No output image to save")
            return
        
        path = filedialog.asksaveasfilename(
            title="Save Output Image",
            defaultextension=".ppm",
            filetypes=[("PPM Images", "*.ppm"), ("PNG Images", "*.png"), ("All Files", "*.*")]
        )
        if not path:
            return
        
        try:
            if path.lower().endswith('.png') and HAS_PIL:
                pil_img = Image.fromarray((np.clip(self.output_image, 0, 1) * 255).astype(np.uint8))
                pil_img.save(path)
            else:
                self.save_ppm(path, self.output_image)
            messagebox.showinfo("Success", f"Saved to:\n{path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save:\n{e}")
    
    def copy_to_clipboard(self):
        if self.output_image is None:
            return
        if HAS_PIL:
            try:
                pil_img = Image.fromarray((np.clip(self.output_image, 0, 1) * 255).astype(np.uint8))
                # Tkinter clipboard
                self.root.clipboard_clear()
                # Note: Full clipboard image support requires platform-specific code
                messagebox.showinfo("Info", "Clipboard copy not fully implemented.\nUse Save As instead.")
            except Exception as e:
                messagebox.showerror("Error", str(e))


def main():
    root = tk.Tk()
    
    # Try to use a better theme
    try:
        style = ttk.Style()
        if 'vista' in style.theme_names():
            style.theme_use('vista')
        elif 'aqua' in style.theme_names():
            style.theme_use('aqua')
    except:
        pass
    
    # Custom accent button style
    style = ttk.Style()
    style.configure("Accent.TButton", font=("TkDefaultFont", 11, "bold"))
    
    app = UpscalerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()