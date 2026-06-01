import tkinter as tk
from tkinter import messagebox, font
import numpy as np
import sys
import os

# =========================
# Fix path problem
# =========================
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_processing import load_data, normalize
from models import train_rf
from evaluation import evaluate
from visualization import plot_prediction

class WaterQualityGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Water Quality Prediction System")
        self.root.geometry("850x620")
        self.root.configure(bg='#f0f4f8')
        self.root.resizable(False, False)
        
        # Center the window on screen
        self.center_window()
        
        self.X_tr = None
        self.X_te = None
        self.Y_tr = None
        self.Y_te = None
        self.model = None
        self.pred = None

        # Custom colors
        self.colors = {
            'bg': '#f0f4f8',
            'card': '#ffffff',
            'primary': '#2c7da0',
            'secondary': '#61a5c2',
            'accent': '#89c2d9',
            'text': '#2d3e50',
            'text_light': '#ffffff',
            'button': '#2c7da0',
            'button_hover': '#1f5e7a',
            'success': '#2a9d8f',
            'warning': '#e9c46a'
        }
        
        self.setup_ui()

    def center_window(self):
        """Center the window on screen"""
        self.root.update_idletasks()
        width = 850
        height = 620
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')

    def setup_ui(self):
        # Main container
        main_container = tk.Frame(self.root, bg=self.colors['bg'])
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Main content frame
        main_frame = tk.Frame(main_container, bg=self.colors['bg'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=30, pady=20)
        
        # Header Section
        header_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Title
        title_font = font.Font(family="Segoe UI", size=22, weight="bold")
        title_label = tk.Label(
            header_frame, 
            text="💧 Water Quality ML System", 
            font=title_font,
            fg=self.colors['text'],
            bg=self.colors['bg']
        )
        title_label.pack()
        
        # Authors
        authors_font = font.Font(family="Segoe UI", size=11)
        authors_label = tk.Label(
            header_frame,
            text="Created by: Mingyang Xia & Suzi Wang",
            font=authors_font,
            fg='#6c757d',
            bg=self.colors['bg']
        )
        authors_label.pack(pady=(5, 0))
        
        # Separator line
        separator = tk.Frame(main_frame, height=2, bg=self.colors['primary'])
        separator.pack(fill=tk.X, pady=(0, 20))
        
        # Cards Container (using grid for 2-column layout)
        cards_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        cards_frame.pack(fill=tk.BOTH, expand=True)
        
        # Configure grid to have 2 columns
        cards_frame.columnconfigure(0, weight=1)
        cards_frame.columnconfigure(1, weight=1)
        
        # Card 1: Load Dataset (Row 0, Col 0)
        self.create_card(
            cards_frame,
            title="📁 1. Data Loading",
            description="Load and preprocess water quality dataset from files",
            button_text="Load Dataset",
            command=self.load_dataset,
            row=0, col=0
        )
        
        # Card 2: Train Model (Row 0, Col 1)
        self.create_card(
            cards_frame,
            title="🤖 2. Model Training",
            description="Train Random Forest regression model on prepared data",
            button_text="Train Model",
            command=self.train_model,
            row=0, col=1
        )
        
        # Card 3: Evaluate (Row 1, Col 0)
        self.create_card(
            cards_frame,
            title="📊 3. Evaluation",
            description="Calculate RMSE, MSE and R² performance metrics",
            button_text="Evaluate Model",
            command=self.evaluate_model,
            row=1, col=0
        )
        
        # Card 4: Show Plot (Row 1, Col 1)
        self.create_card(
            cards_frame,
            title="📈 4. Visualization",
            description="Display prediction vs actual comparison plot",
            button_text="Show Plot",
            command=self.show_plot,
            row=1, col=1
        )
        
        # Result Section (wider to accommodate numbers)
        result_frame = tk.Frame(main_frame, bg=self.colors['card'], relief=tk.FLAT, bd=0)
        result_frame.pack(fill=tk.X, pady=(20, 0))
        
        # Add a subtle border
        result_frame.configure(highlightbackground=self.colors['primary'], highlightthickness=1)
        
        result_icon = tk.Label(result_frame, text="📊", font=("Segoe UI", 16), bg=self.colors['card'])
        result_icon.pack(side=tk.LEFT, padx=(20, 10), pady=15)
        
        self.result_label = tk.Label(
            result_frame, 
            text="Ready | Please load dataset to begin", 
            fg=self.colors['text'],
            bg=self.colors['card'],
            font=font.Font(family="Segoe UI", size=12, weight="bold")
        )
        self.result_label.pack(side=tk.LEFT, padx=5, pady=15)
        
        # Status indicator
        self.status_canvas = tk.Canvas(result_frame, width=14, height=14, bg=self.colors['card'], highlightthickness=0)
        self.status_canvas.pack(side=tk.RIGHT, padx=20)
        self.status_indicator = self.status_canvas.create_oval(2, 2, 12, 12, fill=self.colors['warning'], outline="")

    def create_card(self, parent, title, description, button_text, command, row, col):
        """Create a styled card widget with grid placement"""
        card = tk.Frame(parent, bg=self.colors['card'], relief=tk.FLAT, bd=0)
        card.grid(row=row, column=col, padx=10, pady=10, sticky='nsew')
        
        # Add shadow effect (subtle border)
        card.configure(highlightbackground='#e0e0e0', highlightthickness=1)
        
        # Left colored accent bar
        accent = tk.Frame(card, width=6, bg=self.colors['primary'])
        accent.pack(side=tk.LEFT, fill=tk.Y)
        
        # Content frame
        content = tk.Frame(card, bg=self.colors['card'])
        content.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=18, pady=15)
        
        # Title
        title_font = font.Font(family="Segoe UI", size=12, weight="bold")
        tk.Label(
            content, 
            text=title, 
            font=title_font,
            fg=self.colors['primary'],
            bg=self.colors['card'],
            anchor='w'
        ).pack(anchor='w')
        
        # Description
        desc_font = font.Font(family="Segoe UI", size=9)
        tk.Label(
            content,
            text=description,
            font=desc_font,
            fg='#6c757d',
            bg=self.colors['card'],
            anchor='w'
        ).pack(anchor='w', pady=(5, 12))
        
        # Button
        btn = tk.Button(
            content,
            text=button_text,
            command=command,
            bg=self.colors['button'],
            fg=self.colors['text_light'],
            font=font.Font(family="Segoe UI", size=10, weight="bold"),
            relief=tk.FLAT,
            bd=0,
            padx=25,
            pady=8,
            cursor='hand2'
        )
        btn.pack(anchor='w')
        
        # Hover effect
        def on_enter(e):
            btn.configure(bg=self.colors['button_hover'])
        
        def on_leave(e):
            btn.configure(bg=self.colors['button'])
        
        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)

    def update_status(self, message, is_success=False, is_warning=False):
        """Update the status label and indicator"""
        self.result_label.config(text=message)
        if is_success:
            self.status_canvas.itemconfig(self.status_indicator, fill=self.colors['success'])
        elif is_warning:
            self.status_canvas.itemconfig(self.status_indicator, fill=self.colors['warning'])
        else:
            self.status_canvas.itemconfig(self.status_indicator, fill=self.colors['primary'])
        
        # Flash animation for success
        if is_success:
            self.root.after(2000, lambda: self.status_canvas.itemconfig(
                self.status_indicator, fill=self.colors['primary']))

    # ================= Load =================
    def load_dataset(self):
        try:
            self.X_tr, self.X_te, self.Y_tr, self.Y_te = load_data()
            self.X_tr, self.X_te = normalize(self.X_tr, self.X_te)
            self.update_status("✓ Dataset loaded successfully! Ready for training.", is_success=True)
            messagebox.showinfo("Success", "Dataset loaded and normalized!")
        except Exception as e:
            self.update_status(f"✗ Failed to load dataset: {str(e)[:50]}", is_warning=False)
            messagebox.showerror("Error", str(e))

    # ================= Train =================
    def train_model(self):
        if self.X_tr is None:
            self.update_status("⚠ Please load dataset first!", is_warning=True)
            messagebox.showwarning("Warning", "Load dataset first!")
            return
        self.model = train_rf(self.X_tr, self.Y_tr)
        self.update_status("✓ Model trained successfully! Ready for evaluation.", is_success=True)
        messagebox.showinfo("Success", "Random Forest model trained!")

    # ================= Evaluate =================
    def evaluate_model(self):
        if self.model is None:
            self.update_status("⚠ Please train model first!", is_warning=True)
            messagebox.showwarning("Warning", "Train model first!")
            return
        pred, mse, rmse, r2 = evaluate(
            self.model,
            self.X_te,
            self.Y_te,
            "Random Forest"
        )
        self.pred = pred
        # Format numbers with 6 decimal places for better readability
        result_text = f"✅ RMSE: {rmse:.6f}  |  MSE: {mse:.6f}  |  R²: {r2:.6f}"
        self.result_label.config(text=result_text)
        self.update_status(result_text, is_success=True)
        # Also show in messagebox with more details
        messagebox.showinfo("Evaluation Results", 
            f"Model Performance:\n\n"
            f"• RMSE: {rmse:.6f}\n"
            f"• MSE:  {mse:.6f}\n"
            f"• R²:   {r2:.6f}")

    # ================= Plot =================
    def show_plot(self):
        if self.pred is None:
            self.update_status("⚠ Please evaluate model first!", is_warning=True)
            messagebox.showwarning("Warning", "Run evaluation first!")
            return
        plot_prediction(self.Y_te, self.pred, "Prediction Result")
        self.update_status("✓ Visualization plot displayed", is_success=True)

# ================= MAIN =================
if __name__ == "__main__":
    try:
        root.destroy()
    except:
        pass
    
    root = tk.Tk()
    root.lift()
    root.attributes("-topmost", True)
    root.after(500, lambda: root.attributes("-topmost", False))
    
    # Set application icon (optional - if you have an icon file)
    try:
        root.iconbitmap('icon.ico')
    except:
        pass
    
    app = WaterQualityGUI(root)
    
    # Smooth startup
    root.update()
    root.after(100, lambda: app.update_status("✨ Ready | Please load dataset to begin", is_success=False))
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        root.destroy()