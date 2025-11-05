import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Circle, Rectangle
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from scipy import ndimage, spatial
from scipy.signal import find_peaks
from sklearn.cluster import DBSCAN, KMeans
from skimage import morphology, feature, measure
from skimage.filters import threshold_otsu, gaussian
from skimage.transform import hough_line, hough_line_peaks
import threading
from collections import defaultdict

class KolamAnalyzer:
    def __init__(self):
        self.dots = []
        self.lines = []
        self.curves = []
        self.symmetries = []
        self.grid_structure = None
        self.design_principles = {}
        self.original = None
        self.gray = None
        self.binary = None
        self.paths = []
        self.curvature_analysis = {}
        self.pattern_type = None
        self.enclosed_regions = []

    def load_image(self, image_path):
        """Load and preprocess the Kolam image with adaptive methods"""
        self.original = cv2.imread(image_path)
        if self.original is None:
            raise ValueError("Could not load image")

        self.gray = cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY)

        self.binary = cv2.adaptiveThreshold(
            self.gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )

        self.binary = cv2.morphologyEx(self.binary, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        self.binary = cv2.morphologyEx(self.binary, cv2.MORPH_OPEN, np.ones((2,2), np.uint8))

        return self.gray, self.binary

    def detect_dots(self):
        """Enhanced dot detection using multiple methods"""

        blurred = cv2.GaussianBlur(self.gray, (9, 9), 2)

        param_sets = [
            {'param1': 50, 'param2': 30, 'minRadius': 2, 'maxRadius': 20},
            {'param1': 100, 'param2': 20, 'minRadius': 5, 'maxRadius': 25},
            {'param1': 30, 'param2': 15, 'minRadius': 3, 'maxRadius': 15},
            {'param1': 80, 'param2': 25, 'minRadius': 4, 'maxRadius': 18},
        ]

        circles_sets = []
        for params in param_sets:
            circles = cv2.HoughCircles(
                blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=15, **params
            )
            if circles is not None:
                circles = np.round(circles[0, :]).astype("int")
                circles_sets.append(circles)

        blob_params = cv2.SimpleBlobDetector_Params()
        blob_params.filterByArea = True
        blob_params.minArea = 10
        blob_params.maxArea = 500
        blob_params.filterByCircularity = True
        blob_params.minCircularity = 0.6
        blob_params.filterByConvexity = True
        blob_params.minConvexity = 0.8

        detector = cv2.SimpleBlobDetector_create(blob_params)
        keypoints = detector.detect(self.binary)

        blob_circles = [(int(kp.pt[0]), int(kp.pt[1]), int(kp.size/2)) for kp in keypoints]

        if blob_circles:
            circles_sets.append(np.array(blob_circles))

        if circles_sets:
            all_circles = np.vstack(circles_sets)

            if len(all_circles) > 0:
                filtered_circles = self._filter_duplicate_circles(all_circles)
                self.dots = [(x, y, r) for x, y, r in filtered_circles]

        return self.dots

    def _filter_duplicate_circles(self, circles, distance_threshold=20):
        """Remove duplicate circles that are too close"""
        if len(circles) == 0:
            return circles

        centers = circles[:, :2]

        clustering = DBSCAN(eps=distance_threshold, min_samples=1).fit(centers)

        unique_circles = []
        for label in set(clustering.labels_):
            cluster = circles[clustering.labels_ == label]
            median_idx = np.argsort(cluster[:, 2])[len(cluster)//2]
            unique_circles.append(cluster[median_idx])

        return np.array(unique_circles)

    def detect_grid_structure(self):
        """Analyze the underlying grid structure of dots"""
        if not self.dots:
            return None

        centers = [(x, y) for x, y, _ in self.dots]

        if len(centers) > 4:
            x_coords = [x for x, y in centers]
            y_coords = [y for x, y in centers]

            x_sorted = sorted(set(x_coords))
            y_sorted = sorted(set(y_coords))

            if len(x_sorted) > 1 and len(y_sorted) > 1:
                x_spacing = np.median(np.diff(x_sorted))
                y_spacing = np.median(np.diff(y_sorted))

                self.grid_structure = {
                    'x_spacing': x_spacing,
                    'y_spacing': y_spacing,
                    'origin': (min(x_coords), min(y_coords)),
                    'dimensions': (len(x_sorted), len(y_sorted))
                }

        return self.grid_structure

    def extract_paths(self):
        """Extract continuous paths from the binary image"""
        skeleton = morphology.skeletonize(self.binary > 0)

        contours, _ = cv2.findContours(
            skeleton.astype(np.uint8) * 255, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )

        paths = []
        for contour in contours:
            if len(contour) > 10:
                path = contour.reshape(-1, 2)
                paths.append(path)

        self.paths = paths
        return paths

    def analyze_symmetry(self):
        """Detect symmetries in the design"""
        symmetries = []

        if not self.dots:
            return symmetries

        centers = np.array([(x, y) for x, y, _ in self.dots])

        center_x = np.mean(centers[:, 0])
        reflected_x = 2 * center_x - centers[:, 0]

        vertical_sym_score = 0
        for i, (x, y) in enumerate(centers):
            closest_dist = min([np.sqrt((reflected_x[i] - cx)**2 + (y - cy)**2) 
                              for cx, cy in centers])
            if closest_dist < 20:
                vertical_sym_score += 1

        if vertical_sym_score > len(centers) * 0.8:
            symmetries.append('Vertical')

        center_y = np.mean(centers[:, 1])
        reflected_y = 2 * center_y - centers[:, 1]

        horizontal_sym_score = 0
        for i, (x, y) in enumerate(centers):
            closest_dist = min([np.sqrt((x - cx)**2 + (reflected_y[i] - cy)**2) 
                              for cx, cy in centers])
            if closest_dist < 20:
                horizontal_sym_score += 1

        if horizontal_sym_score > len(centers) * 0.8:
            symmetries.append('Horizontal')

        self.symmetries = symmetries
        return symmetries

    def identify_design_principles(self):
        """Identify key design principles of the Kolam"""
        principles = {}

        if self.grid_structure:
            principles['grid_based'] = 'Yes'
            principles['grid_type'] = 'Rectangular' if abs(
                self.grid_structure['x_spacing'] - self.grid_structure['y_spacing']
            ) < 5 else 'Non-uniform'
        else:
            principles['grid_based'] = 'No'
            principles['grid_type'] = 'Freehand'

        principles['symmetries'] = ', '.join(self.symmetries) if self.symmetries else 'None detected'

        closed_loops = 0
        if hasattr(self, 'paths'):
            for path in self.paths:
                if len(path) > 5:
                    start = path[0]
                    end = path[-1]
                    if np.linalg.norm(start - end) < 20:
                        closed_loops += 1

        principles['closed_loops'] = closed_loops
        principles['continuous_line'] = 'Yes' if len(self.paths) == 1 else 'No'

        total_points = sum(len(path) for path in self.paths) if hasattr(self, 'paths') else 0
        principles['complexity'] = 'High' if total_points > 1000 else 'Medium' if total_points > 500 else 'Low'

        self.design_principles = principles
        return principles

class KolamRecreator:
    def __init__(self, analyzer_results):
        self.dots = analyzer_results.dots
        self.grid_structure = analyzer_results.grid_structure
        self.design_principles = analyzer_results.design_principles
        self.paths = getattr(analyzer_results, 'paths', [])
        self.symmetries = analyzer_results.symmetries

    def generate_traditional_pattern(self, pattern_type="basic_loop"):
        """Generate traditional Kolam patterns"""
        if pattern_type == "basic_loop":
            return self._create_basic_loop_pattern()
        elif pattern_type == "flower":
            return self._create_flower_pattern()
        elif pattern_type == "geometric":
            return self._create_geometric_pattern()
        return self._create_basic_loop_pattern()

    def _create_basic_loop_pattern(self):
        """Create a basic looping pattern around dots"""
        paths = []
        dots = self.dots if self.dots else self._create_default_dots()

        for i in range(0, len(dots)-1, 4):
            cluster = dots[i:i+4] if i+4 <= len(dots) else dots[i:]
            if len(cluster) >= 4:
                path = self._create_smooth_loop(cluster)
                paths.append(path)

        return paths

    def _create_flower_pattern(self):
        """Create a flower-like pattern"""
        center = (300, 300)
        petals = 8
        paths = []

        for i in range(petals):
            angle = 2 * np.pi * i / petals
            petal_path = []
            for t in np.linspace(0, 2*np.pi, 50):
                r = 80 + 30 * np.sin(3*t)
                x = center[0] + r * np.cos(angle + t/3)
                y = center[1] + r * np.sin(angle + t/3)
                petal_path.append([x, y])
            paths.append(np.array(petal_path))

        return paths

    def _create_geometric_pattern(self):
        """Create geometric patterns with symmetry"""
        paths = []
        center = (300, 300)

        for radius in [60, 120, 180]:
            sides = 8
            vertices = []
            for i in range(sides + 1):
                angle = 2 * np.pi * i / sides
                x = center[0] + radius * np.cos(angle)
                y = center[1] + radius * np.sin(angle)
                vertices.append([x, y])
            paths.append(np.array(vertices))

        return paths

    def _create_default_dots(self):
        """Create default dot grid"""
        dots = []
        for i in range(4):
            for j in range(4):
                x = j * 60 + 100
                y = i * 60 + 100
                dots.append((x, y, 5))
        return dots

    def _create_smooth_loop(self, dots):
        """Create a smooth looping path around given dots"""
        if len(dots) < 3:
            return np.array([[dot[0], dot[1]] for dot in dots])

        centers = [(dot[0], dot[1]) for dot in dots]
        path_points = []

        for i in range(len(centers)):
            current = centers[i]
            next_point = centers[(i + 1) % len(centers)]

            path_points.append(current)

            for t in np.linspace(0.2, 0.8, 3):
                interp_x = current[0] * (1-t) + next_point[0] * t
                interp_y = current[1] * (1-t) + next_point[1] * t
                curve_offset = 15 * np.sin(np.pi * t)
                path_points.append((interp_x + curve_offset, interp_y + curve_offset))

        return np.array(path_points)

class KolamGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Kolam/Rangoli Analyzer - Traditional Indian Pattern Analysis")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')

        self.analyzer = None
        self.recreator = None
        self.current_image_path = None

        self.setup_ui()

    def setup_ui(self):
        """Setup the user interface"""

        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)

        title_label = tk.Label(
            title_frame, 
            text="🕉️ Kolam/Rangoli Pattern Analyzer 🕉️",
            font=('Arial', 24, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=20)

        control_frame = tk.Frame(self.root, bg='#ecf0f1', height=60)
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        control_frame.pack_propagate(False)

        btn_style = {'font': ('Arial', 11, 'bold'), 'padx': 20, 'pady': 8}

        self.load_btn = tk.Button(
            control_frame, 
            text="📂 Load Image",
            command=self.load_image,
            bg='#3498db',
            fg='white',
            **btn_style
        )
        self.load_btn.pack(side=tk.LEFT, padx=5, pady=10)

        self.analyze_btn = tk.Button(
            control_frame,
            text="🔍 Analyze",
            command=self.analyze_image,
            bg='#2ecc71',
            fg='white',
            state=tk.DISABLED,
            **btn_style
        )
        self.analyze_btn.pack(side=tk.LEFT, padx=5)

        self.recreate_btn = tk.Button(
            control_frame,
            text="🎨 Recreate Patterns",
            command=self.recreate_patterns,
            bg='#e74c3c',
            fg='white',
            state=tk.DISABLED,
            **btn_style
        )
        self.recreate_btn.pack(side=tk.LEFT, padx=5)

        self.status_label = tk.Label(
            control_frame,
            text="Ready to analyze",
            font=('Arial', 10),
            bg='#ecf0f1',
            fg='#2c3e50'
        )
        self.status_label.pack(side=tk.RIGHT, padx=20)

        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        left_panel = tk.Frame(main_frame, bg='white', width=400)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 5))
        left_panel.pack_propagate(False)

        results_title = tk.Label(
            left_panel,
            text="Analysis Results",
            font=('Arial', 16, 'bold'),
            bg='#34495e',
            fg='white',
            pady=10
        )
        results_title.pack(fill=tk.X)

        results_canvas = tk.Canvas(left_panel, bg='white', highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_panel, orient="vertical", command=results_canvas.yview)
        self.results_frame = tk.Frame(results_canvas, bg='white')

        self.results_frame.bind(
            "<Configure>",
            lambda e: results_canvas.configure(scrollregion=results_canvas.bbox("all"))
        )

        results_canvas.create_window((0, 0), window=self.results_frame, anchor="nw")
        results_canvas.configure(yscrollcommand=scrollbar.set)

        results_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        right_panel = tk.Frame(main_frame, bg='white')
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        viz_title = tk.Label(
            right_panel,
            text="Visualizations",
            font=('Arial', 16, 'bold'),
            bg='#34495e',
            fg='white',
            pady=10
        )
        viz_title.pack(fill=tk.X)

        self.notebook = ttk.Notebook(right_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.tab_original = tk.Frame(self.notebook, bg='white')
        self.tab_analysis = tk.Frame(self.notebook, bg='white')
        self.tab_recreated = tk.Frame(self.notebook, bg='white')

        self.notebook.add(self.tab_original, text="Original Image")
        self.notebook.add(self.tab_analysis, text="Analysis View")
        self.notebook.add(self.tab_recreated, text="Recreated Patterns")

        self.show_welcome_message()

    def show_welcome_message(self):
        """Display welcome message"""
        for widget in self.results_frame.winfo_children():
            widget.destroy()

        welcome_text = """
        Welcome to Kolam/Rangoli Analyzer!

        This tool analyzes traditional Indian 
        geometric patterns and helps understand 
        their design principles.

        Features:
        • Dot pattern detection
        • Grid structure analysis
        • Symmetry detection
        • Path extraction
        • Pattern recreation

        Click 'Load Image' to begin!
        """

        label = tk.Label(
            self.results_frame,
            text=welcome_text,
            font=('Arial', 12),
            bg='white',
            fg='#2c3e50',
            justify=tk.LEFT,
            padx=20,
            pady=20
        )
        label.pack()

    def load_image(self):
        """Load an image file"""
        file_path = filedialog.askopenfilename(
            title="Select Kolam/Rangoli Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            ]
        )

        if file_path:
            self.current_image_path = file_path
            self.status_label.config(text=f"Loaded: {file_path.split('/')[-1]}")
            self.analyze_btn.config(state=tk.NORMAL)

            self.display_original_image(file_path)

    def display_original_image(self, file_path):
        """Display the original image in the first tab"""
        for widget in self.tab_original.winfo_children():
            widget.destroy()

        img = Image.open(file_path)
        img.thumbnail((800, 600), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)

        label = tk.Label(self.tab_original, image=photo, bg='white')
        label.image = photo
        label.pack(expand=True)

    def analyze_image(self):
        """Analyze the loaded image"""
        if not self.current_image_path:
            messagebox.showwarning("No Image", "Please load an image first!")
            return

        self.status_label.config(text="Analyzing...")
        self.analyze_btn.config(state=tk.DISABLED)
        self.root.update()

        thread = threading.Thread(target=self.run_analysis)
        thread.start()

    def run_analysis(self):
        """Run the actual analysis"""
        try:
            self.analyzer = KolamAnalyzer()
            self.analyzer.load_image(self.current_image_path)

            self.analyzer.detect_dots()
            self.analyzer.detect_grid_structure()
            self.analyzer.extract_paths()
            self.analyzer.analyze_symmetry()
            self.analyzer.identify_design_principles()

            self.root.after(0, self.display_results)
            self.root.after(0, self.display_analysis_view)
            self.root.after(0, lambda: self.status_label.config(text="Analysis complete!"))
            self.root.after(0, lambda: self.recreate_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.analyze_btn.config(state=tk.NORMAL))

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Analysis failed: {str(e)}"))
            self.root.after(0, lambda: self.status_label.config(text="Analysis failed"))
            self.root.after(0, lambda: self.analyze_btn.config(state=tk.NORMAL))

    def display_results(self):
        """Display analysis results in the left panel"""
        for widget in self.results_frame.winfo_children():
            widget.destroy()

        self.add_result_section("Dots Detected", str(len(self.analyzer.dots)), '#3498db')

        if self.analyzer.grid_structure:
            grid = self.analyzer.grid_structure
            grid_info = f"X: {grid['x_spacing']:.1f}px, Y: {grid['y_spacing']:.1f}px\n"
            grid_info += f"Dimensions: {grid['dimensions'][0]} x {grid['dimensions'][1]}"
            self.add_result_section("Grid Structure", grid_info, '#2ecc71')
        else:
            self.add_result_section("Grid Structure", "No regular grid detected", '#95a5a6')

        self.add_result_section("Paths Found", str(len(self.analyzer.paths)), '#9b59b6')

        sym_text = ', '.join(self.analyzer.symmetries) if self.analyzer.symmetries else 'None detected'
        self.add_result_section("Symmetries", sym_text, '#e74c3c')

        principles_frame = tk.LabelFrame(
            self.results_frame,
            text="Design Principles",
            font=('Arial', 12, 'bold'),
            bg='white',
            fg='#2c3e50',
            padx=10,
            pady=10
        )
        principles_frame.pack(fill=tk.X, padx=10, pady=10)

        for key, value in self.analyzer.design_principles.items():
            principle_text = f"{key.replace('_', ' ').title()}: {value}"
            label = tk.Label(
                principles_frame,
                text=principle_text,
                font=('Arial', 10),
                bg='white',
                fg='#34495e',
                anchor='w'
            )
            label.pack(fill=tk.X, pady=2)

    def add_result_section(self, title, value, color):
        """Add a result section"""
        frame = tk.Frame(self.results_frame, bg='white')
        frame.pack(fill=tk.X, padx=10, pady=5)

        title_label = tk.Label(
            frame,
            text=title,
            font=('Arial', 11, 'bold'),
            bg=color,
            fg='white',
            padx=10,
            pady=5
        )
        title_label.pack(fill=tk.X)

        value_label = tk.Label(
            frame,
            text=value,
            font=('Arial', 10),
            bg='#ecf0f1',
            fg='#2c3e50',
            padx=10,
            pady=8,
            justify=tk.LEFT
        )
        value_label.pack(fill=tk.X)

    def display_analysis_view(self):
        """Display analysis visualization"""
        for widget in self.tab_analysis.winfo_children():
            widget.destroy()

        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.patch.set_facecolor('#ecf0f1')

        axes[0, 0].imshow(cv2.cvtColor(self.analyzer.original, cv2.COLOR_BGR2RGB))
        for x, y, r in self.analyzer.dots:
            circle = Circle((x, y), r*2, color='red', fill=False, linewidth=2)
            axes[0, 0].add_patch(circle)
        axes[0, 0].set_title(f'Detected Dots ({len(self.analyzer.dots)})', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(self.analyzer.binary, cmap='gray')
        axes[0, 1].set_title('Binary Image', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')

        skeleton = morphology.skeletonize(self.analyzer.binary > 0)
        axes[1, 0].imshow(skeleton, cmap='gray')
        axes[1, 0].set_title('Extracted Skeleton', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')

        axes[1, 1].imshow(cv2.cvtColor(self.analyzer.original, cv2.COLOR_BGR2RGB))
        colors = plt.cm.rainbow(np.linspace(0, 1, len(self.analyzer.paths)))
        for i, path in enumerate(self.analyzer.paths):
            if len(path) > 1:
                axes[1, 1].plot(path[:, 0], path[:, 1], color=colors[i], linewidth=2)
        axes[1, 1].set_title(f'Extracted Paths ({len(self.analyzer.paths)})', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, self.tab_analysis)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def recreate_patterns(self):
        """Recreate traditional patterns"""
        if not self.analyzer:
            messagebox.showwarning("No Analysis", "Please analyze an image first!")
            return

        self.status_label.config(text="Recreating patterns...")
        self.root.update()

        for widget in self.tab_recreated.winfo_children():
            widget.destroy()

        self.recreator = KolamRecreator(self.analyzer)

        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.patch.set_facecolor('#ecf0f1')

        patterns = [
            (self.recreator.generate_traditional_pattern("basic_loop"), "Basic Loop Pattern"),
            (self.recreator.generate_traditional_pattern("flower"), "Flower Pattern"),
            (self.recreator.generate_traditional_pattern("geometric"), "Geometric Pattern"),
        ]

        axes[0, 0].imshow(cv2.cvtColor(self.analyzer.original, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original Design', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')

        for idx, (paths, title) in enumerate(patterns):
            row = (idx + 1) // 2
            col = (idx + 1) % 2
            ax = axes[row, col]

            ax.set_xlim(0, 600)
            ax.set_ylim(0, 600)
            ax.set_aspect('equal')
            ax.invert_yaxis()
            ax.set_facecolor('#ffffff')

            colors = plt.cm.tab10(np.linspace(0, 1, len(paths)))
            for i, path in enumerate(paths):
                if len(path) > 1:
                    ax.plot(path[:, 0], path[:, 1], 
                           color=colors[i % len(colors)], 
                           linewidth=3, alpha=0.8)

            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, self.tab_recreated)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.status_label.config(text="Patterns recreated!")

def main():
    root = tk.Tk()
    app = KolamGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
